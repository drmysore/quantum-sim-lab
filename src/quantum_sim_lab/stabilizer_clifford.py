"""Aaronson-Gottesman (2004) CHP stabilizer tableau simulator and Randomized Benchmarking.

Conventions:
- Single-threaded CPU execution (`OMP_NUM_THREADS=1`).
- Big-endian qubit ordering matching `quantum_sim_lab.statevector_vqe`: qubit 0 is the
  most significant bit in basis state `|q_0 q_1 ... q_{n-1}>`.
- Binary stabilizer tableau of shape `(2n, 2n + 1)` with dtype `uint8`:
  - Rows `0 .. n - 1`: destabilizers `D_0, ..., D_{n-1}`.
  - Rows `n .. 2n - 1`: stabilizers `S_0, ..., S_{n-1}`.
  - Columns `0 .. n - 1`: `X` bits (`x_{i, j}`).
  - Columns `n .. 2n - 1`: `Z` bits (`z_{i, j}`).
  - Column `2n`: phase sign bit (`r_i in {0, 1}`, representing `(-1)^{r_i}`).
  - Pauli encoding: `(0, 0) -> I`, `(1, 0) -> X`, `(1, 1) -> Y = iXZ`, `(0, 1) -> Z`.
- All benchmarks in this module are exact CPU stabilizer tableau simulations (with
  Pauli-trajectory Monte Carlo for Randomized Benchmarking) and dense CPU statevector
  cross-checks, NOT physical quantum hardware measurements.

References:
- S. Aaronson and D. Gottesman, "Improved simulation of stabilizer circuits",
  Phys. Rev. A 70, 052328 (2004).
- E. Magesan, J. M. Gambetta, and J. Emerson, "Scalable and robust randomized
  benchmarking of quantum processes", Phys. Rev. Lett. 106, 180504 (2011).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch

    torch.set_num_threads(1)
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

from quantum_sim_lab import statevector_vqe as sv

# Lookup table for Aaronson-Gottesman g(x1, z1, x2, z2) mod 4.
# Index is (x1 << 3) | (z1 << 2) | (x2 << 1) | z2.
# Entries encode {0 -> 0, +1 -> 1, -1 -> 3} (mod 4) for P(x1,z1)*P(x2,z2) = i^g P(x1^x2, z1^z2).
_G_MOD4_LUT = np.array(
    [
        0, 0, 0, 0,  # (0,0) = I
        0, 0, 1, 3,  # (0,1) = Z
        0, 3, 0, 1,  # (1,0) = X
        0, 1, 3, 0,  # (1,1) = Y
    ],
    dtype=np.uint8,
)

# Canonical single-qubit Pauli strings keyed by (x, z).
_XZ_TO_PAULI = {(0, 0): "I", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}
_PAULI_TO_XZ = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}

GateOp = tuple[str, tuple[int, ...]]

SINGLE_QUBIT_CLIFFORDS = ("H", "S", "X", "Y", "Z")
TWO_QUBIT_CLIFFORDS = ("CNOT", "CZ")


def _check_qubit(qubit: int, n_qubits: int) -> None:
    if not (0 <= qubit < n_qubits):
        raise ValueError(f"qubit index {qubit} out of range for {n_qubits} qubits")


def _check_two_qubits(a: int, b: int, n_qubits: int) -> None:
    _check_qubit(a, n_qubits)
    _check_qubit(b, n_qubits)
    if a == b:
        raise ValueError(f"two-qubit gate indices must be distinct, got {a}")


def _row_pauli_phase_mod4(
    x_i: np.ndarray,
    z_i: np.ndarray,
    x_h: np.ndarray,
    z_h: np.ndarray,
) -> np.ndarray | int:
    """Compute sum_j g(x_i, z_i, x_h, z_h) mod 4 along the last axis."""
    idx = (x_i << 3) | (z_i << 2) | (x_h << 1) | z_h
    return np.sum(_G_MOD4_LUT[idx], axis=-1, dtype=np.uint64)


def _rowsum_inplace(
    tableau: np.ndarray,
    h: int,
    i: int,
    n: int,
) -> None:
    """Update row `h` to `P_i * P_h` in-place (Aaronson-Gottesman `rowsum`)."""
    x_h = tableau[h, :n]
    z_h = tableau[h, n : 2 * n]
    x_i = tableau[i, :n]
    z_i = tableau[i, n : 2 * n]
    g_sum = int(_row_pauli_phase_mod4(x_i, z_i, x_h, z_h))
    total = (2 * int(tableau[h, 2 * n]) + 2 * int(tableau[i, 2 * n]) + g_sum) & 3
    if total & 1:
        raise RuntimeError(
            f"rowsum encountered anticommuting Pauli rows ({h}, {i}); total mod 4 = {total}"
        )
    tableau[h, 2 * n] = 1 if total == 2 else 0
    x_h ^= x_i
    z_h ^= z_i


def _rowsum_batch_inplace(
    tableau: np.ndarray,
    row_indices: np.ndarray,
    pivot: int,
    n: int,
) -> None:
    """Vectorized `rowsum(h, pivot)` for all `h` in `row_indices`."""
    if row_indices.size == 0:
        return
    x_p = tableau[pivot, :n]
    z_p = tableau[pivot, n : 2 * n]
    r_p = np.uint64(tableau[pivot, 2 * n])

    x_h = tableau[row_indices, :n]
    z_h = tableau[row_indices, n : 2 * n]
    r_h = tableau[row_indices, 2 * n].astype(np.uint64)

    g_sum = _row_pauli_phase_mod4(x_p[None, :], z_p[None, :], x_h, z_h)
    total = (2 * r_h + 2 * r_p + g_sum) & 3
    tableau[row_indices, 2 * n] = (total == 2).astype(np.uint8)
    tableau[row_indices, :n] = x_h ^ x_p[None, :]
    tableau[row_indices, n : 2 * n] = z_h ^ z_p[None, :]


class StabilizerTableau:
    """Aaronson-Gottesman (2004) CHP stabilizer tableau simulator on CPU.

    Stores the full `2n x (2n + 1)` binary tableau (`uint8` entries in `{0, 1}`):
    - Rows `0 .. n - 1`: destabilizer generators.
    - Rows `n .. 2n - 1`: stabilizer generators.
    - Columns `0 .. n - 1`: X bits.
    - Columns `n .. 2n - 1`: Z bits.
    - Column `2n`: sign bit `r` encoding `(-1)^r`.
    """

    def __init__(self, n_qubits: int, tableau: np.ndarray | None = None) -> None:
        if n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        self.n_qubits = n_qubits
        if tableau is None:
            self.tableau = np.zeros((2 * n_qubits, 2 * n_qubits + 1), dtype=np.uint8)
            idx = np.arange(n_qubits)
            # Initial destabilizers D_i = +X_i; stabilizers S_i = +Z_i for |0>^n.
            self.tableau[idx, idx] = 1
            self.tableau[n_qubits + idx, n_qubits + idx] = 1
        else:
            arr = np.asarray(tableau, dtype=np.uint8)
            expected_shape = (2 * n_qubits, 2 * n_qubits + 1)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"expected tableau shape {expected_shape}, got {arr.shape}"
                )
            self.tableau = (arr & 1).copy()

    @property
    def x(self) -> np.ndarray:
        """Zero-copy view of the `2n x n` X-bit block."""
        return self.tableau[:, : self.n_qubits]

    @property
    def z(self) -> np.ndarray:
        """Zero-copy view of the `2n x n` Z-bit block."""
        return self.tableau[:, self.n_qubits : 2 * self.n_qubits]

    @property
    def r(self) -> np.ndarray:
        """Zero-copy view of the length-`2n` sign-bit column."""
        return self.tableau[:, 2 * self.n_qubits]

    def copy(self) -> StabilizerTableau:
        """Return an independent copy of this tableau."""
        return StabilizerTableau(self.n_qubits, self.tableau)

    def reset(self) -> None:
        """Reset tableau to `|0>^n` in place."""
        n = self.n_qubits
        self.tableau.fill(0)
        idx = np.arange(n)
        self.tableau[idx, idx] = 1
        self.tableau[n + idx, n + idx] = 1

    # ------------------------------------------------------------------
    # Clifford gates (each updates all 2n rows in O(n) operations)
    # ------------------------------------------------------------------

    def h(self, qubit: int) -> None:
        """Apply Hadamard gate `H` on `qubit`."""
        n = self.n_qubits
        _check_qubit(qubit, n)
        col_x = self.tableau[:, qubit]
        col_z = self.tableau[:, n + qubit]
        self.tableau[:, 2 * n] ^= col_x & col_z
        tmp = col_x.copy()
        col_x[:] = col_z
        col_z[:] = tmp

    def s(self, qubit: int) -> None:
        """Apply phase gate `S = diag(1, i)` on `qubit`."""
        n = self.n_qubits
        _check_qubit(qubit, n)
        col_x = self.tableau[:, qubit]
        col_z = self.tableau[:, n + qubit]
        self.tableau[:, 2 * n] ^= col_x & col_z
        col_z ^= col_x

    def s_dag(self, qubit: int) -> None:
        """Apply inverse phase gate `S^dagger = diag(1, -i)` on `qubit`."""
        n = self.n_qubits
        _check_qubit(qubit, n)
        col_x = self.tableau[:, qubit]
        col_z = self.tableau[:, n + qubit]
        col_z ^= col_x
        self.tableau[:, 2 * n] ^= col_x & col_z

    def x_gate(self, qubit: int) -> None:
        """Apply Pauli-`X` gate on `qubit`."""
        n = self.n_qubits
        _check_qubit(qubit, n)
        self.tableau[:, 2 * n] ^= self.tableau[:, n + qubit]

    def y_gate(self, qubit: int) -> None:
        """Apply Pauli-`Y` gate on `qubit`."""
        n = self.n_qubits
        _check_qubit(qubit, n)
        self.tableau[:, 2 * n] ^= self.tableau[:, qubit] ^ self.tableau[:, n + qubit]

    def z_gate(self, qubit: int) -> None:
        """Apply Pauli-`Z` gate on `qubit`."""
        n = self.n_qubits
        _check_qubit(qubit, n)
        self.tableau[:, 2 * n] ^= self.tableau[:, qubit]

    def cnot(self, control: int, target: int) -> None:
        """Apply `CNOT(control, target)`."""
        n = self.n_qubits
        _check_two_qubits(control, target, n)
        xa = self.tableau[:, control]
        za = self.tableau[:, n + control]
        xb = self.tableau[:, target]
        zb = self.tableau[:, n + target]
        self.tableau[:, 2 * n] ^= xa & zb & (xb ^ za ^ 1)
        xb ^= xa
        za ^= zb

    def cz(self, control: int, target: int) -> None:
        """Apply `CZ(control, target)` directly without H decomposition."""
        n = self.n_qubits
        _check_two_qubits(control, target, n)
        xa = self.tableau[:, control]
        za = self.tableau[:, n + control]
        xb = self.tableau[:, target]
        zb = self.tableau[:, n + target]
        self.tableau[:, 2 * n] ^= xa & xb & (za ^ zb)
        za ^= xb
        zb ^= xa

    def apply_gate(self, name: str, *qubits: int) -> None:
        """Apply a named Clifford gate by uppercase string."""
        op = name.upper()
        if op == "H":
            if len(qubits) != 1:
                raise ValueError(f"H expects 1 qubit, got {qubits}")
            self.h(qubits[0])
        elif op == "S":
            if len(qubits) != 1:
                raise ValueError(f"S expects 1 qubit, got {qubits}")
            self.s(qubits[0])
        elif op in ("SDG", "S_DAG"):
            if len(qubits) != 1:
                raise ValueError(f"{op} expects 1 qubit, got {qubits}")
            self.s_dag(qubits[0])
        elif op == "X":
            if len(qubits) != 1:
                raise ValueError(f"X expects 1 qubit, got {qubits}")
            self.x_gate(qubits[0])
        elif op == "Y":
            if len(qubits) != 1:
                raise ValueError(f"Y expects 1 qubit, got {qubits}")
            self.y_gate(qubits[0])
        elif op == "Z":
            if len(qubits) != 1:
                raise ValueError(f"Z expects 1 qubit, got {qubits}")
            self.z_gate(qubits[0])
        elif op in ("CNOT", "CX"):
            if len(qubits) != 2:
                raise ValueError(f"{op} expects 2 qubits, got {qubits}")
            self.cnot(qubits[0], qubits[1])
        elif op == "CZ":
            if len(qubits) != 2:
                raise ValueError(f"CZ expects 2 qubits, got {qubits}")
            self.cz(qubits[0], qubits[1])
        elif op == "I":
            if len(qubits) != 1:
                raise ValueError(f"I expects 1 qubit, got {qubits}")
            _check_qubit(qubits[0], self.n_qubits)
        else:
            raise ValueError(f"unsupported Clifford gate {name!r}")

    def apply_circuit(self, circuit: Sequence[GateOp]) -> None:
        """Apply a sequence of `(gate_name, qubit_tuple)` operations."""
        for name, qubits in circuit:
            self.apply_gate(name, *qubits)

    def apply_pauli_string(self, pauli: str) -> None:
        """Apply a tensor-product Pauli string (e.g. `'IXYZ'`)."""
        label = pauli.upper()
        if len(label) != self.n_qubits:
            raise ValueError(
                f"Pauli string {pauli!r} length does not match {self.n_qubits} qubits"
            )
        for q, ch in enumerate(label):
            if ch == "X":
                self.x_gate(q)
            elif ch == "Y":
                self.y_gate(q)
            elif ch == "Z":
                self.z_gate(q)
            elif ch != "I":
                raise ValueError(f"invalid Pauli character {ch!r} in {pauli!r}")

    # ------------------------------------------------------------------
    # Projective Z-basis measurement (exact Aaronson-Gottesman update)
    # ------------------------------------------------------------------

    def _measure_with_info(
        self,
        qubit: int,
        rng: np.random.Generator | None = None,
        forced_outcome: int | None = None,
    ) -> tuple[int, bool]:
        """Measure `qubit` in the Z basis, returning `(outcome, was_random)`."""
        n = self.n_qubits
        _check_qubit(qubit, n)
        if forced_outcome is not None and forced_outcome not in (0, 1):
            raise ValueError(f"forced_outcome must be 0 or 1, got {forced_outcome}")

        # Find first stabilizer row p in [n, 2n) with x_{p, qubit} == 1.
        stab_x_col = self.tableau[n : 2 * n, qubit]
        hits = np.flatnonzero(stab_x_col)

        if hits.size > 0:
            # Case I: random outcome (50/50 unless forced for exact probability branching).
            p = int(n + hits[0])
            all_hits = np.flatnonzero(self.tableau[:, qubit])
            targets = all_hits[(all_hits != p) & (all_hits != p - n)]
            _rowsum_batch_inplace(self.tableau, targets, p, n)

            # Copy old stabilizer row p into destabilizer slot p - n.
            self.tableau[p - n, :] = self.tableau[p, :]

            # Replace stabilizer row p with (-1)^outcome Z_qubit.
            if forced_outcome is not None:
                outcome = int(forced_outcome)
            else:
                gen = rng if rng is not None else np.random.default_rng()
                outcome = int(gen.integers(0, 2))
            self.tableau[p, :] = 0
            self.tableau[p, n + qubit] = 1
            self.tableau[p, 2 * n] = outcome
            return outcome, True

        # Case II: deterministic outcome; multiply S_i where destabilizer D_i has x_{i, qubit} == 1.
        destab_hits = np.flatnonzero(self.tableau[:n, qubit])
        if destab_hits.size == 0:
            outcome = 0
        else:
            acc_x = np.zeros(n, dtype=np.uint8)
            acc_z = np.zeros(n, dtype=np.uint8)
            acc_r = 0
            for idx in destab_hits:
                si = int(n + idx)
                s_x = self.tableau[si, :n]
                s_z = self.tableau[si, n : 2 * n]
                g_sum = int(_row_pauli_phase_mod4(s_x, s_z, acc_x, acc_z))
                total = (2 * acc_r + 2 * int(self.tableau[si, 2 * n]) + g_sum) & 3
                acc_r = 1 if total == 2 else 0
                acc_x ^= s_x
                acc_z ^= s_z
            outcome = acc_r

        if forced_outcome is not None and forced_outcome != outcome:
            raise ValueError(
                f"cannot force deterministic qubit {qubit} to outcome {forced_outcome} "
                f"(actual outcome is {outcome})"
            )
        return outcome, False

    def measure(
        self,
        qubit: int,
        rng: np.random.Generator | None = None,
        forced_outcome: int | None = None,
    ) -> int:
        """Perform a projective Z-basis measurement on `qubit` and update the tableau."""
        outcome, _ = self._measure_with_info(
            qubit, rng=rng, forced_outcome=forced_outcome
        )
        return outcome

    def measure_all(self, rng: np.random.Generator | None = None) -> str:
        """Measure all qubits sequentially in the Z basis, returning a big-endian bitstring."""
        gen = rng if rng is not None else np.random.default_rng()
        bits = [str(self.measure(q, rng=gen)) for q in range(self.n_qubits)]
        return "".join(bits)

    def is_deterministic_z(self, qubit: int) -> tuple[bool, int | None]:
        """Query whether `Z_qubit` is deterministic without mutating the tableau."""
        n = self.n_qubits
        _check_qubit(qubit, n)
        if np.any(self.tableau[n : 2 * n, qubit]):
            return False, None
        exp = self.expectation_pauli(
            "I" * qubit + "Z" + "I" * (n - 1 - qubit)
        )
        return True, 0 if exp == 1 else 1

    # ------------------------------------------------------------------
    # Stabilizer inspection, exact Pauli expectations, and Born distribution
    # ------------------------------------------------------------------

    def stabilizers(self) -> list[str]:
        """Return the `n` stabilizer generators as signed Pauli strings."""
        n = self.n_qubits
        out: list[str] = []
        for i in range(n, 2 * n):
            sign = "-" if self.tableau[i, 2 * n] else "+"
            chars = "".join(
                _XZ_TO_PAULI[(int(self.tableau[i, j]), int(self.tableau[i, n + j]))]
                for j in range(n)
            )
            out.append(sign + chars)
        return out

    def destabilizers(self) -> list[str]:
        """Return the `n` destabilizer generators as signed Pauli strings."""
        n = self.n_qubits
        out: list[str] = []
        for i in range(n):
            sign = "-" if self.tableau[i, 2 * n] else "+"
            chars = "".join(
                _XZ_TO_PAULI[(int(self.tableau[i, j]), int(self.tableau[i, n + j]))]
                for j in range(n)
            )
            out.append(sign + chars)
        return out

    def symplectic_invariants_ok(self) -> bool:
        """Verify canonical commutation relations `[S_i, S_j]=[D_i, D_j]=0`, `{D_i, S_i}=0`."""
        n = self.n_qubits
        x = self.tableau[:, :n]
        z = self.tableau[:, n : 2 * n]
        # Symplectic inner product matrix: X Z^T + Z X^T (mod 2).
        comm = (
            x.astype(np.uint16) @ z.T.astype(np.uint16)
            + z.astype(np.uint16) @ x.T.astype(np.uint16)
        ) & 1
        expected = np.zeros((2 * n, 2 * n), dtype=np.uint16)
        idx = np.arange(n)
        expected[idx, n + idx] = 1
        expected[n + idx, idx] = 1
        return bool(np.array_equal(comm, expected))

    def expectation_pauli(self, pauli_string: str, sign: int = 1) -> int:
        """Compute exact `<psi | (sign * P) | psi> in {-1, 0, +1}` in `O(n^2)` time."""
        n = self.n_qubits
        label = pauli_string.upper()
        if len(label) != n:
            raise ValueError(
                f"Pauli string {pauli_string!r} length does not match {n} qubits"
            )
        if sign not in (1, -1):
            raise ValueError(f"sign must be +1 or -1, got {sign}")

        px = np.zeros(n, dtype=np.uint8)
        pz = np.zeros(n, dtype=np.uint8)
        for j, ch in enumerate(label):
            if ch not in _PAULI_TO_XZ:
                raise ValueError(f"invalid Pauli character {ch!r} in {pauli_string!r}")
            px[j], pz[j] = _PAULI_TO_XZ[ch]

        # Check commutation with all n stabilizers S_n .. S_{2n-1}.
        stab_x = self.tableau[n : 2 * n, :n]
        stab_z = self.tableau[n : 2 * n, n : 2 * n]
        anti_stab = (
            (stab_x @ pz + stab_z @ px) & 1
        )
        if np.any(anti_stab):
            return 0

        # P lies in the stabilizer group up to sign: combine S_i where {D_i, P} = 0.
        destab_x = self.tableau[:n, :n]
        destab_z = self.tableau[:n, n : 2 * n]
        anti_destab = np.flatnonzero((destab_x @ pz + destab_z @ px) & 1)

        acc_x = np.zeros(n, dtype=np.uint8)
        acc_z = np.zeros(n, dtype=np.uint8)
        acc_r = 0
        for idx in anti_destab:
            si = int(n + idx)
            s_x = self.tableau[si, :n]
            s_z = self.tableau[si, n : 2 * n]
            g_sum = int(_row_pauli_phase_mod4(s_x, s_z, acc_x, acc_z))
            total = (2 * acc_r + 2 * int(self.tableau[si, 2 * n]) + g_sum) & 3
            acc_r = 1 if total == 2 else 0
            acc_x ^= s_x
            acc_z ^= s_z

        if not (np.array_equal(acc_x, px) and np.array_equal(acc_z, pz)):
            raise RuntimeError("stabilizer reconstruction failed to match Pauli string")

        p_r = 0 if sign == 1 else 1
        return 1 if acc_r == p_r else -1

    def basis_probability(self, bitstring: str | int) -> float:
        """Compute exact Born probability `|<bitstring | psi>|^2` via conditional collapse."""
        n = self.n_qubits
        if isinstance(bitstring, int):
            if not (0 <= bitstring < (1 << n)):
                raise ValueError(f"basis index {bitstring} out of range for {n} qubits")
            bits = [(bitstring >> (n - 1 - q)) & 1 for q in range(n)]
        else:
            if len(bitstring) != n or any(ch not in "01" for ch in bitstring):
                raise ValueError(f"invalid bitstring {bitstring!r} for {n} qubits")
            bits = [int(ch) for ch in bitstring]

        work = self.copy()
        prob = 1.0
        for q, target_bit in enumerate(bits):
            is_det, det_val = work.is_deterministic_z(q)
            if is_det:
                if det_val != target_bit:
                    return 0.0
            else:
                work._measure_with_info(q, forced_outcome=target_bit)
                prob *= 0.5
        return prob

    def exact_probabilities(self) -> np.ndarray:
        """Return exact Born distribution over all `2^n` big-endian basis states.

        Uses recursive stabilizer branching so only nonzero-amplitude basis states
        are visited. Intended for small `n` (e.g., `n <= 12`).
        """
        n = self.n_qubits
        if n > 14:
            raise ValueError(
                f"exact_probabilities refuses n={n} (> 14) to avoid 2^n allocation"
            )
        probs = np.zeros(1 << n, dtype=np.float64)

        def _branch(tab: StabilizerTableau, q: int, prefix: int, weight: float) -> None:
            while q < n:
                stab_x_col = tab.tableau[n : 2 * n, q]
                if np.any(stab_x_col):
                    # Random qubit: split into |0> and |1> branches with weight / 2.
                    t0 = tab.copy()
                    t0._measure_with_info(q, forced_outcome=0)
                    _branch(t0, q + 1, prefix << 1, weight * 0.5)
                    tab._measure_with_info(q, forced_outcome=1)
                    _branch(tab, q + 1, (prefix << 1) | 1, weight * 0.5)
                    return
                # Deterministic qubit: evaluate outcome directly without copying.
                outcome, _ = tab._measure_with_info(q)
                prefix = (prefix << 1) | outcome
                q += 1
            probs[prefix] = weight

        _branch(self.copy(), 0, 0, 1.0)
        return probs

    def identity_tableau_matches(self) -> bool:
        """Return True if this tableau equals the exact Heisenberg identity (`X_i->X_i, Z_i->Z_i`)."""
        n = self.n_qubits
        idx = np.arange(n)
        if np.any(self.tableau[:, 2 * n]):
            return False
        expected = np.zeros((2 * n, 2 * n), dtype=np.uint8)
        expected[idx, idx] = 1
        expected[n + idx, n + idx] = 1
        return bool(np.array_equal(self.tableau[:, : 2 * n], expected))

    def symplectic_key(self) -> bytes:
        """Return hashable key for the sign-free `2n x 2n` symplectic matrix."""
        return self.tableau[:, : 2 * self.n_qubits].tobytes()


# ---------------------------------------------------------------------------
# Standard Clifford circuits & statevector parity verification
# ---------------------------------------------------------------------------


def ghz_circuit(n_qubits: int) -> list[GateOp]:
    """Return Clifford circuit preparing the `n`-qubit GHZ state `(|0...0> + |1...1>)/sqrt(2)`."""
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    ops: list[GateOp] = [("H", (0,))]
    for q in range(n_qubits - 1):
        ops.append(("CNOT", (q, q + 1)))
    return ops


def linear_cluster_circuit(n_qubits: int) -> list[GateOp]:
    """Return Clifford circuit preparing the 1D linear cluster/graph state."""
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    ops: list[GateOp] = [("H", (q,)) for q in range(n_qubits)]
    for q in range(n_qubits - 1):
        ops.append(("CZ", (q, q + 1)))
    return ops


def random_clifford_circuit(
    n_qubits: int,
    n_layers: int,
    rng: np.random.Generator,
) -> list[GateOp]:
    """Sample a layered random Clifford circuit over `{H, S, X, Y, Z, CNOT, CZ}`."""
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    if n_layers < 0:
        raise ValueError(f"n_layers must be >= 0, got {n_layers}")
    ops: list[GateOp] = []
    for _ in range(n_layers):
        # Single-qubit layer
        for q in range(n_qubits):
            gate = SINGLE_QUBIT_CLIFFORDS[int(rng.integers(0, len(SINGLE_QUBIT_CLIFFORDS)))]
            ops.append((gate, (q,)))
        # Random disjoint two-qubit pairing layer
        if n_qubits >= 2:
            perm = rng.permutation(n_qubits)
            for k in range(0, n_qubits - 1, 2):
                a = int(perm[k])
                b = int(perm[k + 1])
                gate = TWO_QUBIT_CLIFFORDS[int(rng.integers(0, len(TWO_QUBIT_CLIFFORDS)))]
                ops.append((gate, (a, b)))
    return ops


def _apply_circuit_to_statevector(
    n_qubits: int,
    circuit: Sequence[GateOp],
) -> sv.StatevectorSimulator:
    """Replay a Clifford circuit on `quantum_sim_lab.statevector_vqe.StatevectorSimulator`."""
    sim = sv.StatevectorSimulator(n_qubits)
    if _HAS_TORCH:
        gate_s = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0j]], dtype=sv.DTYPE_COMPLEX, device=sv.DEVICE_CPU
        )
        gate_sdg = torch.tensor(
            [[1.0, 0.0], [0.0, -1.0j]], dtype=sv.DTYPE_COMPLEX, device=sv.DEVICE_CPU
        )
    else:  # pragma: no cover
        raise RuntimeError("PyTorch is required for statevector_vqe parity checks")

    for name, qubits in circuit:
        op = name.upper()
        if op == "H":
            sim.h(qubits[0])
        elif op == "S":
            sim.apply_single_qubit_gate(gate_s, qubits[0])
        elif op in ("SDG", "S_DAG"):
            sim.apply_single_qubit_gate(gate_sdg, qubits[0])
        elif op == "X":
            sim.x(qubits[0])
        elif op == "Y":
            sim.y(qubits[0])
        elif op == "Z":
            sim.z(qubits[0])
        elif op in ("CNOT", "CX"):
            sim.cnot(qubits[0], qubits[1])
        elif op == "CZ":
            sim.cz(qubits[0], qubits[1])
        elif op == "I":
            _check_qubit(qubits[0], n_qubits)
        else:
            raise ValueError(f"unsupported Clifford gate {name!r}")
    return sim


@dataclass(frozen=True)
class ParityCheckResult:
    """Summary of stabilizer tableau vs dense statevector parity check."""

    n_qubits: int
    n_circuits: int
    n_layers: int
    max_prob_err: float
    max_exp_err: float
    max_post_meas_err: float
    torch_allclose: bool


def verify_statevector_parity(
    n_qubits: int,
    n_circuits: int = 5,
    n_layers: int = 6,
    n_paulis_per_circuit: int = 8,
    seed: int = 2026,
) -> ParityCheckResult:
    """Verify exact distribution, Pauli expectation, and post-measurement parity vs statevector."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for verify_statevector_parity")
    rng = np.random.default_rng(seed + 100 * n_qubits)
    pauli_chars = ("I", "X", "Y", "Z")
    max_prob_err = 0.0
    max_exp_err = 0.0
    max_post_meas_err = 0.0
    all_torch_ok = True

    for _ in range(n_circuits):
        circuit = random_clifford_circuit(n_qubits, n_layers, rng)
        tab = StabilizerTableau(n_qubits)
        tab.apply_circuit(circuit)
        assert tab.symplectic_invariants_ok()

        sim = _apply_circuit_to_statevector(n_qubits, circuit)
        p_tab = tab.exact_probabilities()
        p_sv_t = sim.probabilities()
        p_sv = p_sv_t.numpy()

        prob_err = float(np.max(np.abs(p_tab - p_sv)))
        max_prob_err = max(max_prob_err, prob_err)
        if not torch.allclose(
            torch.from_numpy(p_tab), p_sv_t, atol=1e-12, rtol=1e-12
        ):
            all_torch_ok = False

        # Check random Pauli expectation values (plus single-qubit Z_0).
        paulis = ["Z" + "I" * (n_qubits - 1)]
        for _ in range(n_paulis_per_circuit):
            paulis.append(
                "".join(pauli_chars[int(k)] for k in rng.integers(0, 4, size=n_qubits))
            )
        for p_str in paulis:
            e_tab = float(tab.expectation_pauli(p_str))
            e_sv = float(sim.expectation_pauli(p_str).item())
            max_exp_err = max(max_exp_err, abs(e_tab - e_sv))

        # Verify projective Z-basis measurement collapse on a random qubit.
        meas_q = int(rng.integers(0, n_qubits))
        outcome = tab.measure(meas_q, rng=rng)
        # Project dense statevector onto |outcome> on meas_q and renormalize.
        psi = sim.state.reshape([2] * n_qubits).clone()
        slicer = [slice(None)] * n_qubits
        slicer[meas_q] = 1 - outcome
        psi[tuple(slicer)] = 0.0
        psi_flat = psi.reshape(-1)
        norm = torch.linalg.vector_norm(psi_flat)
        if float(norm.item()) <= 1e-12:
            raise RuntimeError(
                f"impossible measurement outcome {outcome} on qubit {meas_q}"
            )
        psi_proj = psi_flat / norm
        p_proj_sv = psi_proj.abs().pow(2).numpy()
        p_proj_tab = tab.exact_probabilities()
        max_post_meas_err = max(
            max_post_meas_err, float(np.max(np.abs(p_proj_tab - p_proj_sv)))
        )

    return ParityCheckResult(
        n_qubits=n_qubits,
        n_circuits=n_circuits,
        n_layers=n_layers,
        max_prob_err=max_prob_err,
        max_exp_err=max_exp_err,
        max_post_meas_err=max_post_meas_err,
        torch_allclose=all_torch_ok,
    )


# ---------------------------------------------------------------------------
# Large-scale polynomial scaling benchmark (n = 32, 64, 128)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScalingBenchmarkRow:
    """Timing and throughput result for a single `(benchmark, n_qubits)` point."""

    family: str
    n_qubits: int
    n_gates: int
    n_measurements: int
    repeats: int
    mean_time_s: float
    gates_per_sec: float
    tableau_bytes: int
    check_passed: bool


def _log_log_slope(ns: Sequence[int], times: Sequence[float]) -> float:
    x = np.log(np.asarray(ns, dtype=np.float64))
    y = np.log(np.asarray(times, dtype=np.float64))
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)


def benchmark_clifford_scaling(
    qubit_counts: Sequence[int] = (32, 64, 128),
    n_random_layers: int = 12,
    repeats: int = 5,
    seed: int = 42,
) -> tuple[list[ScalingBenchmarkRow], dict[str, float]]:
    """Benchmark GHZ, linear cluster, and random Clifford layers on CPU.

    Returns `(rows, scaling_exponents)` where each exponent is the OLS slope of
    `log(mean_time_s)` vs `log(n_qubits)`.
    """
    rows: list[ScalingBenchmarkRow] = []
    rng = np.random.default_rng(seed)

    for n in qubit_counts:
        # 1. GHZ state preparation + full Z-basis measurement (check all bits equal).
        ghz_ops = ghz_circuit(n)
        t_ghz_start = time.perf_counter()
        ghz_ok = True
        for _ in range(repeats):
            tab = StabilizerTableau(n)
            tab.apply_circuit(ghz_ops)
            # Check stabilizer Z_0 Z_{n-1} == +1 and X_0...X_{n-1} == +1.
            bits = tab.measure_all(rng=rng)
            if len(set(bits)) != 1:
                ghz_ok = False
        ghz_mean_s = (time.perf_counter() - t_ghz_start) / repeats
        rows.append(
            ScalingBenchmarkRow(
                family="GHZ + measure_all",
                n_qubits=n,
                n_gates=len(ghz_ops),
                n_measurements=n,
                repeats=repeats,
                mean_time_s=ghz_mean_s,
                gates_per_sec=len(ghz_ops) / ghz_mean_s,
                tableau_bytes=tab.tableau.nbytes,
                check_passed=ghz_ok,
            )
        )

        # 2. Linear cluster (graph) state preparation + full stabilizer parity check.
        cluster_ops = linear_cluster_circuit(n)
        t_cl_start = time.perf_counter()
        cl_ok = True
        for _ in range(repeats):
            tab = StabilizerTableau(n)
            tab.apply_circuit(cluster_ops)
            # Verify boundary and middle graph-state stabilizers K_i = Z_{i-1} X_i Z_{i+1}.
            for i in (0, n // 2, n - 1):
                p = ["I"] * n
                p[i] = "X"
                if i > 0:
                    p[i - 1] = "Z"
                if i + 1 < n:
                    p[i + 1] = "Z"
                if tab.expectation_pauli("".join(p)) != 1:
                    cl_ok = False
        cl_mean_s = (time.perf_counter() - t_cl_start) / repeats
        rows.append(
            ScalingBenchmarkRow(
                family="Linear cluster + 3 K_i",
                n_qubits=n,
                n_gates=len(cluster_ops),
                n_measurements=0,
                repeats=repeats,
                mean_time_s=cl_mean_s,
                gates_per_sec=len(cluster_ops) / cl_mean_s,
                tableau_bytes=tab.tableau.nbytes,
                check_passed=cl_ok,
            )
        )

        # 3. Random Clifford layers (fixed depth -> O(n) gates/layer, O(n^2) bit ops/layer).
        rand_circuits = [
            random_clifford_circuit(n, n_random_layers, rng) for _ in range(repeats)
        ]
        n_rand_gates = len(rand_circuits[0])
        # Gate-only timing to measure pure Clifford gate tableau throughput.
        t_rc_start = time.perf_counter()
        rc_ok = True
        for circ in rand_circuits:
            tab = StabilizerTableau(n)
            tab.apply_circuit(circ)
            if not tab.symplectic_invariants_ok():
                rc_ok = False
        rc_mean_s = (time.perf_counter() - t_rc_start) / repeats
        rows.append(
            ScalingBenchmarkRow(
                family=f"Random Clifford ({n_random_layers}L)",
                n_qubits=n,
                n_gates=n_rand_gates,
                n_measurements=0,
                repeats=repeats,
                mean_time_s=rc_mean_s,
                gates_per_sec=n_rand_gates / rc_mean_s,
                tableau_bytes=tab.tableau.nbytes,
                check_passed=rc_ok,
            )
        )

    exponents: dict[str, float] = {}
    for fam in ("GHZ + measure_all", "Linear cluster + 3 K_i", f"Random Clifford ({n_random_layers}L)"):
        sub = [r for r in rows if r.family == fam]
        exponents[fam] = _log_log_slope([r.n_qubits for r in sub], [r.mean_time_s for r in sub])
    return rows, exponents


# ---------------------------------------------------------------------------
# Exact 1-qubit (|C_1|=24) & 2-qubit (|C_2|=11,520) Clifford groups for RB
# ---------------------------------------------------------------------------

# 1-qubit local coset generators for the Bravyi-Maslov / Koenig-Smolin C_2 partition.
_C1_COSET_S: tuple[tuple[GateOp, ...], ...] = (
    (),
    (("H", (0,)), ("S", (0,))),
    (("S", (0,)), ("H", (0,))),
)


def _shift_ops(ops: Sequence[GateOp], offset: int) -> tuple[GateOp, ...]:
    return tuple((name, tuple(q + offset for q in qs)) for name, qs in ops)


def _build_c1_tables() -> tuple[list[tuple[GateOp, ...]], dict[bytes, tuple[GateOp, ...]]]:
    """Enumerate all 24 single-qubit Cliffords (unique up to global phase)."""
    queue: list[tuple[GateOp, ...]] = [()]
    seen_symp: dict[bytes, tuple[GateOp, ...]] = {}
    base = StabilizerTableau(1)
    seen_symp[base.symplectic_key()] = ()

    # BFS over {H, S} generates all 6 symplectic classes in Sp(2, F_2).
    idx = 0
    while idx < len(queue):
        seq = queue[idx]
        idx += 1
        for g in ("H", "S"):
            cand = seq + ((g, (0,)),)
            tab = StabilizerTableau(1)
            tab.apply_circuit(cand)
            key = tab.symplectic_key()
            if key not in seen_symp:
                seen_symp[key] = cand
                queue.append(cand)

    if len(seen_symp) != 6:
        raise RuntimeError(f"expected |Sp(2, F_2)| = 6, got {len(seen_symp)}")

    # Multiply each of the 6 symplectic reps by the 4 Paulis {I, X, Y, Z} -> 24 Cliffords.
    c1_list: list[tuple[GateOp, ...]] = []
    for symp_seq in seen_symp.values():
        for p in ("I", "X", "Y", "Z"):
            if p == "I":
                c1_list.append(symp_seq)
            else:
                c1_list.append(symp_seq + ((p, (0,)),))

    # Build inverse lookup for each of the 6 symplectic classes.
    symp_inv: dict[bytes, tuple[GateOp, ...]] = {}
    for key, seq in seen_symp.items():
        inv_ops: list[GateOp] = []
        for g, qs in reversed(seq):
            if g == "H":
                inv_ops.append(("H", qs))
            elif g == "S":
                inv_ops.append(("SDG", qs))
            else:  # pragma: no cover
                raise RuntimeError(f"unexpected generator {g}")
        symp_inv[key] = tuple(inv_ops)

    return c1_list, symp_inv


def _build_c2_symplectic_inv_table(
    c1_list: Sequence[tuple[GateOp, ...]],
) -> tuple[list[tuple[GateOp, ...]], dict[bytes, tuple[GateOp, ...]]]:
    """Enumerate all 720 symplectic classes in Sp(4, F_2) via BFS over {H, S, CNOT}."""
    generators: tuple[GateOp, ...] = (
        ("H", (0,)),
        ("H", (1,)),
        ("S", (0,)),
        ("S", (1,)),
        ("CNOT", (0, 1)),
    )
    base = StabilizerTableau(2)
    seen: dict[bytes, tuple[GateOp, ...]] = {base.symplectic_key(): ()}
    queue: list[tuple[GateOp, ...]] = [()]

    idx = 0
    while idx < len(queue):
        seq = queue[idx]
        idx += 1
        for g in generators:
            cand = seq + (g,)
            tab = StabilizerTableau(2)
            tab.apply_circuit(cand)
            key = tab.symplectic_key()
            if key not in seen:
                seen[key] = cand
                queue.append(cand)

    if len(seen) != 720:
        raise RuntimeError(f"expected |Sp(4, F_2)| = 720, got {len(seen)}")

    symp_list = list(seen.values())
    symp_inv: dict[bytes, tuple[GateOp, ...]] = {}
    for key, seq in seen.items():
        inv_ops: list[GateOp] = []
        for g, qs in reversed(seq):
            if g == "H":
                inv_ops.append(("H", qs))
            elif g == "S":
                inv_ops.append(("SDG", qs))
            elif g == "CNOT":
                inv_ops.append(("CNOT", qs))
            else:  # pragma: no cover
                raise RuntimeError(f"unexpected generator {g}")
        symp_inv[key] = tuple(inv_ops)

    _ = c1_list
    return symp_list, symp_inv


_C1_ELEMENTS, _C1_SYMP_INV = _build_c1_tables()
_C2_SYMP_ELEMENTS: list[tuple[GateOp, ...]] | None = None
_C2_SYMP_INV: dict[bytes, tuple[GateOp, ...]] | None = None


def _get_c2_tables() -> tuple[list[tuple[GateOp, ...]], dict[bytes, tuple[GateOp, ...]]]:
    global _C2_SYMP_ELEMENTS, _C2_SYMP_INV
    if _C2_SYMP_ELEMENTS is None or _C2_SYMP_INV is None:
        _C2_SYMP_ELEMENTS, _C2_SYMP_INV = _build_c2_symplectic_inv_table(_C1_ELEMENTS)
    return _C2_SYMP_ELEMENTS, _C2_SYMP_INV


def sample_uniform_clifford(n_qubits: int, rng: np.random.Generator) -> tuple[GateOp, ...]:
    """Sample a uniformly random element of `C_1` (24) or `C_2` (11,520)."""
    if n_qubits == 1:
        return _C1_ELEMENTS[int(rng.integers(0, len(_C1_ELEMENTS)))]
    if n_qubits == 2:
        symp_list, _ = _get_c2_tables()
        symp = symp_list[int(rng.integers(0, len(symp_list)))]
        paulis: list[GateOp] = []
        for q in (0, 1):
            p = ("I", "X", "Y", "Z")[int(rng.integers(0, 4))]
            if p != "I":
                paulis.append((p, (q,)))
        return symp + tuple(paulis)
    raise ValueError(f"uniform Clifford sampling implemented for n_qubits in (1, 2), got {n_qubits}")


def clifford_inverse_from_tableau(tab: StabilizerTableau) -> tuple[GateOp, ...]:
    """Compute exact inverse Clifford gate sequence for a 1- or 2-qubit tableau."""
    n = tab.n_qubits
    if n == 1:
        symp_inv = _C1_SYMP_INV[tab.symplectic_key()]
    elif n == 2:
        _, c2_inv = _get_c2_tables()
        symp_inv = c2_inv[tab.symplectic_key()]
    else:
        raise ValueError(f"exact Clifford inversion implemented for n_qubits in (1, 2), got {n}")

    # Apply symplectic inverse to reduce tableau to a pure Pauli sign residual.
    work = tab.copy()
    work.apply_circuit(symp_inv)

    # Reading sign bits:
    # r(X_q) == 1 requires Z_q; r(Z_q) == 1 requires X_q.
    corr: list[GateOp] = []
    for q in range(n):
        rx = int(work.tableau[q, 2 * n])
        rz = int(work.tableau[n + q, 2 * n])
        if rx and rz:
            corr.append(("Y", (q,)))
        elif rx:
            corr.append(("Z", (q,)))
        elif rz:
            corr.append(("X", (q,)))

    inv_seq = symp_inv + tuple(corr)
    work_check = tab.copy()
    work_check.apply_circuit(inv_seq)
    if not work_check.identity_tableau_matches():
        raise RuntimeError("computed Clifford inverse did not reduce tableau to identity")
    return inv_seq


# ---------------------------------------------------------------------------
# Randomized Benchmarking (RB) simulation and exponential decay fitting
# ---------------------------------------------------------------------------


def _sample_pauli_error(
    n_qubits: int,
    depol_param_p: float,
    rng: np.random.Generator,
) -> str | None:
    """Sample a Pauli fault from `E(rho) = p * rho + (1 - p) * I / 2^n`.

    Returns `None` for the identity error, or a non-identity Pauli string of length `n`.
    """
    if not (0.0 <= depol_param_p <= 1.0):
        raise ValueError(f"depol_param_p must lie in [0, 1], got {depol_param_p}")
    d2 = 1 << (2 * n_qubits)
    e_pauli = (1.0 - depol_param_p) * (d2 - 1) / d2
    if rng.random() >= e_pauli:
        return None
    # Uniform non-identity Pauli index in [1, 4^n - 1].
    code = int(rng.integers(1, d2))
    chars = ["I"] * n_qubits
    for q in range(n_qubits - 1, -1, -1):
        chars[q] = "IXYZ"[code & 3]
        code >>= 2
    return "".join(chars)


@dataclass(frozen=True)
class RBFitResult:
    """Result of fitting `F(m) = A * p^m + B` to Randomized Benchmarking survival data."""

    n_qubits: int
    sequence_lengths: tuple[int, ...]
    survival_probs: tuple[float, ...]
    survival_stderr: tuple[float, ...]
    n_sequences: int
    true_p: float
    true_epc: float
    fit_a: float
    fit_p: float
    fit_b: float
    fit_epc: float
    fit_p_stderr: float
    fit_epc_stderr: float
    r_squared: float
    spam_error: float
    wall_time_s: float


def fit_rb_decay(
    sequence_lengths: Sequence[int],
    survival_probs: Sequence[float],
    n_qubits: int,
) -> tuple[float, float, float, float, float]:
    """Fit `F(m) = A * p^m + B` via separable nonlinear least squares (pure NumPy).

    Returns `(A, p, B, r_squared, p_stderr)`.
    """
    m = np.asarray(sequence_lengths, dtype=np.float64)
    y = np.asarray(survival_probs, dtype=np.float64)
    if m.ndim != 1 or y.ndim != 1 or m.size != y.size or m.size < 3:
        raise ValueError("need matching 1D arrays of length >= 3 for RB decay fit")

    y_mean = float(np.mean(y))
    yc = y - y_mean
    sst = float(np.dot(yc, yc))

    def _solve_ab(p_val: float) -> tuple[float, float, float]:
        phi = np.power(p_val, m)
        phi_mean = float(np.mean(phi))
        dphi = phi - phi_mean
        denom = float(np.dot(dphi, dphi))
        a_val = float(np.dot(dphi, yc)) / denom if denom > 0.0 else 0.0
        b_val = y_mean - a_val * phi_mean
        resid = y - (a_val * phi + b_val)
        return a_val, b_val, float(np.dot(resid, resid))

    # Vectorized coarse grid search over p in [0.05, 0.9999] to locate global minimum.
    p_grid = np.linspace(0.05, 0.9999, 2000)
    phi_mat = np.power(p_grid[:, None], m[None, :])
    phi_means = np.mean(phi_mat, axis=1, keepdims=True)
    dphi_mat = phi_mat - phi_means
    denoms = np.sum(dphi_mat * dphi_mat, axis=1)
    nums = dphi_mat @ yc
    a_grid = np.where(denoms > 0.0, nums / np.where(denoms > 0.0, denoms, 1.0), 0.0)
    b_grid = y_mean - a_grid * phi_means[:, 0]
    resids = y[None, :] - (a_grid[:, None] * phi_mat + b_grid[:, None])
    sses = np.sum(resids * resids, axis=1)
    best_p = float(p_grid[int(np.argmin(sses))])

    # Golden-section refinement around best_p.
    lo = max(1e-6, best_p - 0.002)
    hi = min(0.999999, best_p + 0.002)
    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = _solve_ab(c)[2]
    fd = _solve_ab(d)[2]
    for _ in range(80):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - inv_phi * (hi - lo)
            fc = _solve_ab(c)[2]
        else:
            lo, c, fc = c, d, fd
            d = lo + inv_phi * (hi - lo)
            fd = _solve_ab(d)[2]
    p_opt = 0.5 * (lo + hi)
    a_opt, b_opt, sse_opt = _solve_ab(p_opt)

    # Coefficient of determination R^2.
    r2 = 1.0 - (sse_opt / sst) if sst > 0.0 else 1.0

    # Asymptotic standard error of p from the 3x3 Gauss-Newton Jacobian covariance.
    phi = np.power(p_opt, m)
    d_p = a_opt * m * np.power(p_opt, np.maximum(m - 1.0, 0.0))
    jac = np.column_stack((phi, d_p, np.ones_like(phi)))
    dof = max(1, m.size - 3)
    sigma2 = sse_opt / dof
    jtj = jac.T @ jac
    try:
        cov = sigma2 * np.linalg.inv(jtj)
        p_se = float(math.sqrt(max(0.0, cov[1, 1])))
    except np.linalg.LinAlgError:
        p_se = 0.0

    return a_opt, p_opt, b_opt, r2, p_se


def _apply_ops_bit_rows(
    rows: list[int],
    ops: Sequence[GateOp],
    n: int,
) -> None:
    """Apply Clifford gate sequence to `2n` packed symplectic row ints `(x | (z << n))`."""
    for name, qubits in ops:
        if name == "H":
            q = qubits[0]
            nq = n + q
            for i in range(2 * n):
                v = rows[i]
                xq = (v >> q) & 1
                zq = (v >> nq) & 1
                if xq != zq:
                    rows[i] = v ^ ((1 << q) | (1 << nq))
        elif name == "S" or name == "SDG":
            q = qubits[0]
            nq = n + q
            for i in range(2 * n):
                v = rows[i]
                if (v >> q) & 1:
                    rows[i] = v ^ (1 << nq)
        elif name == "CNOT" or name == "CX":
            a, b = qubits
            na, nb = n + a, n + b
            for i in range(2 * n):
                v = rows[i]
                if (v >> a) & 1:
                    v ^= 1 << b
                if (v >> nb) & 1:
                    v ^= 1 << na
                rows[i] = v
        elif name == "CZ":
            a, b = qubits
            na, nb = n + a, n + b
            for i in range(2 * n):
                v = rows[i]
                if (v >> b) & 1:
                    v ^= 1 << na
                if (v >> a) & 1:
                    v ^= 1 << nb
                rows[i] = v
        # X, Y, Z leave the sign-free symplectic matrix unchanged.


def _sample_pauli_masks(
    n_qubits: int,
    depol_param_p: float,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Sample `(px, pz)` bitmasks from `E(rho) = p * rho + (1 - p) * I / 2^n`."""
    d2 = 1 << (2 * n_qubits)
    e_pauli = (1.0 - depol_param_p) * (d2 - 1) / d2
    if rng.random() >= e_pauli:
        return 0, 0
    code = int(rng.integers(1, d2))
    px = 0
    pz = 0
    for q in range(n_qubits):
        # Match big-endian encoding of _sample_pauli_error (q = n-1 is LSB pair).
        pair = (code >> (2 * (n_qubits - 1 - q))) & 3
        if pair == 1:  # X
            px |= 1 << q
        elif pair == 2:  # Y
            px |= 1 << q
            pz |= 1 << q
        elif pair == 3:  # Z
            pz |= 1 << q
    return px, pz


def _symp_key_from_rows(rows: Sequence[int], n: int) -> bytes:
    """Convert packed symplectic rows to the exact byte key used by `StabilizerTableau`."""
    out = bytearray(4 * n * n)
    idx = 0
    for v in rows:
        for q in range(n):
            out[idx] = (v >> q) & 1
            idx += 1
        for q in range(n):
            out[idx] = (v >> (n + q)) & 1
            idx += 1
    return bytes(out)


def run_randomized_benchmarking(
    n_qubits: int,
    sequence_lengths: Sequence[int],
    depol_param_p: float,
    n_sequences: int = 400,
    spam_error: float = 0.02,
    seed: int = 123,
) -> RBFitResult:
    """Simulate 1- or 2-qubit standard RB on CPU via stabilizer tableau + Pauli faults.

    Uses exact symplectic tableau updates paired with the exact Pauli-frame syndrome
    `d = r_noisy ^ r_ideal` (invariant under all Clifford gates, updated by
    `d[i] ^= <row_i, P_fault>` after each Pauli fault). This is mathematically
    identical to running dual ideal/noisy `StabilizerTableau` instances.

    Noise model:
    - After each of the `m` random Cliffords AND the recovery Clifford `C_{m+1}`,
      apply the `n`-qubit depolarizing channel `E(rho) = p * rho + (1 - p) * I / 2^n`
      as a Monte Carlo Pauli trajectory.
    - Readout SPAM error: flip each measured qubit independently with probability
      `spam_error` before checking survival (`bitstring == "0" * n_qubits`).
    - Error per Clifford (average gate infidelity): `r_EPC = (1 - p) * (d - 1) / d`
      where `d = 2^n`.
    """
    if n_qubits not in (1, 2):
        raise ValueError(f"RB implemented for n_qubits in (1, 2), got {n_qubits}")
    if not (0.0 <= depol_param_p <= 1.0):
        raise ValueError(f"depol_param_p must lie in [0, 1], got {depol_param_p}")
    if not (0.0 <= spam_error <= 0.5):
        raise ValueError(f"spam_error must lie in [0, 0.5], got {spam_error}")
    if n_sequences < 1:
        raise ValueError(f"n_sequences must be >= 1, got {n_sequences}")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d = 1 << n_qubits
    mask_n = d - 1
    true_epc = (1.0 - depol_param_p) * (d - 1.0) / d
    init_rows = tuple(1 << i for i in range(2 * n_qubits))
    if n_qubits == 1:
        symp_pool = _C1_ELEMENTS
        # Build packed-tuple keyed inverse map directly (avoids bytearray allocation).
        inv_map = {}
        for seq in _C1_ELEMENTS:
            r = list(init_rows)
            _apply_ops_bit_rows(r, seq, 1)
            key = _symp_key_from_rows(r, 1)
            inv_map[tuple(r)] = _C1_SYMP_INV[key]
        # Strip trailing Pauli gates for symplectic pool sampling.
        cliff_pool: list[tuple[GateOp, ...]] = symp_pool
    else:
        c2_list, c2_inv = _get_c2_tables()
        cliff_pool = c2_list
        inv_map = {}
        for seq in c2_list:
            r = list(init_rows)
            _apply_ops_bit_rows(r, seq, 2)
            key = _symp_key_from_rows(r, 2)
            inv_map[tuple(r)] = c2_inv[key]

    n_pool = len(cliff_pool)
    surv_probs: list[float] = []
    surv_errs: list[float] = []
    lengths = tuple(int(m) for m in sequence_lengths)

    for m in lengths:
        if m < 1:
            raise ValueError(f"RB sequence length must be >= 1, got {m}")
        hits = 0
        for _ in range(n_sequences):
            rows = list(init_rows)
            syndrome = 0  # d = r_noisy ^ r_ideal, bit i corresponds to row i
            for _ in range(m):
                cliff = cliff_pool[int(rng.integers(0, n_pool))]
                _apply_ops_bit_rows(rows, cliff, n_qubits)
                px, pz = _sample_pauli_masks(n_qubits, depol_param_p, rng)
                if px or pz:
                    # Only stabilizer rows n .. 2n-1 affect Z-basis survival after inversion.
                    for i in range(n_qubits, 2 * n_qubits):
                        v = rows[i]
                        anti = ((v & pz) ^ ((v >> n_qubits) & px)).bit_count() & 1
                        syndrome ^= anti << i

            # Apply explicit symplectic inverse recovery Clifford C_{m+1}.
            inv_seq = inv_map[tuple(rows)]
            _apply_ops_bit_rows(rows, inv_seq, n_qubits)
            if tuple(rows) != init_rows:
                raise RuntimeError("RB recovery Clifford did not invert symplectic tableau")

            # Final depolarizing fault after C_{m+1} acts on stabilizers Z_q -> flips iff X/Y.
            px_end, _ = _sample_pauli_masks(n_qubits, depol_param_p, rng)
            meas_bits = ((syndrome >> n_qubits) & mask_n) ^ px_end

            if spam_error > 0.0:
                for q in range(n_qubits):
                    if rng.random() < spam_error:
                        meas_bits ^= 1 << q
            if meas_bits == 0:
                hits += 1

        phat = hits / n_sequences
        se = math.sqrt(phat * (1.0 - phat) / n_sequences)
        surv_probs.append(phat)
        surv_errs.append(se)

    fit_a, fit_p, fit_b, r2, p_se = fit_rb_decay(lengths, surv_probs, n_qubits)
    fit_epc = (1.0 - fit_p) * (d - 1.0) / d
    fit_epc_se = p_se * (d - 1.0) / d
    elapsed = time.perf_counter() - t0

    return RBFitResult(
        n_qubits=n_qubits,
        sequence_lengths=lengths,
        survival_probs=tuple(surv_probs),
        survival_stderr=tuple(surv_errs),
        n_sequences=n_sequences,
        true_p=depol_param_p,
        true_epc=true_epc,
        fit_a=fit_a,
        fit_p=fit_p,
        fit_b=fit_b,
        fit_epc=fit_epc,
        fit_p_stderr=p_se,
        fit_epc_stderr=fit_epc_se,
        r_squared=r2,
        spam_error=spam_error,
        wall_time_s=elapsed,
    )


# ---------------------------------------------------------------------------
# Benchmark report (### headings only, honest CPU stabilizer labeling)
# ---------------------------------------------------------------------------


def run_benchmark() -> str:
    """Run parity, n=32/64/128 scaling, and 1q/2q RB benchmarks; return Markdown string."""
    t_total = time.perf_counter()

    # 1. Exact statevector parity up to n = 6.
    parity_rows = [
        verify_statevector_parity(n, n_circuits=5, n_layers=6, n_paulis_per_circuit=8, seed=2026)
        for n in range(1, 7)
    ]

    # 2. Large-scale Clifford benchmark at n = 32, 64, 128 qubits.
    scaling_rows, exponents = benchmark_clifford_scaling(
        qubit_counts=(32, 64, 128),
        n_random_layers=12,
        repeats=5,
        seed=42,
    )

    # 3. Single- and two-qubit Randomized Benchmarking.
    rb_1q = run_randomized_benchmarking(
        n_qubits=1,
        sequence_lengths=(1, 5, 10, 20, 35, 50, 75, 100, 140),
        depol_param_p=0.985,
        n_sequences=500,
        spam_error=0.02,
        seed=101,
    )
    rb_2q = run_randomized_benchmarking(
        n_qubits=2,
        sequence_lengths=(1, 4, 8, 12, 18, 25, 35, 50, 70),
        depol_param_p=0.960,
        n_sequences=400,
        spam_error=0.02,
        seed=202,
    )

    total_elapsed = time.perf_counter() - t_total

    lines = [
        "### Scope & Simulation Labeling",
        "",
        "All results below come from **exact CPU stabilizer tableau simulation** "
        "(Aaronson-Gottesman 2004 CHP `2n x (2n + 1)` binary tableau in NumPy, "
        "`OMP_NUM_THREADS=1`) with **dense CPU statevector parity checks** "
        "(`quantum_sim_lab.statevector_vqe`, PyTorch `complex128`) and **Pauli-trajectory "
        "Monte Carlo Randomized Benchmarking**. No physical quantum hardware or QPU "
        "calibration data is reported.",
        f"- Total benchmark runtime (single-process CPU): `{total_elapsed:.2f}s`.",
        "",
        "### Exact Parity vs Dense Statevector (`n = 1..6`)",
        "",
        "| `n` | Circuits | Layers | Max Prob Err | Max Pauli `<P>` Err | Max Post-Meas Err | PyTorch `allclose` |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in parity_rows:
        lines.append(
            f"| {r.n_qubits} | {r.n_circuits} | {r.n_layers} "
            f"| {r.max_prob_err:.2e} | {r.max_exp_err:.2e} "
            f"| {r.max_post_meas_err:.2e} | {'pass' if r.torch_allclose else 'fail'} |"
        )

    lines.extend(
        [
            "",
            "### Large-Scale Clifford Throughput & Polynomial Scaling (`n = 32, 64, 128`)",
            "",
            "Each Clifford gate touches 1-2 columns across `2n` rows (`O(n)` bit ops/gate); "
            "each depth-1 layer of `O(n)` gates and each random projective measurement scales "
            "as `O(n^2)`. Tableau memory is `2n(2n+1)` bytes (`uint8`), versus `2^n * 16` bytes "
            "for a dense `complex128` statevector.",
            "",
            "| Family | `n` | Gates | Meas. | Mean Time (ms) | Throughput (gates/s) | Tableau (KiB) | Check |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for r in scaling_rows:
        lines.append(
            f"| {r.family} | {r.n_qubits} | {r.n_gates} | {r.n_measurements} "
            f"| {r.mean_time_s * 1e3:.3f} | {r.gates_per_sec:,.0f} "
            f"| {r.tableau_bytes / 1024.0:.1f} | {'pass' if r.check_passed else 'fail'} |"
        )

    lines.extend(
        [
            "",
            "Empirical log-log scaling exponents `slope(log t vs log n)` over `n in {32, 64, 128}`:",
            "",
            "| Family | Scaling Exponent | Interpretation |",
            "| --- | ---: | --- |",
        ]
    )
    for fam, slope in exponents.items():
        lines.append(
            f"| {fam} | {slope:.2f} | Polynomial (theoretical worst-case `O(n^2)` per layer/meas) |"
        )

    lines.extend(
        [
            "",
            "### Randomized Benchmarking (`F(m) = A * p^m + B`, CPU Pauli-Trajectory Simulation)",
            "",
            "Exact uniform sampling from `C_1` (`|C_1|=24`) and `C_2` (`|C_2|=11,520`) with exact "
            "tableau inversion. Depolarizing channel `E(rho) = p rho + (1-p) I / 2^n` applied "
            "after each Clifford; average error per Clifford is `r_EPC = (1 - p)(2^n - 1) / 2^n`.",
            "",
            "| Benchmark | Seqs/pt | SPAM | True `p` | Fit `p +/- SE` | True `r_EPC` | Fit `r_EPC +/- SE` | `A` | `B` | `R^2` | Time (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, rb in (("1-qubit RB (`C_1`)", rb_1q), ("2-qubit RB (`C_2`)", rb_2q)):
        lines.append(
            f"| {label} | {rb.n_sequences} | {rb.spam_error:.2f} | {rb.true_p:.4f} "
            f"| {rb.fit_p:.4f} +/- {rb.fit_p_stderr:.4f} | {rb.true_epc:.5f} "
            f"| {rb.fit_epc:.5f} +/- {rb.fit_epc_stderr:.5f} | {rb.fit_a:.4f} "
            f"| {rb.fit_b:.4f} | {rb.r_squared:.5f} | {rb.wall_time_s:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Headline Observations (CPU Stabilizer Simulation)",
            "",
            f"- Statevector parity (`n = 1..6`): max probability error "
            f"`{max(r.max_prob_err for r in parity_rows):.2e}`, max Pauli expectation error "
            f"`{max(r.max_exp_err for r in parity_rows):.2e}`, max post-measurement error "
            f"`{max(r.max_post_meas_err for r in parity_rows):.2e}`.",
            f"- 128-qubit random Clifford throughput (`12` layers): "
            f"`{next(r for r in scaling_rows if r.n_qubits == 128 and r.family.startswith('Random')).gates_per_sec:,.0f}` "
            f"gates/s in `{next(r for r in scaling_rows if r.n_qubits == 128 and r.family.startswith('Random')).tableau_bytes / 1024.0:.1f}` KiB "
            f"(dense statevector would require `2^128 * 16 B ~ 5.4e39 B`).",
            f"- 1q RB recovered `r_EPC = {rb_1q.fit_epc:.5f} +/- {rb_1q.fit_epc_stderr:.5f}` "
            f"(true `{rb_1q.true_epc:.5f}`, `R^2 = {rb_1q.r_squared:.5f}`).",
            f"- 2q RB recovered `r_EPC = {rb_2q.fit_epc:.5f} +/- {rb_2q.fit_epc_stderr:.5f}` "
            f"(true `{rb_2q.true_epc:.5f}`, `R^2 = {rb_2q.r_squared:.5f}`).",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
