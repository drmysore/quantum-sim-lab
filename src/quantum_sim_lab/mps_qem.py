"""1D Matrix Product State (MPS) simulator and Quantum Error Mitigation (QEM) suite.

All computations run strictly on single-threaded CPU (PyTorch complex128 + NumPy)
for deterministic, reproducible verification. Nothing in this module measures
physical quantum hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Sequence

import numpy as np
import torch


COMPLEX_DTYPE = torch.complex128
REAL_DTYPE = torch.float64


def configure_single_thread() -> None:
    """Force single-threaded CPU execution for reproducible timings."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Standard gates and Pauli operators
# ---------------------------------------------------------------------------

def _c(arr: list[list[complex]]) -> torch.Tensor:
    return torch.tensor(arr, dtype=COMPLEX_DTYPE)


I_GATE = _c([[1.0, 0.0], [0.0, 1.0]])
X_GATE = _c([[0.0, 1.0], [1.0, 0.0]])
Y_GATE = _c([[0.0, -1.0j], [1.0j, 0.0]])
Z_GATE = _c([[1.0, 0.0], [0.0, -1.0]])
H_GATE = _c([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
S_GATE = _c([[1.0, 0.0], [0.0, 1.0j]])
T_GATE = _c([[1.0, 0.0], [0.0, complex(math.cos(math.pi / 4.0), math.sin(math.pi / 4.0))]])

CNOT_GATE = _c([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 0.0],
])
CZ_GATE = _c([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, -1.0],
])
SWAP_GATE = _c([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])

PAULIS_1Q: dict[str, torch.Tensor] = {
    "I": I_GATE,
    "X": X_GATE,
    "Y": Y_GATE,
    "Z": Z_GATE,
}

_PAULI_1Q_NP: dict[str, np.ndarray] = {
    k: v.numpy().copy() for k, v in PAULIS_1Q.items()
}


def rx_gate(theta: float) -> torch.Tensor:
    """Single-qubit X rotation exp(-i * theta/2 * X)."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return _c([[c, -1.0j * s], [-1.0j * s, c]])


def ry_gate(theta: float) -> torch.Tensor:
    """Single-qubit Y rotation exp(-i * theta/2 * Y)."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return _c([[c, -s], [s, c]])


def rz_gate(theta: float) -> torch.Tensor:
    """Single-qubit Z rotation exp(-i * theta/2 * Z)."""
    e_m = complex(math.cos(-theta / 2.0), math.sin(-theta / 2.0))
    e_p = complex(math.cos(theta / 2.0), math.sin(theta / 2.0))
    return _c([[e_m, 0.0], [0.0, e_p]])


def rzz_gate(theta: float) -> torch.Tensor:
    """Two-qubit ZZ rotation exp(-i * theta/2 * (Z x Z))."""
    e_m = complex(math.cos(-theta / 2.0), math.sin(-theta / 2.0))
    e_p = complex(math.cos(theta / 2.0), math.sin(theta / 2.0))
    return torch.diag(torch.tensor([e_m, e_p, e_p, e_m], dtype=COMPLEX_DTYPE))


def gate_dagger(gate: torch.Tensor) -> torch.Tensor:
    """Hermitian conjugate of a unitary gate matrix."""
    return gate.conj().T.contiguous()


def random_haar_unitary(dim: int, rng: np.random.Generator) -> torch.Tensor:
    """Sample a Haar-random unitary matrix of size dim x dim via Mezzadri QR."""
    z = (rng.standard_normal((dim, dim)) + 1.0j * rng.standard_normal((dim, dim))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0)
    q = q * phases
    return torch.from_numpy(np.ascontiguousarray(q, dtype=np.complex128))


def paulis_nq(n_qubits: int) -> list[tuple[str, torch.Tensor]]:
    """Return all 4^n tensor-product Pauli labels and matrices for small n."""
    if n_qubits not in (1, 2):
        raise ValueError(f"paulis_nq supports n_qubits in (1, 2), got {n_qubits}")
    if n_qubits == 1:
        return list(PAULIS_1Q.items())
    out: list[tuple[str, torch.Tensor]] = []
    for l1, p1 in PAULIS_1Q.items():
        for l2, p2 in PAULIS_1Q.items():
            out.append((l1 + l2, torch.kron(p1, p2).contiguous()))
    return out


def _paulis_nq_np(n_qubits: int) -> list[tuple[str, np.ndarray]]:
    return [(label, mat.numpy().copy()) for label, mat in paulis_nq(n_qubits)]


@dataclass(frozen=True)
class GateOp:
    """Immutable circuit gate operation."""

    name: str
    matrix: torch.Tensor
    qubits: tuple[int, ...]
    noisy: bool = True

    def dagger(self) -> GateOp:
        inv_name = self.name[:-4] if self.name.endswith("_dag") else f"{self.name}_dag"
        return GateOp(
            name=inv_name,
            matrix=gate_dagger(self.matrix),
            qubits=self.qubits,
            noisy=self.noisy,
        )


def build_ghz_circuit(n_qubits: int) -> list[GateOp]:
    """Build an N-qubit nearest-neighbor GHZ preparation circuit."""
    if n_qubits < 2:
        raise ValueError(f"GHZ circuit requires at least 2 qubits, got {n_qubits}")
    ops = [GateOp("H", H_GATE, (0,))]
    for i in range(n_qubits - 1):
        ops.append(GateOp("CNOT", CNOT_GATE, (i, i + 1)))
    return ops


def build_brickwork_circuit(
    n_qubits: int,
    depth: int,
    seed: int = 0,
) -> list[GateOp]:
    """Build a 1D random Haar SU(4)/U(4) nearest-neighbor brickwork circuit."""
    if n_qubits < 2:
        raise ValueError(f"Brickwork circuit requires at least 2 qubits, got {n_qubits}")
    if depth < 0:
        raise ValueError(f"depth must be non-negative, got {depth}")
    rng = np.random.default_rng(seed)
    ops: list[GateOp] = []
    for layer in range(depth):
        start = layer % 2
        for q in range(start, n_qubits - 1, 2):
            u = random_haar_unitary(4, rng)
            ops.append(GateOp(f"U4_L{layer}_Q{q}", u, (q, q + 1)))
    return ops


def build_mitigation_test_circuit(
    n_qubits: int = 2,
    n_entangling_layers: int = 3,
    seed: int = 7,
) -> list[GateOp]:
    """Build a non-Clifford parameterized circuit suited for ZNE/PEC studies."""
    if n_qubits < 2:
        raise ValueError(f"n_qubits must be >= 2, got {n_qubits}")
    rng = np.random.default_rng(seed)
    ops: list[GateOp] = []
    for layer in range(n_entangling_layers):
        for q in range(n_qubits):
            theta = float(rng.uniform(0.15, 0.55))
            phi = float(rng.uniform(0.10, 0.45))
            ops.append(GateOp(f"RY_L{layer}_Q{q}", ry_gate(theta), (q,)))
            ops.append(GateOp(f"RZ_L{layer}_Q{q}", rz_gate(phi), (q,)))
        if n_qubits == 2:
            ops.append(GateOp(f"CNOT_L{layer}_Q0", CNOT_GATE, (0, 1)))
        else:
            for q in range(layer % 2, n_qubits - 1, 2):
                ops.append(GateOp(f"CNOT_L{layer}_Q{q}", CNOT_GATE, (q, q + 1)))
    return ops


# ---------------------------------------------------------------------------
# 1D Matrix Product State (MPS) Simulator
# ---------------------------------------------------------------------------

class MPS:
    """1D Matrix Product State tensor network simulator.

    Site tensor convention:
        tensors[i].shape == (chi_left, 2, chi_right)
    with boundary dimensions tensors[0].shape[0] == 1 and tensors[-1].shape[2] == 1.
    """

    def __init__(
        self,
        n_qubits: int,
        max_bond_dim: int = 64,
        cutoff: float = 0.0,
        dtype: torch.dtype = COMPLEX_DTYPE,
    ) -> None:
        if n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        if max_bond_dim < 1:
            raise ValueError(f"max_bond_dim must be >= 1, got {max_bond_dim}")
        if cutoff < 0.0:
            raise ValueError(f"cutoff must be >= 0, got {cutoff}")
        self.n_qubits = n_qubits
        self.max_bond_dim = max_bond_dim
        self.cutoff = cutoff
        self.dtype = dtype
        self.tensors: list[torch.Tensor] = []
        for _ in range(n_qubits):
            t = torch.zeros((1, 2, 1), dtype=dtype)
            t[0, 0, 0] = 1.0
            self.tensors.append(t)
        self._center: int | None = 0
        self.discarded_weight: float = 0.0
        self.max_truncation_error: float = 0.0
        self.fidelity_lower_bound: float = 1.0
        self.truncation_events: int = 0

    @classmethod
    def from_statevector(
        cls,
        psi: torch.Tensor,
        max_bond_dim: int = 64,
        cutoff: float = 0.0,
    ) -> MPS:
        """Construct an MPS from a dense 2^N statevector via sequential SVD."""
        flat = psi.reshape(-1).to(dtype=COMPLEX_DTYPE)
        dim = flat.numel()
        if dim == 0 or (dim & (dim - 1)) != 0:
            raise ValueError(f"Statevector length must be a power of 2, got {dim}")
        n_qubits = int(round(math.log2(dim)))
        mps = cls(n_qubits, max_bond_dim=max_bond_dim, cutoff=cutoff)
        mps.tensors = []
        rem = flat.reshape(1, dim)
        chi_left = 1
        for _ in range(n_qubits - 1):
            mat = rem.reshape(chi_left * 2, -1)
            u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            u, s, vh, err = _truncate_svd(u, s, vh, max_bond_dim=max_bond_dim, cutoff=cutoff, renormalize=False)
            mps._record_truncation(err)
            chi_right = s.numel()
            mps.tensors.append(u.reshape(chi_left, 2, chi_right).contiguous())
            rem = torch.diag(s.to(dtype=COMPLEX_DTYPE)) @ vh
            chi_left = chi_right
        mps.tensors.append(rem.reshape(chi_left, 2, 1).contiguous())
        mps._center = n_qubits - 1
        return mps

    def clone(self) -> MPS:
        """Return a deep copy of this MPS."""
        copy = MPS(
            self.n_qubits,
            max_bond_dim=self.max_bond_dim,
            cutoff=self.cutoff,
            dtype=self.dtype,
        )
        copy.tensors = [t.clone() for t in self.tensors]
        copy._center = self._center
        copy.discarded_weight = self.discarded_weight
        copy.max_truncation_error = self.max_truncation_error
        copy.fidelity_lower_bound = self.fidelity_lower_bound
        copy.truncation_events = self.truncation_events
        return copy

    @property
    def bond_dims(self) -> list[int]:
        """Internal bond dimensions between consecutive sites."""
        return [t.shape[2] for t in self.tensors[:-1]]

    @property
    def max_current_bond_dim(self) -> int:
        """Largest bond dimension currently present in the MPS."""
        return max(self.bond_dims, default=1)

    @property
    def total_parameters(self) -> int:
        """Total number of complex amplitudes stored across all MPS tensors."""
        return sum(t.numel() for t in self.tensors)

    @property
    def orthogonality_center(self) -> int | None:
        """Current orthogonality center index, or None if not canonicalized."""
        return self._center

    def _record_truncation(self, err: float) -> None:
        if err > 0.0:
            self.discarded_weight += err
            self.max_truncation_error = max(self.max_truncation_error, err)
            self.fidelity_lower_bound *= max(0.0, 1.0 - err)
            self.truncation_events += 1

    def left_canonicalize_site(self, site: int) -> None:
        """QR-orthogonalize site tensor to be left-isometric and push R to site + 1."""
        if site < 0 or site >= self.n_qubits - 1:
            raise IndexError(f"Cannot left-canonicalize site {site} for N={self.n_qubits}")
        a = self.tensors[site]
        chi_l, phys, chi_r = a.shape
        q, r = torch.linalg.qr(a.reshape(chi_l * phys, chi_r), mode="reduced")
        new_chi = q.shape[1]
        self.tensors[site] = q.reshape(chi_l, phys, new_chi).contiguous()
        self.tensors[site + 1] = torch.einsum("ab,bsc->asc", r, self.tensors[site + 1]).contiguous()

    def right_canonicalize_site(self, site: int) -> None:
        """QR-orthogonalize site tensor to be right-isometric and push L to site - 1."""
        if site <= 0 or site >= self.n_qubits:
            raise IndexError(f"Cannot right-canonicalize site {site} for N={self.n_qubits}")
        a = self.tensors[site]
        chi_l, phys, chi_r = a.shape
        # QR on A^T gives A^T = Q R => A = R^T Q^T, with rows of Q^T orthonormal.
        mat = a.reshape(chi_l, phys * chi_r).T.contiguous()
        q, r = torch.linalg.qr(mat, mode="reduced")
        new_chi = q.shape[1]
        l_mat = r.T.contiguous()
        b = q.T.contiguous().reshape(new_chi, phys, chi_r)
        self.tensors[site] = b
        self.tensors[site - 1] = torch.einsum("asb,bc->asc", self.tensors[site - 1], l_mat).contiguous()

    def canonicalize(self, center: int) -> None:
        """Bring the MPS into mixed-canonical form with orthogonality center at `center`."""
        if center < 0 or center >= self.n_qubits:
            raise IndexError(f"center must be in [0, {self.n_qubits - 1}], got {center}")
        if self._center is None:
            for i in range(center):
                self.left_canonicalize_site(i)
            for i in range(self.n_qubits - 1, center, -1):
                self.right_canonicalize_site(i)
        elif self._center < center:
            for i in range(self._center, center):
                self.left_canonicalize_site(i)
        elif self._center > center:
            for i in range(self._center, center, -1):
                self.right_canonicalize_site(i)
        self._center = center

    def left_isometry_error(self, site: int) -> float:
        """Frobenius error ||sum_s A_s^dag A_s - I||_F at `site`."""
        a = self.tensors[site]
        chi_l, phys, chi_r = a.shape
        mat = a.reshape(chi_l * phys, chi_r)
        gram = mat.conj().T @ mat
        eye = torch.eye(chi_r, dtype=gram.dtype)
        return float(torch.linalg.norm(gram - eye).item())

    def right_isometry_error(self, site: int) -> float:
        """Frobenius error ||sum_s B_s B_s^dag - I||_F at `site`."""
        b = self.tensors[site]
        chi_l, phys, chi_r = b.shape
        mat = b.reshape(chi_l, phys * chi_r)
        gram = mat @ mat.conj().T
        eye = torch.eye(chi_l, dtype=gram.dtype)
        return float(torch.linalg.norm(gram - eye).item())

    def apply_single_qubit_gate(self, gate: torch.Tensor, qubit: int) -> None:
        """Apply a 2x2 single-qubit unitary on `qubit`."""
        if qubit < 0 or qubit >= self.n_qubits:
            raise IndexError(f"qubit {qubit} out of range for N={self.n_qubits}")
        if gate.shape != (2, 2):
            raise ValueError(f"Expected 2x2 gate, got {tuple(gate.shape)}")
        g = gate.to(dtype=self.dtype)
        self.tensors[qubit] = torch.einsum("ij,ajb->aib", g, self.tensors[qubit]).contiguous()

    def apply_two_qubit_gate(
        self,
        gate: torch.Tensor,
        qubit: int,
        max_bond_dim: int | None = None,
        cutoff: float | None = None,
        renormalize: bool = True,
    ) -> float:
        """Apply a nearest-neighbor 4x4 gate on (qubit, qubit + 1) with optimal SVD truncation.

        Returns the relative discarded Schmidt weight for this gate application.
        """
        if qubit < 0 or qubit >= self.n_qubits - 1:
            raise IndexError(f"Nearest-neighbor bond ({qubit}, {qubit + 1}) out of range for N={self.n_qubits}")
        if gate.shape != (4, 4):
            raise ValueError(f"Expected 4x4 gate, got {tuple(gate.shape)}")
        chi_cap = self.max_bond_dim if max_bond_dim is None else max_bond_dim
        cut = self.cutoff if cutoff is None else cutoff
        if chi_cap < 1:
            raise ValueError(f"max_bond_dim must be >= 1, got {chi_cap}")

        # Place orthogonality center on the active bond so SVD truncation is L2-optimal.
        if self._center is None or self._center < qubit:
            self.canonicalize(qubit)
        elif self._center > qubit + 1:
            self.canonicalize(qubit + 1)

        a = self.tensors[qubit]
        b = self.tensors[qubit + 1]
        chi_l = a.shape[0]
        chi_r = b.shape[2]
        g = gate.to(dtype=self.dtype).reshape(2, 2, 2, 2)

        theta = torch.einsum("asb,btc->astc", a, b)
        theta_p = torch.einsum("ijst,astc->aijc", g, theta).reshape(chi_l * 2, 2 * chi_r)

        u, s, vh = torch.linalg.svd(theta_p, full_matrices=False)
        u, s, vh, trunc_err = _truncate_svd(
            u, s, vh, max_bond_dim=chi_cap, cutoff=cut, renormalize=renormalize
        )
        self._record_truncation(trunc_err)

        new_chi = s.numel()
        self.tensors[qubit] = u.reshape(chi_l, 2, new_chi).contiguous()
        self.tensors[qubit + 1] = (torch.diag(s.to(dtype=self.dtype)) @ vh).reshape(new_chi, 2, chi_r).contiguous()
        self._center = qubit + 1
        return trunc_err

    def apply_circuit(
        self,
        ops: Sequence[GateOp],
        max_bond_dim: int | None = None,
        cutoff: float | None = None,
        renormalize: bool = True,
    ) -> float:
        """Apply a sequence of nearest-neighbor single- and two-qubit gates."""
        max_err = 0.0
        for op in ops:
            if len(op.qubits) == 1:
                self.apply_single_qubit_gate(op.matrix, op.qubits[0])
            elif len(op.qubits) == 2:
                q0, q1 = op.qubits
                if q1 != q0 + 1:
                    raise ValueError(
                        f"MPS apply_circuit requires adjacent ordered qubits (q, q+1), got {op.qubits} for {op.name}"
                    )
                err = self.apply_two_qubit_gate(
                    op.matrix, q0, max_bond_dim=max_bond_dim, cutoff=cutoff, renormalize=renormalize
                )
                max_err = max(max_err, err)
            else:
                raise ValueError(f"Unsupported gate arity {len(op.qubits)} for {op.name}")
        return max_err

    def norm(self) -> float:
        """Compute exact Euclidean norm ||psi|| of the MPS."""
        if self._center is not None:
            return float(torch.linalg.norm(self.tensors[self._center]).item())
        env = torch.ones((1, 1), dtype=self.dtype)
        for t in self.tensors:
            env = torch.einsum("ab,asc,bsd->cd", env, t.conj(), t)
        val = float(env[0, 0].real.item())
        return math.sqrt(max(0.0, val))

    def overlap(self, other: MPS) -> complex:
        """Compute exact inner product <self | other> without forming dense vectors."""
        if self.n_qubits != other.n_qubits:
            raise ValueError(f"Qubit count mismatch: {self.n_qubits} vs {other.n_qubits}")
        env = torch.ones((1, 1), dtype=self.dtype)
        for ta, tb in zip(self.tensors, other.tensors):
            env = torch.einsum("ab,asc,bsd->cd", env, ta.conj(), tb)
        return complex(env[0, 0].item())

    def fidelity(self, other: MPS) -> float:
        """Compute normalized state fidelity |<self|other>|^2 / (||self||^2 ||other||^2)."""
        n1 = self.norm()
        n2 = other.norm()
        if n1 == 0.0 or n2 == 0.0:
            return 0.0
        ov = self.overlap(other)
        return float((abs(ov) ** 2) / ((n1 ** 2) * (n2 ** 2)))

    def singular_values(self, bond: int) -> torch.Tensor:
        """Return normalized Schmidt singular values across cut {0..bond} | {bond+1..N-1}."""
        if bond < 0 or bond >= self.n_qubits - 1:
            raise IndexError(f"bond must be in [0, {self.n_qubits - 2}], got {bond}")
        self.canonicalize(bond)
        a = self.tensors[bond]
        chi_l, phys, chi_r = a.shape
        s = torch.linalg.svdvals(a.reshape(chi_l * phys, chi_r)).to(dtype=REAL_DTYPE)
        s_norm = torch.linalg.norm(s)
        if float(s_norm.item()) > 0.0:
            s = s / s_norm
        return s

    def entanglement_entropy(self, bond: int, base: float = 2.0) -> float:
        """Von Neumann bipartite entanglement entropy across cut {0..bond} | {bond+1..N-1}."""
        if base <= 0.0 or base == 1.0:
            raise ValueError(f"Invalid logarithm base {base}")
        s = self.singular_values(bond)
        probs = s ** 2
        probs = probs[probs > 1e-30]
        if probs.numel() == 0:
            return 0.0
        entropy_nats = float((-torch.sum(probs * torch.log(probs))).item())
        return entropy_nats / math.log(base)

    def entanglement_profile(self, base: float = 2.0) -> list[float]:
        """Entanglement entropy across every bond 0..N-2."""
        return [self.entanglement_entropy(b, base=base) for b in range(self.n_qubits - 1)]

    def expectation_pauli_string(self, paulis: dict[int, torch.Tensor | str]) -> float:
        """Compute exact <psi| (x_i P_i) |psi> / <psi|psi> via transfer-matrix contraction."""
        env = torch.ones((1, 1), dtype=self.dtype)
        for q, t in enumerate(self.tensors):
            if q in paulis:
                op = paulis[q]
                mat = PAULIS_1Q[op] if isinstance(op, str) else op.to(dtype=self.dtype)
                env = torch.einsum("ab,asc,st,btd->cd", env, t.conj(), mat, t)
            else:
                env = torch.einsum("ab,asc,bsd->cd", env, t.conj(), t)
        # Re-use norm^2 denominator cleanly.
        norm_sq = self.norm() ** 2
        if norm_sq == 0.0:
            raise ValueError("Cannot compute expectation value of a zero-norm MPS")
        return float((env[0, 0] / norm_sq).real.item())

    def expectation_z(self, qubit: int) -> float:
        """Compute exact <Z_qubit>."""
        if qubit < 0 or qubit >= self.n_qubits:
            raise IndexError(f"qubit {qubit} out of range for N={self.n_qubits}")
        return self.expectation_pauli_string({qubit: "Z"})

    def expectation_zz(self, q1: int, q2: int) -> float:
        """Compute exact <Z_q1 Z_q2>."""
        if q1 == q2:
            return 1.0
        return self.expectation_pauli_string({q1: "Z", q2: "Z"})

    def to_statevector(self, max_qubits: int = 16) -> torch.Tensor:
        """Contract the MPS into a dense 2^N statevector (big-endian qubit ordering)."""
        if self.n_qubits > max_qubits:
            raise ValueError(
                f"Refusing dense contraction for N={self.n_qubits} > max_qubits={max_qubits}"
            )
        state = self.tensors[0]  # (1, 2, chi_1)
        for t in self.tensors[1:]:
            state = torch.einsum("...a,asb->...sb", state, t)
        return state.reshape(-1).contiguous()


def _truncate_svd(
    u: torch.Tensor,
    s: torch.Tensor,
    vh: torch.Tensor,
    max_bond_dim: int,
    cutoff: float,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    s_real = s.to(dtype=REAL_DTYPE)
    total_sq = float(torch.sum(s_real ** 2).item())
    keep = min(s_real.numel(), max_bond_dim)
    if cutoff > 0.0 and keep > 1:
        above = int(torch.sum(s_real[:keep] > cutoff).item())
        keep = max(1, above)
    kept_s = s_real[:keep]
    kept_sq = float(torch.sum(kept_s ** 2).item())
    trunc_err = 0.0 if total_sq <= 0.0 else max(0.0, (total_sq - kept_sq) / total_sq)
    if renormalize and kept_sq > 0.0:
        kept_s = kept_s / math.sqrt(kept_sq / total_sq)
    return u[:, :keep], kept_s, vh[:keep, :], trunc_err


# ---------------------------------------------------------------------------
# Dense Statevector Reference (for exact parity checks up to N=10)
# ---------------------------------------------------------------------------

def simulate_dense(n_qubits: int, ops: Sequence[GateOp]) -> torch.Tensor:
    """Exact dense statevector simulation in big-endian qubit ordering."""
    if n_qubits > 14:
        raise ValueError(f"Dense reference restricted to N<=14, got N={n_qubits}")
    state = torch.zeros((2,) * n_qubits, dtype=COMPLEX_DTYPE)
    state[(0,) * n_qubits] = 1.0
    for op in ops:
        if len(op.qubits) == 1:
            q = op.qubits[0]
            g = op.matrix.to(dtype=COMPLEX_DTYPE)
            res = torch.tensordot(g, state, dims=([1], [q]))
            state = res.movedim(0, q).contiguous()
        elif len(op.qubits) == 2:
            q0, q1 = op.qubits
            g = op.matrix.to(dtype=COMPLEX_DTYPE).reshape(2, 2, 2, 2)
            res = torch.tensordot(g, state, dims=([2, 3], [q0, q1]))
            # res axes: [0:new_q0, 1:new_q1, remaining qubits in original order]
            rem_axes = [i for i in range(n_qubits) if i not in (q0, q1)]
            perm_src = [0, 1] + [2 + idx for idx in range(len(rem_axes))]
            target_order = [q0, q1] + rem_axes
            inv_perm = [0] * n_qubits
            for src_axis, tgt_axis in zip(perm_src, target_order):
                inv_perm[tgt_axis] = src_axis
            state = res.permute(inv_perm).contiguous()
        else:
            raise ValueError(f"Unsupported gate arity {len(op.qubits)}")
    return state.reshape(-1)


def dense_entanglement_entropy(
    psi: torch.Tensor,
    n_qubits: int,
    bond: int,
    base: float = 2.0,
) -> float:
    """Exact bipartite von Neumann entropy of a dense statevector across cut 0..bond | bond+1..N-1."""
    left_dim = 2 ** (bond + 1)
    right_dim = 2 ** (n_qubits - bond - 1)
    s = torch.linalg.svdvals(psi.reshape(left_dim, right_dim)).to(dtype=REAL_DTYPE)
    s_norm = torch.linalg.norm(s)
    if float(s_norm.item()) > 0.0:
        s = s / s_norm
    probs = s ** 2
    probs = probs[probs > 1e-30]
    if probs.numel() == 0:
        return 0.0
    return float((-torch.sum(probs * torch.log(probs))).item()) / math.log(base)


def dense_expectation_pauli(
    psi: torch.Tensor,
    n_qubits: int,
    paulis: dict[int, str],
) -> float:
    """Exact <psi | P | psi> on a dense statevector."""
    state = psi.reshape((2,) * n_qubits)
    out = state
    for q, label in paulis.items():
        g = PAULIS_1Q[label].to(dtype=COMPLEX_DTYPE)
        out = torch.tensordot(g, out, dims=([1], [q])).movedim(0, q)
    num = torch.vdot(state.reshape(-1), out.reshape(-1))
    den = torch.vdot(state.reshape(-1), state.reshape(-1))
    return float((num / den).real.item())


# ---------------------------------------------------------------------------
# Noisy Density-Matrix Simulator & QEM Suite (ZNE + PEC)
# ---------------------------------------------------------------------------

def _apply_unitary_np(rho: np.ndarray, gate: np.ndarray, qubits: tuple[int, ...], n_qubits: int) -> np.ndarray:
    """Apply gate rho gate^dag on subsystem `qubits` using tensor reshapes."""
    dim = 1 << n_qubits
    k = len(qubits)
    if k == n_qubits and qubits == tuple(range(n_qubits)):
        return gate @ rho @ gate.conj().T
    t = rho.reshape((2,) * (2 * n_qubits))
    if k == 1:
        q = qubits[0]
        # Left action on ket axis q.
        left = np.tensordot(gate, t, axes=([1], [q]))
        left = np.moveaxis(left, 0, q)
        # Right action on bra axis n_qubits + q: multiply by gate.conj() on the right.
        bra_ax = n_qubits + q
        out = np.tensordot(left, gate.conj(), axes=([bra_ax], [1]))
        out = np.moveaxis(out, -1, bra_ax)
        return out.reshape(dim, dim)
    if k == 2:
        q0, q1 = qubits
        g4 = gate.reshape(2, 2, 2, 2)
        left = np.tensordot(g4, t, axes=([2, 3], [q0, q1]))
        rem_ket = [i for i in range(n_qubits) if i not in (q0, q1)]
        order_left = [q0, q1] + rem_ket + list(range(n_qubits, 2 * n_qubits))
        inv_left = [0] * (2 * n_qubits)
        for src, tgt in enumerate(order_left):
            inv_left[tgt] = src
        left = np.transpose(left, inv_left)

        b0, b1 = n_qubits + q0, n_qubits + q1
        out = np.tensordot(left, g4.conj(), axes=([b0, b1], [2, 3]))
        rem_bra = [i for i in range(n_qubits, 2 * n_qubits) if i not in (b0, b1)]
        order_right = list(range(n_qubits)) + rem_bra + [b0, b1]
        inv_right = [0] * (2 * n_qubits)
        for src, tgt in enumerate(order_right):
            inv_right[tgt] = src
        out = np.transpose(out, inv_right)
        return out.reshape(dim, dim)
    raise ValueError(f"Unsupported gate arity {k}")


def _pauli_tensor_np(label: str) -> np.ndarray:
    mat = _PAULI_1Q_NP[label[0]]
    for ch in label[1:]:
        mat = np.kron(mat, _PAULI_1Q_NP[ch])
    return mat


def _depolarizing_partial_trace_np(rho: np.ndarray, qubits: tuple[int, ...], n_qubits: int) -> np.ndarray:
    """Compute (I_S / d_S) x Tr_S(rho) exactly without looping over 4^k Paulis."""
    dim = 1 << n_qubits
    k = len(qubits)
    if k == n_qubits:
        return (np.trace(rho) / float(dim)) * np.eye(dim, dtype=np.complex128)
    env_qubits = [i for i in range(n_qubits) if i not in qubits]
    perm = list(qubits) + env_qubits + [n_qubits + q for q in qubits] + [n_qubits + q for q in env_qubits]
    inv_perm = [0] * (2 * n_qubits)
    for src, tgt in enumerate(perm):
        inv_perm[tgt] = src
    d_s = 1 << k
    d_env = 1 << (n_qubits - k)
    reshaped = np.transpose(rho.reshape((2,) * (2 * n_qubits)), perm).reshape(d_s, d_env, d_s, d_env)
    reduced = np.einsum("aiaj->ij", reshaped)
    replaced = np.zeros_like(reshaped)
    idx = np.arange(d_s)
    replaced[idx, :, idx, :] = reduced / float(d_s)
    return np.transpose(replaced.reshape((2,) * (2 * n_qubits)), inv_perm).reshape(dim, dim)


class DensityMatrix:
    """Exact density-matrix simulator (NumPy/PyTorch complex128) for QEM studies."""

    def __init__(self, n_qubits: int, data: np.ndarray | None = None) -> None:
        if n_qubits < 1 or n_qubits > 6:
            raise ValueError(f"DensityMatrix supports 1 <= n_qubits <= 6, got {n_qubits}")
        self.n_qubits = n_qubits
        dim = 1 << n_qubits
        if data is None:
            rho = np.zeros((dim, dim), dtype=np.complex128)
            rho[0, 0] = 1.0
            self.data = rho
        else:
            if data.shape != (dim, dim):
                raise ValueError(f"Expected ({dim}, {dim}), got {data.shape}")
            self.data = np.asarray(data, dtype=np.complex128).copy()

    def apply_unitary(self, gate: torch.Tensor | np.ndarray, qubits: tuple[int, ...]) -> None:
        g = gate.detach().cpu().numpy() if isinstance(gate, torch.Tensor) else np.asarray(gate, dtype=np.complex128)
        self.data = _apply_unitary_np(self.data, g, qubits, self.n_qubits)

    def apply_depolarizing(self, qubits: tuple[int, ...], p: float) -> None:
        """Apply exact white-noise depolarizing channel: (1-p)*rho + (p/d^2)*sum_P P rho P."""
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Depolarizing probability p must be in [0, 1], got {p}")
        if p == 0.0:
            return
        max_mix = _depolarizing_partial_trace_np(self.data, qubits, self.n_qubits)
        self.data = (1.0 - p) * self.data + p * max_mix

    def apply_pauli_superoperator(self, qubits: tuple[int, ...], coeffs: dict[str, float]) -> None:
        """Apply linear Pauli superoperator sum_P c_P P rho P (supports negative c_P)."""
        out = np.zeros_like(self.data)
        for label, c in coeffs.items():
            if c == 0.0:
                continue
            pmat = _pauli_tensor_np(label)
            out = out + c * _apply_unitary_np(self.data, pmat, qubits, self.n_qubits)
        self.data = out

    def expectation(self, observable: torch.Tensor | np.ndarray) -> float:
        """Compute Re Tr(rho @ observable)."""
        obs = (
            observable.detach().cpu().numpy()
            if isinstance(observable, torch.Tensor)
            else np.asarray(observable, dtype=np.complex128)
        )
        return float(np.einsum("ij,ji->", self.data, obs).real)

    def trace(self) -> float:
        return float(np.trace(self.data).real)

    def purity(self) -> float:
        return float(np.einsum("ij,ji->", self.data, self.data).real)

    def to_tensor(self) -> torch.Tensor:
        return torch.from_numpy(self.data.copy())


def build_pauli_observable(n_qubits: int, paulis: dict[int, str]) -> torch.Tensor:
    """Build the dense 2^N x 2^N matrix for a Pauli string observable."""
    mat = PAULIS_1Q[paulis.get(0, "I")]
    for q in range(1, n_qubits):
        mat = torch.kron(mat, PAULIS_1Q[paulis.get(q, "I")])
    return mat.contiguous()


def run_noisy_density_matrix(
    n_qubits: int,
    ops: Sequence[GateOp],
    p_1q: float = 0.0,
    p_2q: float = 0.0,
) -> DensityMatrix:
    """Simulate a circuit with depolarizing noise after each noisy 1q/2q gate."""
    dm = DensityMatrix(n_qubits)
    for op in ops:
        dm.apply_unitary(op.matrix, op.qubits)
        if not op.noisy:
            continue
        if len(op.qubits) == 1 and p_1q > 0.0:
            dm.apply_depolarizing(op.qubits, p_1q)
        elif len(op.qubits) == 2 and p_2q > 0.0:
            dm.apply_depolarizing(op.qubits, p_2q)
    return dm


def simulate_noisy_expectation(
    n_qubits: int,
    ops: Sequence[GateOp],
    observable: torch.Tensor | np.ndarray,
    p_1q: float = 0.0,
    p_2q: float = 0.0,
) -> float:
    """Compute exact noisy expectation value Re Tr(rho_noisy @ observable)."""
    dm = run_noisy_density_matrix(n_qubits, ops, p_1q=p_1q, p_2q=p_2q)
    return dm.expectation(observable)


def _sample_pauli_expectation(mean_exp: float, n_shots: int, rng: np.random.Generator) -> float:
    """Sample a finite-shot estimate of a +/-1 eigenvalue Pauli observable."""
    if n_shots <= 0:
        raise ValueError(f"n_shots must be > 0, got {n_shots}")
    prob_plus = float(np.clip(0.5 * (1.0 + mean_exp), 0.0, 1.0))
    n_plus = int(rng.binomial(n_shots, prob_plus))
    return (2.0 * n_plus - n_shots) / float(n_shots)


# ---------------------------------------------------------------------------
# Zero-Noise Extrapolation (ZNE)
# ---------------------------------------------------------------------------

def fold_circuit_global(ops: Sequence[GateOp], scale_factor: float) -> list[GateOp]:
    """Global unitary folding: U -> U (U^dag U)^k plus optional partial suffix fold."""
    if scale_factor < 1.0:
        raise ValueError(f"scale_factor must be >= 1.0, got {scale_factor}")
    ops_list = list(ops)
    n_gates = len(ops_list)
    if n_gates == 0 or math.isclose(scale_factor, 1.0, abs_tol=1e-12):
        return ops_list

    n_full_folds = int(math.floor((scale_factor - 1.0) / 2.0 + 1e-12))
    rem = scale_factor - (1.0 + 2.0 * n_full_folds)
    n_suffix = int(round(rem * n_gates / 2.0))
    n_suffix = max(0, min(n_gates, n_suffix))

    folded = list(ops_list)
    inv_all = [g.dagger() for g in reversed(ops_list)]
    for _ in range(n_full_folds):
        folded.extend(inv_all)
        folded.extend(ops_list)

    if n_suffix > 0:
        suffix = ops_list[-n_suffix:]
        folded.extend([g.dagger() for g in reversed(suffix)])
        folded.extend(suffix)
    return folded


def fold_circuit_local(
    ops: Sequence[GateOp],
    scale_factor: float,
    seed: int = 0,
) -> list[GateOp]:
    """Local gate folding: g -> g (g^dag g)^k on each noisy gate, with fractional suffix."""
    if scale_factor < 1.0:
        raise ValueError(f"scale_factor must be >= 1.0, got {scale_factor}")
    ops_list = list(ops)
    noisy_indices = [i for i, g in enumerate(ops_list) if g.noisy]
    if not noisy_indices or math.isclose(scale_factor, 1.0, abs_tol=1e-12):
        return ops_list

    n_full_folds = int(math.floor((scale_factor - 1.0) / 2.0 + 1e-12))
    rem = scale_factor - (1.0 + 2.0 * n_full_folds)
    n_extra = int(round(rem * len(noisy_indices) / 2.0))
    n_extra = max(0, min(len(noisy_indices), n_extra))

    rng = np.random.default_rng(seed)
    extra_set = set(rng.choice(noisy_indices, size=n_extra, replace=False).tolist()) if n_extra > 0 else set()

    folded: list[GateOp] = []
    for idx, g in enumerate(ops_list):
        folded.append(g)
        if not g.noisy:
            continue
        k = n_full_folds + (1 if idx in extra_set else 0)
        if k > 0:
            g_dag = g.dagger()
            for _ in range(k):
                folded.append(g_dag)
                folded.append(g)
    return folded


def effective_noise_scale(ops_orig: Sequence[GateOp], ops_folded: Sequence[GateOp]) -> float:
    """Actual ratio of noisy gate counts between folded and original circuits."""
    n_orig = sum(1 for g in ops_orig if g.noisy)
    n_fold = sum(1 for g in ops_folded if g.noisy)
    if n_orig == 0:
        return 1.0
    return n_fold / float(n_orig)


def _check_extrapolation_inputs(scales: Sequence[float], values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(scales, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("scales and values must be 1D sequences of equal length")
    if x.size < 2:
        raise ValueError("At least 2 scale factors are required for extrapolation")
    if np.unique(x).size != x.size:
        raise ValueError("scale factors must be distinct")
    return x, y


@dataclass(frozen=True)
class ZNEResult:
    """Result of a Zero-Noise Extrapolation estimate."""

    value: float
    method: str
    folding: str
    scale_factors: tuple[float, ...]
    expectations: tuple[float, ...]
    weights: tuple[float, ...] | None
    variance_amplification: float


def linear_weights(scales: Sequence[float]) -> np.ndarray:
    """Exact OLS weights w such that intercept at lambda=0 is w @ y."""
    x = np.asarray(scales, dtype=np.float64)
    m = x.size
    x_bar = float(np.mean(x))
    sxx = float(np.sum((x - x_bar) ** 2))
    return (1.0 / m) - x_bar * (x - x_bar) / sxx


def richardson_weights(scales: Sequence[float]) -> np.ndarray:
    """Exact Lagrange weights w for Richardson extrapolation to lambda=0."""
    x = np.asarray(scales, dtype=np.float64)
    m = x.size
    w = np.ones(m, dtype=np.float64)
    for i in range(m):
        prod = 1.0
        for j in range(m):
            if i != j:
                prod *= -x[j] / (x[i] - x[j])
        w[i] = prod
    return w


def extrapolate_linear(scales: Sequence[float], values: Sequence[float], folding: str = "unknown") -> ZNEResult:
    """Linear OLS extrapolation to lambda=0."""
    x, y = _check_extrapolation_inputs(scales, values)
    w = linear_weights(x)
    val = float(np.dot(w, y))
    var_amp = float(np.sum(w ** 2))
    return ZNEResult(
        value=val,
        method="linear",
        folding=folding,
        scale_factors=tuple(float(v) for v in x),
        expectations=tuple(float(v) for v in y),
        weights=tuple(float(v) for v in w),
        variance_amplification=var_amp,
    )


def extrapolate_richardson(scales: Sequence[float], values: Sequence[float], folding: str = "unknown") -> ZNEResult:
    """Exact Richardson polynomial extrapolation to lambda=0."""
    x, y = _check_extrapolation_inputs(scales, values)
    w = richardson_weights(x)
    val = float(np.dot(w, y))
    var_amp = float(np.sum(w ** 2))
    return ZNEResult(
        value=val,
        method="richardson",
        folding=folding,
        scale_factors=tuple(float(v) for v in x),
        expectations=tuple(float(v) for v in y),
        weights=tuple(float(v) for v in w),
        variance_amplification=var_amp,
    )


def extrapolate_exponential(
    scales: Sequence[float],
    values: Sequence[float],
    folding: str = "unknown",
    allow_offset: bool = False,
) -> ZNEResult:
    """Exponential extrapolation to lambda=0.

    By default fits y(lambda) = a * exp(-c * lambda) via log-linear OLS when all
    values share a strict non-zero sign (exact zero-offset depolarizing model).
    With allow_offset=True and >= 3 points, fits y(lambda) = b + a * exp(-c * lambda)
    by deterministic grid search over c > 0 + closed-form OLS for (b, a).
    Falls back to linear extrapolation if y values cross zero with allow_offset=False.
    """
    x, y = _check_extrapolation_inputs(scales, values)

    if allow_offset and x.size >= 3:
        def _fit_for_c(c_val: float) -> tuple[float, float, float]:
            e_vec = np.exp(-c_val * x)
            design = np.column_stack([np.ones_like(e_vec), e_vec])
            params, *_ = np.linalg.lstsq(design, y, rcond=None)
            sse_val = float(np.sum((y - design @ params) ** 2))
            return sse_val, float(params[0]), float(params[1])

        grid = np.concatenate(([1e-4], np.geomspace(1e-3, 5.0, 200)))
        sses = [_fit_for_c(float(c_val))[0] for c_val in grid]
        best_idx = int(np.argmin(sses))
        lo = float(grid[max(0, best_idx - 1)])
        hi = float(grid[min(grid.size - 1, best_idx + 1)])
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        f1 = _fit_for_c(c1)[0]
        f2 = _fit_for_c(c2)[0]
        for _ in range(40):
            if f1 < f2:
                hi, c2, f2 = c2, c1, f1
                c1 = hi - phi * (hi - lo)
                f1 = _fit_for_c(c1)[0]
            else:
                lo, c1, f1 = c1, c2, f2
                c2 = lo + phi * (hi - lo)
                f2 = _fit_for_c(c2)[0]
        c = 0.5 * (lo + hi)
        _, b, a = _fit_for_c(c)
        val = b + a
        # Local delta-method variance amplification w.r.t. y at fixed c.
        e = np.exp(-c * x)
        design = np.column_stack([np.ones_like(e), e])
        pinv = np.linalg.pinv(design)
        w = np.array([1.0, 1.0]) @ pinv
        return ZNEResult(
            value=float(val),
            method="exponential_offset",
            folding=folding,
            scale_factors=tuple(float(v) for v in x),
            expectations=tuple(float(v) for v in y),
            weights=tuple(float(v) for v in w),
            variance_amplification=float(np.sum(w ** 2)),
        )

    if np.all(y > 0) or np.all(y < 0):
        sign = 1.0 if y[0] > 0 else -1.0
        log_y = np.log(np.abs(y))
        w = linear_weights(x)
        log_a = float(np.dot(w, log_y))
        val = float(sign * math.exp(log_a))
        # First-order delta method: dy_hat/dy_i = y_hat * (w_i / y_i).
        jac = val * (w / y)
        return ZNEResult(
            value=val,
            method="exponential",
            folding=folding,
            scale_factors=tuple(float(v) for v in x),
            expectations=tuple(float(v) for v in y),
            weights=tuple(float(v) for v in jac),
            variance_amplification=float(np.sum(jac ** 2)),
        )

    fallback = extrapolate_linear(x, y, folding=folding)
    return ZNEResult(
        value=fallback.value,
        method="exponential_fallback_linear",
        folding=folding,
        scale_factors=fallback.scale_factors,
        expectations=fallback.expectations,
        weights=fallback.weights,
        variance_amplification=fallback.variance_amplification,
    )


def extrapolate_zne(
    scales: Sequence[float],
    values: Sequence[float],
    method: str = "richardson",
    folding: str = "unknown",
) -> ZNEResult:
    """Dispatch ZNE extrapolation method."""
    if method == "linear":
        return extrapolate_linear(scales, values, folding=folding)
    if method == "richardson":
        return extrapolate_richardson(scales, values, folding=folding)
    if method == "exponential":
        return extrapolate_exponential(scales, values, folding=folding, allow_offset=False)
    if method == "exponential_offset":
        return extrapolate_exponential(scales, values, folding=folding, allow_offset=True)
    raise ValueError(f"Unknown extrapolation method: {method!r}")


def run_zne(
    n_qubits: int,
    ops: Sequence[GateOp],
    observable: torch.Tensor | np.ndarray,
    p_1q: float,
    p_2q: float,
    scale_factors: Sequence[float] = (1.0, 3.0, 5.0),
    folding: str = "local",
    method: str = "richardson",
    shots_per_scale: int | None = None,
    rng: np.random.Generator | None = None,
) -> ZNEResult:
    """Run Zero-Noise Extrapolation on a noisy density-matrix simulation."""
    if folding not in ("local", "global"):
        raise ValueError(f"folding must be 'local' or 'global', got {folding!r}")
    eff_scales: list[float] = []
    values: list[float] = []
    for lam in scale_factors:
        folded = fold_circuit_local(ops, lam) if folding == "local" else fold_circuit_global(ops, lam)
        eff_lam = effective_noise_scale(ops, folded)
        exact_val = simulate_noisy_expectation(n_qubits, folded, observable, p_1q=p_1q, p_2q=p_2q)
        if shots_per_scale is not None:
            if rng is None:
                rng = np.random.default_rng(0)
            val = _sample_pauli_expectation(exact_val, shots_per_scale, rng)
        else:
            val = exact_val
        eff_scales.append(eff_lam)
        values.append(val)
    return extrapolate_zne(eff_scales, values, method=method, folding=folding)


# ---------------------------------------------------------------------------
# Probabilistic Error Cancellation (PEC)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DepolarizingQPD:
    """Exact quasi-probability decomposition of the inverse depolarizing channel."""

    n_qubits: int
    p: float
    coeffs: dict[str, float]
    gamma: float
    probs: dict[str, float]
    signs: dict[str, int]


def depolarizing_inverse_qpd(n_qubits: int, p: float) -> DepolarizingQPD:
    """Compute exact QPD for E_p^{-1} where E_p(rho) = (1-p)*rho + (p/d^2)*sum_P P rho P.

    For d = 2^n:
        eta_I = (d^2 - p) / (d^2 * (1 - p))
        eta_P = -p / (d^2 * (1 - p))   for all P != I
        gamma = sum_P |eta_P| = (1 + (1 - 2/d^2) * p) / (1 - p)
    """
    if n_qubits not in (1, 2):
        raise ValueError(f"depolarizing_inverse_qpd supports n_qubits in (1, 2), got {n_qubits}")
    if not (0.0 <= p < 1.0):
        raise ValueError(f"Depolarizing error p must be in [0, 1), got {p}")
    d_sq = float(4 ** n_qubits)
    identity_label = "I" * n_qubits
    eta_i = (d_sq - p) / (d_sq * (1.0 - p))
    eta_p = -p / (d_sq * (1.0 - p))

    labels = [label for label, _ in paulis_nq(n_qubits)]
    coeffs: dict[str, float] = {}
    for label in labels:
        coeffs[label] = eta_i if label == identity_label else eta_p
    gamma = sum(abs(v) for v in coeffs.values())
    probs = {label: abs(v) / gamma for label, v in coeffs.items()}
    signs = {label: (1 if v >= 0.0 else -1) for label, v in coeffs.items()}
    return DepolarizingQPD(
        n_qubits=n_qubits,
        p=p,
        coeffs=coeffs,
        gamma=gamma,
        probs=probs,
        signs=signs,
    )


def verify_depolarizing_inverse(n_qubits: int, p: float, seed: int = 0) -> float:
    """Verify max Frobenius error ||E_p^{-1}(E_p(rho)) - rho||_F on a random mixed state."""
    rng = np.random.default_rng(seed)
    dim = 1 << n_qubits
    a = rng.standard_normal((dim, dim)) + 1.0j * rng.standard_normal((dim, dim))
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)

    dm = DensityMatrix(n_qubits, rho)
    qubits = tuple(range(n_qubits))
    dm.apply_depolarizing(qubits, p)
    qpd = depolarizing_inverse_qpd(n_qubits, p)
    dm.apply_pauli_superoperator(qubits, qpd.coeffs)
    return float(np.linalg.norm(dm.data - rho))


def pec_overhead(
    n_1q_gates: int,
    n_2q_gates: int,
    p_1q: float,
    p_2q: float,
) -> dict[str, float]:
    """Compute exact PEC sampling overhead Gamma = gamma_1q^L1 * gamma_2q^L2 and variance factor Gamma^2."""
    g1 = depolarizing_inverse_qpd(1, p_1q).gamma if n_1q_gates > 0 and p_1q > 0.0 else 1.0
    g2 = depolarizing_inverse_qpd(2, p_2q).gamma if n_2q_gates > 0 and p_2q > 0.0 else 1.0
    total_gamma = (g1 ** n_1q_gates) * (g2 ** n_2q_gates)
    return {
        "gamma_1q": g1,
        "gamma_2q": g2,
        "total_gamma": total_gamma,
        "variance_factor": total_gamma ** 2,
    }


def exact_pec_expectation(
    n_qubits: int,
    ops: Sequence[GateOp],
    observable: torch.Tensor | np.ndarray,
    p_1q: float,
    p_2q: float,
) -> float:
    """Apply exact inverse quasi-probability superoperators after every noisy gate.

    Recovers the noiseless expectation value to floating-point precision.
    """
    dm = DensityMatrix(n_qubits)
    qpd1 = depolarizing_inverse_qpd(1, p_1q) if p_1q > 0.0 else None
    qpd2 = depolarizing_inverse_qpd(2, p_2q) if p_2q > 0.0 else None

    for op in ops:
        dm.apply_unitary(op.matrix, op.qubits)
        if not op.noisy:
            continue
        if len(op.qubits) == 1 and qpd1 is not None:
            dm.apply_depolarizing(op.qubits, p_1q)
            dm.apply_pauli_superoperator(op.qubits, qpd1.coeffs)
        elif len(op.qubits) == 2 and qpd2 is not None:
            dm.apply_depolarizing(op.qubits, p_2q)
            dm.apply_pauli_superoperator(op.qubits, qpd2.coeffs)
    return dm.expectation(observable)


@dataclass(frozen=True)
class PECSampleResult:
    """Monte Carlo PEC estimator output and analytical overhead diagnostics."""

    estimate: float
    sample_std_error: float
    total_gamma: float
    variance_factor: float
    n_shots: int
    unique_circuits_evaluated: int
    theoretical_variance: float


def sample_pec_expectation(
    n_qubits: int,
    ops: Sequence[GateOp],
    observable: torch.Tensor | np.ndarray,
    p_1q: float,
    p_2q: float,
    n_shots: int,
    rng: np.random.Generator | None = None,
    ideal_expectation: float | None = None,
    exp_cache: dict[tuple[int, ...], float] | None = None,
) -> PECSampleResult:
    """Run Monte Carlo Probabilistic Error Cancellation for a +/-1 Pauli observable.

    Each shot independently samples one Pauli recovery operator per noisy gate
    from q_P = |eta_P| / gamma, accumulates sign sigma_s, evaluates the noisy
    circuit with those insertions, draws one +/-1 measurement outcome o_s, and
    forms the unbiased estimator mean_s(Gamma * sigma_s * o_s).
    """
    if n_shots <= 0:
        raise ValueError(f"n_shots must be > 0, got {n_shots}")
    if rng is None:
        rng = np.random.default_rng(0)

    obs_np = (
        observable.detach().cpu().numpy()
        if isinstance(observable, torch.Tensor)
        else np.asarray(observable, dtype=np.complex128)
    )
    ops_list = list(ops)
    np_mats = [
        op.matrix.detach().cpu().numpy() if isinstance(op.matrix, torch.Tensor) else np.asarray(op.matrix)
        for op in ops_list
    ]

    qpd1 = depolarizing_inverse_qpd(1, p_1q) if p_1q > 0.0 else None
    qpd2 = depolarizing_inverse_qpd(2, p_2q) if p_2q > 0.0 else None

    active_positions: list[int] = []
    labels_list: list[list[str]] = []
    probs_list: list[np.ndarray] = []
    signs_list: list[np.ndarray] = []
    total_gamma = 1.0

    for idx, op in enumerate(ops_list):
        if not op.noisy:
            continue
        if len(op.qubits) == 1 and qpd1 is not None:
            active_positions.append(idx)
            lbls = list(qpd1.probs.keys())
            labels_list.append(lbls)
            probs_list.append(np.array([qpd1.probs[l] for l in lbls], dtype=np.float64))
            signs_list.append(np.array([qpd1.signs[l] for l in lbls], dtype=np.int8))
            total_gamma *= qpd1.gamma
        elif len(op.qubits) == 2 and qpd2 is not None:
            active_positions.append(idx)
            lbls = list(qpd2.probs.keys())
            labels_list.append(lbls)
            probs_list.append(np.array([qpd2.probs[l] for l in lbls], dtype=np.float64))
            signs_list.append(np.array([qpd2.signs[l] for l in lbls], dtype=np.int8))
            total_gamma *= qpd2.gamma

    n_active = len(active_positions)
    if n_active == 0:
        exact_val = simulate_noisy_expectation(n_qubits, ops_list, obs_np, p_1q=p_1q, p_2q=p_2q)
        est = _sample_pauli_expectation(exact_val, n_shots, rng)
        se = math.sqrt(max(0.0, 1.0 - est ** 2) / n_shots)
        return PECSampleResult(
            estimate=est,
            sample_std_error=se,
            total_gamma=1.0,
            variance_factor=1.0,
            n_shots=n_shots,
            unique_circuits_evaluated=1,
            theoretical_variance=max(0.0, 1.0 - exact_val ** 2) / n_shots,
        )

    # Sample all shot Pauli-index sequences vectorized.
    drawn = np.empty((n_shots, n_active), dtype=np.int16)
    for k in range(n_active):
        drawn[:, k] = rng.choice(len(probs_list[k]), size=n_shots, p=probs_list[k]).astype(np.int16)

    # Group identical circuit configurations for exact, fast evaluation.
    unique_cfgs, counts = np.unique(drawn, axis=0, return_counts=True)
    # Every shot sharing a config also shares the same sign.
    cfg_signs = np.empty(unique_cfgs.shape[0], dtype=np.int8)
    for c_i in range(unique_cfgs.shape[0]):
        s = 1
        for k in range(n_active):
            s *= int(signs_list[k][unique_cfgs[c_i, k]])
        cfg_signs[c_i] = s

    # Pre-cache Pauli tensors for insertion.
    pauli_cache: dict[str, np.ndarray] = {}
    for lbls in labels_list:
        for lbl in lbls:
            if lbl not in pauli_cache:
                pauli_cache[lbl] = _pauli_tensor_np(lbl)

    pos_to_k = {pos: k for k, pos in enumerate(active_positions)}
    sum_y = 0.0
    evaluated = 0
    for c_i in range(unique_cfgs.shape[0]):
        cfg = unique_cfgs[c_i]
        key = tuple(int(v) for v in cfg)
        if exp_cache is not None and key in exp_cache:
            cond_exp = exp_cache[key]
        else:
            dm = DensityMatrix(n_qubits)
            for idx, op in enumerate(ops_list):
                dm.apply_unitary(np_mats[idx], op.qubits)
                if not op.noisy:
                    continue
                if len(op.qubits) == 1 and p_1q > 0.0:
                    dm.apply_depolarizing(op.qubits, p_1q)
                elif len(op.qubits) == 2 and p_2q > 0.0:
                    dm.apply_depolarizing(op.qubits, p_2q)
                k = pos_to_k.get(idx)
                if k is not None:
                    lbl = labels_list[k][cfg[k]]
                    if lbl != "I" * len(op.qubits):
                        dm.apply_unitary(pauli_cache[lbl], op.qubits)
            cond_exp = float(np.einsum("ij,ji->", dm.data, obs_np).real)
            evaluated += 1
            if exp_cache is not None:
                exp_cache[key] = cond_exp
        p_plus = float(np.clip(0.5 * (1.0 + cond_exp), 0.0, 1.0))
        cnt = int(counts[c_i])
        n_plus = int(rng.binomial(cnt, p_plus))
        sum_outcomes = 2.0 * n_plus - cnt
        sum_y += total_gamma * float(cfg_signs[c_i]) * sum_outcomes

    estimate = sum_y / float(n_shots)
    # Every single weighted sample y_s equals +/- total_gamma, so y_s^2 == total_gamma^2 exactly.
    sample_var = max(0.0, (total_gamma ** 2) - (estimate ** 2))
    sample_se = math.sqrt(sample_var / n_shots)
    ref_mu = estimate if ideal_expectation is None else ideal_expectation
    theo_var = max(0.0, (total_gamma ** 2) - (ref_mu ** 2)) / n_shots

    return PECSampleResult(
        estimate=estimate,
        sample_std_error=sample_se,
        total_gamma=total_gamma,
        variance_factor=total_gamma ** 2,
        n_shots=n_shots,
        unique_circuits_evaluated=int(unique_cfgs.shape[0]),
        theoretical_variance=theo_var,
    )


# ---------------------------------------------------------------------------
# Benchmark & Report Generation
# ---------------------------------------------------------------------------

def run_benchmark() -> str:
    """Run CPU MPS scaling and QEM bias-variance benchmarks and return a Markdown report.

    Uses only `### ` headings and explicitly labels all results as single-threaded
    CPU simulation (not physical quantum hardware measurement).
    """
    configure_single_thread()
    lines: list[str] = []
    lines.append(
        "All results below come from single-threaded CPU tensor-network and density-matrix "
        "simulation (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `complex128`), "
        "not physical quantum hardware measurements."
    )
    lines.append("")

    # 1. Parity verification up to N=10
    lines.append("### MPS Dense-Statevector Parity Verification")
    lines.append("")
    lines.append("| Circuit | N | Bond dim | Fidelity | Max Amp Err | Entropy Err (bits) | <Z0Z_{N-1}> Err |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    parity_cases = [
        ("GHZ", 4, 2, lambda n: build_ghz_circuit(n)),
        ("GHZ", 8, 2, lambda n: build_ghz_circuit(n)),
        ("GHZ", 10, 2, lambda n: build_ghz_circuit(n)),
        ("Brickwork (d=4)", 6, 8, lambda n: build_brickwork_circuit(n, depth=4, seed=101)),
        ("Brickwork (d=4)", 8, 16, lambda n: build_brickwork_circuit(n, depth=4, seed=102)),
        ("Brickwork (d=4)", 10, 32, lambda n: build_brickwork_circuit(n, depth=4, seed=103)),
    ]
    for label, n, chi, builder in parity_cases:
        ops = builder(n)
        psi_dense = simulate_dense(n, ops)
        mps = MPS(n, max_bond_dim=chi)
        mps.apply_circuit(ops)
        psi_mps = mps.to_statevector()
        ov = torch.vdot(psi_dense, psi_mps)
        fid = float((abs(ov) ** 2).item())
        # Align global phase for amplitude comparison.
        phase = ov / abs(ov) if abs(ov) > 0 else 1.0
        amp_err = float(torch.max(torch.abs(psi_mps - phase * psi_dense)).item())
        mid = n // 2 - 1
        s_err = abs(mps.entanglement_entropy(mid, base=2.0) - dense_entanglement_entropy(psi_dense, n, mid, base=2.0))
        zz_err = abs(mps.expectation_zz(0, n - 1) - dense_expectation_pauli(psi_dense, n, {0: "Z", n - 1: "Z"}))
        lines.append(
            f"| {label} | {n} | {mps.max_current_bond_dim} | {fid:.12f} | "
            f"{amp_err:.2e} | {s_err:.2e} | {zz_err:.2e} |"
        )
    lines.append("")

    # 2. GHZ & Random Brickwork Scaling (N=12..24)
    lines.append("### MPS Scaling Benchmark: GHZ vs Random Brickwork (N=12..24)")
    lines.append("")
    lines.append(
        "GHZ states obey an exact area law (bond dimension `chi=2`, `S=1.0` bit across every bond). "
        "Depth-6 random SU(4)/U(4) brickwork circuits generate volume-law entanglement; bounding `chi` "
        "keeps memory and runtime tractable at the cost of measurable SVD truncation weight."
    )
    lines.append("")
    lines.append(
        "| Circuit | N | chi cap | Peak chi | MPS Params | Dense 2^N | Compression | "
        "Time (ms) | S_mid (bits) | Cum. Disc. Wt | <Z0Z_{N-1}> |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for n in (12, 16, 20, 24):
        dense_dim = 1 << n
        # GHZ
        ghz_ops = build_ghz_circuit(n)
        t0 = time.perf_counter()
        ghz_mps = MPS(n, max_bond_dim=2)
        ghz_mps.apply_circuit(ghz_ops)
        s_mid = ghz_mps.entanglement_entropy(n // 2 - 1, base=2.0)
        zz = ghz_mps.expectation_zz(0, n - 1)
        ms = (time.perf_counter() - t0) * 1000.0
        comp = dense_dim / float(ghz_mps.total_parameters)
        lines.append(
            f"| GHZ | {n} | 2 | {ghz_mps.max_current_bond_dim} | {ghz_mps.total_parameters} | "
            f"{dense_dim} | {comp:.1f}x | {ms:.1f} | {s_mid:.4f} | {ghz_mps.discarded_weight:.2e} | {zz:.4f} |"
        )
        # Random brickwork depth=6 at chi=16 and chi=32
        bw_ops = build_brickwork_circuit(n, depth=6, seed=200 + n)
        for chi in (16, 32):
            t0 = time.perf_counter()
            bw_mps = MPS(n, max_bond_dim=chi)
            bw_mps.apply_circuit(bw_ops)
            s_mid = bw_mps.entanglement_entropy(n // 2 - 1, base=2.0)
            zz = bw_mps.expectation_zz(0, n - 1)
            ms = (time.perf_counter() - t0) * 1000.0
            comp = dense_dim / float(bw_mps.total_parameters)
            lines.append(
                f"| Brickwork (d=6) | {n} | {chi} | {bw_mps.max_current_bond_dim} | {bw_mps.total_parameters} | "
                f"{dense_dim} | {comp:.1f}x | {ms:.1f} | {s_mid:.4f} | {bw_mps.discarded_weight:.2e} | {zz:.4f} |"
            )
    lines.append("")

    # 3. QEM Exact Bias vs Analytical Variance Overhead
    lines.append("### Quantum Error Mitigation: Exact Bias vs Analytical Variance Overhead")
    lines.append("")
    n_q = 2
    ops_qem = build_mitigation_test_circuit(n_qubits=n_q, n_entangling_layers=3, seed=7)
    obs_qem = build_pauli_observable(n_q, {0: "Z", 1: "Z"})
    p_1q, p_2q = 0.015, 0.045
    n_1q = sum(1 for g in ops_qem if g.noisy and len(g.qubits) == 1)
    n_2q = sum(1 for g in ops_qem if g.noisy and len(g.qubits) == 2)
    ideal = simulate_noisy_expectation(n_q, ops_qem, obs_qem, p_1q=0.0, p_2q=0.0)
    unmit = simulate_noisy_expectation(n_q, ops_qem, obs_qem, p_1q=p_1q, p_2q=p_2q)
    scales = (1.0, 3.0, 5.0)
    zne_lin_loc = run_zne(n_q, ops_qem, obs_qem, p_1q, p_2q, scales, folding="local", method="linear")
    zne_rich_loc = run_zne(n_q, ops_qem, obs_qem, p_1q, p_2q, scales, folding="local", method="richardson")
    zne_exp_loc = run_zne(n_q, ops_qem, obs_qem, p_1q, p_2q, scales, folding="local", method="exponential")
    zne_rich_glob = run_zne(n_q, ops_qem, obs_qem, p_1q, p_2q, scales, folding="global", method="richardson")
    pec_exact = exact_pec_expectation(n_q, ops_qem, obs_qem, p_1q=p_1q, p_2q=p_2q)
    ovh = pec_overhead(n_1q, n_2q, p_1q, p_2q)

    lines.append(
        f"Circuit: {n_q} qubits, {n_1q} noisy 1q gates (`p_1q={p_1q}`), {n_2q} noisy 2q gates "
        f"(`p_2q={p_2q}`), observable `<Z0 Z1>`, ZNE scales `{scales}`. "
        f"PEC overhead: `Gamma = gamma^L = {ovh['total_gamma']:.4f}`, "
        f"variance factor `Gamma^2 = {ovh['variance_factor']:.4f}`."
    )
    lines.append("")
    lines.append("| Method | Folding | Estimate | Exact Bias (est - ideal) | |Bias| | Per-Scale Var Amp | Equal-Shot Var Amp |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    m_scales = float(len(scales))
    rows = [
        ("Ideal (no noise)", "-", ideal, 0.0, 0.0, 1.0, 1.0),
        ("Unmitigated", "-", unmit, unmit - ideal, abs(unmit - ideal), 1.0, 1.0),
        ("ZNE Linear", zne_lin_loc.folding, zne_lin_loc.value, zne_lin_loc.value - ideal, abs(zne_lin_loc.value - ideal), zne_lin_loc.variance_amplification, m_scales * zne_lin_loc.variance_amplification),
        ("ZNE Richardson", zne_rich_loc.folding, zne_rich_loc.value, zne_rich_loc.value - ideal, abs(zne_rich_loc.value - ideal), zne_rich_loc.variance_amplification, m_scales * zne_rich_loc.variance_amplification),
        ("ZNE Exponential", zne_exp_loc.folding, zne_exp_loc.value, zne_exp_loc.value - ideal, abs(zne_exp_loc.value - ideal), zne_exp_loc.variance_amplification, m_scales * zne_exp_loc.variance_amplification),
        ("ZNE Richardson", zne_rich_glob.folding, zne_rich_glob.value, zne_rich_glob.value - ideal, abs(zne_rich_glob.value - ideal), zne_rich_glob.variance_amplification, m_scales * zne_rich_glob.variance_amplification),
        ("PEC (exact inverse)", "-", pec_exact, pec_exact - ideal, abs(pec_exact - ideal), ovh["variance_factor"], ovh["variance_factor"]),
    ]
    for name, fold, est, bias, abias, vamp_ps, vamp_eq in rows:
        lines.append(f"| {name} | {fold} | {est:.6f} | {bias:+.6f} | {abias:.6f} | {vamp_ps:.4f}x | {vamp_eq:.4f}x |")
    lines.append("")

    # 4. Finite-shot Monte Carlo Bias-Variance Trade-off
    lines.append("### Finite-Shot Bias-Variance Trade-off (Monte Carlo)")
    lines.append("")
    total_shots = 3000
    n_trials = 80
    shots_per_scale = total_shots // len(scales)
    rng = np.random.default_rng(2026)

    # Precompute exact folded expectations once so MC sampling is exact and fast.
    exact_folded_vals = [
        simulate_noisy_expectation(n_q, fold_circuit_local(ops_qem, lam), obs_qem, p_1q=p_1q, p_2q=p_2q)
        for lam in scales
    ]

    est_unmit: list[float] = []
    est_lin: list[float] = []
    est_rich: list[float] = []
    est_exp: list[float] = []
    est_pec: list[float] = []
    pec_cache: dict[tuple[int, ...], float] = {}
    for _ in range(n_trials):
        est_unmit.append(_sample_pauli_expectation(unmit, total_shots, rng))
        noisy_vals = [_sample_pauli_expectation(v, shots_per_scale, rng) for v in exact_folded_vals]
        est_lin.append(extrapolate_linear(scales, noisy_vals, folding="local").value)
        est_rich.append(extrapolate_richardson(scales, noisy_vals, folding="local").value)
        est_exp.append(extrapolate_exponential(scales, noisy_vals, folding="local").value)
        est_pec.append(
            sample_pec_expectation(
                n_q,
                ops_qem,
                obs_qem,
                p_1q,
                p_2q,
                total_shots,
                rng=rng,
                ideal_expectation=ideal,
                exp_cache=pec_cache,
            ).estimate
        )

    unmit_var = float(np.var(est_unmit, ddof=1))
    lines.append(
        f"Equal total shot budget `S = {total_shots}` across `{n_trials}` independent trials "
        f"(ZNE splits `S` evenly as `{shots_per_scale}` shots per scale across `{scales}`)."
    )
    lines.append("")
    lines.append("| Method | Mean Est | Emp. Bias | Emp. Std | RMSE | Emp. Var Ratio vs Unmit |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, arr in [
        ("Unmitigated", est_unmit),
        ("ZNE Linear (local)", est_lin),
        ("ZNE Richardson (local)", est_rich),
        ("ZNE Exponential (local)", est_exp),
        ("PEC (Monte Carlo)", est_pec),
    ]:
        a = np.asarray(arr, dtype=np.float64)
        mean = float(np.mean(a))
        bias = mean - ideal
        std = float(np.std(a, ddof=1))
        rmse = float(np.sqrt(np.mean((a - ideal) ** 2)))
        var_ratio = float(np.var(a, ddof=1)) / max(unmit_var, 1e-18)
        lines.append(f"| {name} | {mean:.5f} | {bias:+.5f} | {std:.5f} | {rmse:.5f} | {var_ratio:.2f}x |")
    lines.append("")

    # 5. Deep-circuit PEC overhead scaling check
    lines.append("### PEC Exponential Overhead Scaling Across Circuit Depth")
    lines.append("")
    lines.append("| Entangling Layers | 1q Gates | 2q Gates | Gamma (gamma^L) | Variance Factor (gamma^{2L}) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for layers in (1, 2, 4, 6, 8):
        c = build_mitigation_test_circuit(n_qubits=2, n_entangling_layers=layers, seed=7)
        l1 = sum(1 for g in c if g.noisy and len(g.qubits) == 1)
        l2 = sum(1 for g in c if g.noisy and len(g.qubits) == 2)
        o = pec_overhead(l1, l2, p_1q, p_2q)
        lines.append(f"| {layers} | {l1} | {l2} | {o['total_gamma']:.2f} | {o['variance_factor']:.2f} |")
    lines.append("")

    lines.append("### Key Takeaways and Limitations")
    lines.append("")
    lines.append(
        "- **Exact parity verified**: Untruncated MPS matches exact dense statevector simulation "
        "to ~1e-15 in amplitude error, entanglement entropy, and Pauli expectations through N=10."
    )
    lines.append(
        "- **Entanglement governs MPS cost**: GHZ stays exact at `chi=2` (`S=1.0` bit, zero discarded "
        "weight) through N=24, compressing 16.7M dense amplitudes into <200 parameters. Random brickwork "
        "grows entanglement across depth and incurs non-zero SVD truncation weight when `chi` is bounded."
    )
    lines.append(
        "- **No free lunch in QEM**: Both ZNE and PEC reduce bias toward the ideal expectation, "
        "but amplify estimator variance. Richardson extrapolation cancels higher-order bias terms at a "
        "larger L2 weight penalty than linear extrapolation; PEC is strictly unbiased for exact inverse "
        "depolarizing channels, yet requires shots scaling as `Gamma^2 = gamma^{2L}`, which grows "
        "exponentially with noisy gate count."
    )
    lines.append(
        "- **Simulation scope**: Noise is exact i.i.d. depolarizing noise on small density matrices "
        "(no coherent over-rotation, readout bias, crosstalk, or non-Markovian drift). Hardware QEM "
        "requires calibrated noise learning and faces additional model-mismatch bias."
    )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
