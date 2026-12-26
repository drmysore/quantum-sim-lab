"""Exact CPU statevector implementations of Grover search, QFT/IQFT, and QPE.

Conventions:
- Single-threaded CPU execution (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).
- Double precision (`torch.complex128` amplitudes/unitaries, `torch.float64` real values).
- Big-endian qubit ordering: qubit 0 is the most significant bit in basis state
  `|q_0 q_1 ... q_{n-1}>`, matching `O_0 (x) O_1 (x) ... (x) O_{n-1}`.
- Forward QFT uses the standard positive phase convention:
  `QFT |x> = (1 / sqrt(N)) sum_{k=0}^{N-1} exp(+2*pi*i * x * k / N) |k>`.
- All results are exact CPU statevector simulations, not physical quantum hardware
  measurements or finite-shot sampling estimates.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch


DTYPE_REAL = torch.float64
DTYPE_COMPLEX = torch.complex128
DEVICE_CPU = torch.device("cpu")

QPE_PEAK_LOWER_BOUND: float = 4.0 / (math.pi**2)


def configure_single_thread() -> None:
    """Force single-threaded CPU execution for reproducible benchmarks."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)


configure_single_thread()


# ---------------------------------------------------------------------------
# Validation & Gate Primitives
# ---------------------------------------------------------------------------


def _check_n_qubits(n_qubits: int, min_n: int = 1) -> int:
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < min_n:
        raise ValueError(f"n_qubits must be an int >= {min_n}, got {n_qubits!r}")
    return n_qubits


def _check_qubit(qubit: int, n_qubits: int) -> None:
    if not (0 <= qubit < n_qubits):
        raise ValueError(f"qubit index {qubit} out of range for {n_qubits} qubits")


def _check_distinct_qubits(qubits: Sequence[int], n_qubits: int, label: str = "qubits") -> tuple[int, ...]:
    qs = tuple(int(q) for q in qubits)
    if len(set(qs)) != len(qs):
        raise ValueError(f"{label} must be distinct, got {qs}")
    for q in qs:
        _check_qubit(q, n_qubits)
    return qs


def _check_state(state: torch.Tensor, n_qubits: int) -> torch.Tensor:
    _check_n_qubits(n_qubits)
    vec = state.to(device=DEVICE_CPU, dtype=DTYPE_COMPLEX).reshape(-1)
    expected = 1 << n_qubits
    if vec.numel() != expected:
        raise ValueError(f"expected state length {expected} for {n_qubits} qubits, got {vec.numel()}")
    return vec


def is_unitary(matrix: torch.Tensor, atol: float = 1e-12) -> tuple[bool, float]:
    """Check whether a square matrix satisfies `U^dag U = I` within `atol`."""
    mat = matrix.to(device=DEVICE_CPU, dtype=DTYPE_COMPLEX)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"expected square 2D matrix, got shape {tuple(mat.shape)}")
    eye = torch.eye(mat.shape[0], dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    err = float(torch.linalg.matrix_norm(mat.conj().T @ mat - eye, ord="fro").item())
    return err <= atol, err


def gate_h() -> torch.Tensor:
    s = 1.0 / math.sqrt(2.0)
    return torch.tensor([[s, s], [s, -s]], dtype=DTYPE_COMPLEX, device=DEVICE_CPU)


def gate_phase(theta: float) -> torch.Tensor:
    phase = complex(math.cos(theta), math.sin(theta))
    return torch.tensor([[1.0 + 0.0j, 0.0j], [0.0j, phase]], dtype=DTYPE_COMPLEX, device=DEVICE_CPU)


def gate_controlled_phase(theta: float) -> torch.Tensor:
    phase = complex(math.cos(theta), math.sin(theta))
    return torch.diag(torch.tensor([1.0, 1.0, 1.0, phase], dtype=DTYPE_COMPLEX, device=DEVICE_CPU))


def gate_swap() -> torch.Tensor:
    return torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=DTYPE_COMPLEX,
        device=DEVICE_CPU,
    )


def zero_state(n_qubits: int) -> torch.Tensor:
    """Return `|0...0>` of dimension `2^n_qubits`."""
    _check_n_qubits(n_qubits)
    psi = torch.zeros(1 << n_qubits, dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    psi[0] = 1.0 + 0.0j
    return psi


def uniform_superposition(n_qubits: int) -> torch.Tensor:
    """Return `|+>^n = H^n |0...0>`."""
    _check_n_qubits(n_qubits)
    return hadamard_layer(zero_state(n_qubits), range(n_qubits), n_qubits)


def apply_single_qubit_gate(
    state: torch.Tensor,
    gate: torch.Tensor,
    qubit: int,
    n_qubits: int,
) -> torch.Tensor:
    """Apply a 2x2 gate to `qubit` of an N-qubit statevector (out-of-place)."""
    _check_qubit(qubit, n_qubits)
    psi = state.reshape([2] * n_qubits)
    psi_q = torch.movedim(psi, qubit, 0).reshape(2, -1)
    out = (gate @ psi_q).reshape([2] * n_qubits)
    return torch.movedim(out, 0, qubit).reshape(-1)


def apply_two_qubit_gate(
    state: torch.Tensor,
    gate: torch.Tensor,
    q0: int,
    q1: int,
    n_qubits: int,
) -> torch.Tensor:
    """Apply a 4x4 gate to `(q0, q1)` of an N-qubit statevector (out-of-place)."""
    _check_distinct_qubits((q0, q1), n_qubits, label="(q0, q1)")
    psi = state.reshape([2] * n_qubits)
    psi_pair = torch.movedim(psi, (q0, q1), (0, 1)).reshape(4, -1)
    out = (gate @ psi_pair).reshape([2] * n_qubits)
    return torch.movedim(out, (0, 1), (q0, q1)).reshape(-1)


def apply_controlled_phase(
    state: torch.Tensor,
    theta: float,
    control: int,
    target: int,
    n_qubits: int,
) -> torch.Tensor:
    """Apply `CP(theta)` between `control` and `target` without forming dense 4x4 matmul."""
    _check_distinct_qubits((control, target), n_qubits, label="(control, target)")
    phase = complex(math.cos(theta), math.sin(theta))
    psi = state.reshape([2] * n_qubits).clone()
    idx = [slice(None)] * n_qubits
    idx[control] = 1
    idx[target] = 1
    psi[tuple(idx)] = psi[tuple(idx)] * phase
    return psi.reshape(-1)


def apply_swap(state: torch.Tensor, q0: int, q1: int, n_qubits: int) -> torch.Tensor:
    """Swap qubits `q0` and `q1` in an N-qubit statevector."""
    _check_distinct_qubits((q0, q1), n_qubits, label="(q0, q1)")
    if q0 == q1:
        return state.clone()
    return torch.swapaxes(state.reshape([2] * n_qubits), q0, q1).reshape(-1)


def apply_controlled_unitary(
    state: torch.Tensor,
    unitary: torch.Tensor,
    control: int,
    targets: Sequence[int],
    n_qubits: int,
) -> torch.Tensor:
    """Apply an `m`-qubit unitary to `targets` conditioned on `control == |1>`."""
    t_qs = _check_distinct_qubits(targets, n_qubits, label="targets")
    _check_qubit(control, n_qubits)
    if control in t_qs:
        raise ValueError(f"control qubit {control} cannot also be a target in {t_qs}")
    m = len(t_qs)
    dim_u = 1 << m
    u = unitary.to(device=DEVICE_CPU, dtype=DTYPE_COMPLEX)
    if u.shape != (dim_u, dim_u):
        raise ValueError(f"expected unitary shape {(dim_u, dim_u)} for {m} targets, got {tuple(u.shape)}")

    # Move control to axis 0 and targets to axes 1..m; transform only the control=1 branch.
    perm_src = (control, *t_qs)
    perm_dst = tuple(range(1 + m))
    psi = torch.movedim(state.reshape([2] * n_qubits), perm_src, perm_dst).clone()
    branch = psi[1].reshape(dim_u, -1)
    psi[1] = (u @ branch).reshape([2] * m + list(psi.shape[1 + m :]))
    return torch.movedim(psi, perm_dst, perm_src).reshape(-1)


def hadamard_layer(state: torch.Tensor, qubits: Sequence[int], n_qubits: int) -> torch.Tensor:
    """Apply Hadamard gates to each qubit in `qubits`."""
    h = gate_h()
    work = state
    for q in qubits:
        work = apply_single_qubit_gate(work, h, int(q), n_qubits)
    return work


# ---------------------------------------------------------------------------
# Grover Amplitude Amplification
# ---------------------------------------------------------------------------


def _validate_marked_indices(marked_indices: Sequence[int], n_qubits: int) -> tuple[int, ...]:
    _check_n_qubits(n_qubits)
    dim = 1 << n_qubits
    marked = tuple(int(idx) for idx in marked_indices)
    if not marked:
        raise ValueError("marked_indices must be non-empty")
    if len(set(marked)) != len(marked):
        raise ValueError(f"marked_indices must not contain duplicates, got {marked}")
    for idx in marked:
        if not (0 <= idx < dim):
            raise ValueError(f"marked index {idx} out of range [0, {dim - 1}]")
    return tuple(sorted(marked))


def grover_theta(n_qubits: int, n_marked: int) -> float:
    """Return the Grover rotation half-angle `theta = arcsin(sqrt(M / N))`."""
    _check_n_qubits(n_qubits)
    dim = 1 << n_qubits
    if not (1 <= n_marked <= dim):
        raise ValueError(f"n_marked must lie in [1, {dim}], got {n_marked}")
    return math.asin(math.sqrt(n_marked / dim))


def grover_optimal_iterations(n_qubits: int, n_marked: int) -> int:
    """Return optimal Grover iteration count `floor(pi / 4 * sqrt(N / M))`."""
    _check_n_qubits(n_qubits)
    dim = 1 << n_qubits
    if not (1 <= n_marked <= dim):
        raise ValueError(f"n_marked must lie in [1, {dim}], got {n_marked}")
    return int(math.floor((math.pi / 4.0) * math.sqrt(dim / n_marked)))


def grover_theoretical_success_prob(n_qubits: int, n_marked: int, iterations: int) -> float:
    """Return exact Grover success probability `sin^2((2k + 1) * arcsin(sqrt(M / N)))`."""
    if iterations < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations}")
    theta = grover_theta(n_qubits, n_marked)
    val = math.sin((2 * iterations + 1) * theta)
    return val * val


def grover_oracle(
    state: torch.Tensor,
    marked_indices: Sequence[int],
    n_qubits: int,
) -> torch.Tensor:
    """Apply the phase-flip oracle `O |x> = -|x>` for `x in marked_indices`."""
    vec = _check_state(state, n_qubits).clone()
    marked = _validate_marked_indices(marked_indices, n_qubits)
    idx_tensor = torch.tensor(marked, dtype=torch.long, device=DEVICE_CPU)
    vec[idx_tensor] = -vec[idx_tensor]
    return vec


def grover_diffusion(state: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Apply Grover's diffusion operator `D = H^n (2|0><0| - I) H^n = 2|s><s| - I`."""
    vec = _check_state(state, n_qubits)
    qubits = range(n_qubits)
    work = hadamard_layer(vec, qubits, n_qubits)
    out = -work
    out[0] = work[0]
    return hadamard_layer(out, qubits, n_qubits)


def grover_step(
    state: torch.Tensor,
    marked_indices: Sequence[int],
    n_qubits: int,
) -> torch.Tensor:
    """Apply one Grover iterate `G = D O`."""
    return grover_diffusion(grover_oracle(state, marked_indices, n_qubits), n_qubits)


def grover_success_probability(
    state: torch.Tensor,
    marked_indices: Sequence[int],
    n_qubits: int,
) -> float:
    """Return total probability mass on the marked subspace."""
    vec = _check_state(state, n_qubits)
    marked = _validate_marked_indices(marked_indices, n_qubits)
    idx_tensor = torch.tensor(marked, dtype=torch.long, device=DEVICE_CPU)
    return float(torch.sum(vec[idx_tensor].abs() ** 2).item())


@dataclass(frozen=True)
class GroverResult:
    """Trajectory and verification metrics for a Grover search simulation."""

    n_qubits: int
    n_items: int
    n_marked: int
    marked_indices: tuple[int, ...]
    optimal_k: int
    theta: float
    iterations: tuple[int, ...]
    simulated_probs: tuple[float, ...]
    theoretical_probs: tuple[float, ...]
    max_prob_error: float
    optimal_sim_prob: float
    optimal_theory_prob: float
    min_after_peak_prob: float
    state_norm_error: float
    wall_time_s: float


def run_grover(
    n_qubits: int,
    marked_indices: Sequence[int],
    max_iterations: int | None = None,
) -> GroverResult:
    """Run Grover amplitude amplification from `k = 0` to `max_iterations`."""
    marked = _validate_marked_indices(marked_indices, n_qubits)
    n_items = 1 << n_qubits
    n_marked = len(marked)
    opt_k = grover_optimal_iterations(n_qubits, n_marked)
    theta = grover_theta(n_qubits, n_marked)

    if max_iterations is None:
        # Cover roughly one full oscillation past the optimal peak to expose over-rotation.
        if n_marked == n_items:
            max_k = 2
        else:
            max_k = max(2 * opt_k + 2, 4)
    else:
        if max_iterations < 0:
            raise ValueError(f"max_iterations must be >= 0, got {max_iterations}")
        max_k = int(max_iterations)

    t0 = time.perf_counter()
    state = uniform_superposition(n_qubits)
    iters: list[int] = []
    sim_probs: list[float] = []
    th_probs: list[float] = []
    max_norm_err = 0.0

    for k in range(max_k + 1):
        p_sim = grover_success_probability(state, marked, n_qubits)
        p_th = grover_theoretical_success_prob(n_qubits, n_marked, k)
        norm_err = abs(float(torch.linalg.vector_norm(state).item()) - 1.0)
        iters.append(k)
        sim_probs.append(p_sim)
        th_probs.append(p_th)
        if norm_err > max_norm_err:
            max_norm_err = norm_err
        if k < max_k:
            state = grover_step(state, marked, n_qubits)

    wall_time = time.perf_counter() - t0
    max_prob_err = max(abs(a - b) for a, b in zip(sim_probs, th_probs))

    if opt_k <= max_k:
        opt_sim = sim_probs[opt_k]
        opt_th = th_probs[opt_k]
    else:
        opt_sim = float("nan")
        opt_th = grover_theoretical_success_prob(n_qubits, n_marked, opt_k)

    after_peak = sim_probs[min(opt_k + 1, max_k) :]
    min_after_peak = min(after_peak) if after_peak else sim_probs[-1]

    return GroverResult(
        n_qubits=n_qubits,
        n_items=n_items,
        n_marked=n_marked,
        marked_indices=marked,
        optimal_k=opt_k,
        theta=theta,
        iterations=tuple(iters),
        simulated_probs=tuple(sim_probs),
        theoretical_probs=tuple(th_probs),
        max_prob_error=max_prob_err,
        optimal_sim_prob=opt_sim,
        optimal_theory_prob=opt_th,
        min_after_peak_prob=min_after_peak,
        state_norm_error=max_norm_err,
        wall_time_s=wall_time,
    )


# ---------------------------------------------------------------------------
# Exact Quantum Fourier Transform (QFT) and Inverse QFT
# ---------------------------------------------------------------------------


def qft_gate_count(n_qubits: int, *, do_swaps: bool = True) -> dict[str, int]:
    """Return exact gate counts for the `O(n^2)` QFT/IQFT decomposition."""
    _check_n_qubits(n_qubits)
    n_h = n_qubits
    n_cp = n_qubits * (n_qubits - 1) // 2
    n_swap = (n_qubits // 2) if do_swaps else 0
    return {
        "h": n_h,
        "cp": n_cp,
        "swap": n_swap,
        "total": n_h + n_cp + n_swap,
    }


def apply_qft(
    state: torch.Tensor,
    n_qubits: int,
    *,
    qubits: Sequence[int] | None = None,
    inverse: bool = False,
    do_swaps: bool = True,
) -> torch.Tensor:
    """Apply the exact `O(m^2)` QFT (or inverse QFT) circuit on `qubits`.

    Uses big-endian ordering:
    - Forward (`inverse=False`): `|x> -> (1/sqrt(2^m)) sum_k exp(+2*pi*i * x * k / 2^m) |k>`
    - Inverse (`inverse=True`):  `|k> -> (1/sqrt(2^m)) sum_x exp(-2*pi*i * x * k / 2^m) |x>`
    """
    work = _check_state(state, n_qubits)
    if qubits is None:
        reg = tuple(range(n_qubits))
    else:
        reg = _check_distinct_qubits(qubits, n_qubits, label="qubits")
        if not reg:
            raise ValueError("qubits must be non-empty")

    m = len(reg)
    h = gate_h()

    if not inverse:
        for j in range(m):
            work = apply_single_qubit_gate(work, h, reg[j], n_qubits)
            for k in range(j + 1, m):
                order = k - j + 1
                angle = 2.0 * math.pi / (1 << order)
                work = apply_controlled_phase(work, angle, reg[k], reg[j], n_qubits)
        if do_swaps:
            for j in range(m // 2):
                work = apply_swap(work, reg[j], reg[m - 1 - j], n_qubits)
    else:
        if do_swaps:
            for j in range(m // 2):
                work = apply_swap(work, reg[j], reg[m - 1 - j], n_qubits)
        for j in range(m - 1, -1, -1):
            for k in range(m - 1, j, -1):
                order = k - j + 1
                angle = -2.0 * math.pi / (1 << order)
                work = apply_controlled_phase(work, angle, reg[k], reg[j], n_qubits)
            work = apply_single_qubit_gate(work, h, reg[j], n_qubits)

    return work


def apply_iqft(
    state: torch.Tensor,
    n_qubits: int,
    *,
    qubits: Sequence[int] | None = None,
    do_swaps: bool = True,
) -> torch.Tensor:
    """Apply the exact `O(m^2)` inverse QFT circuit on `qubits`."""
    return apply_qft(state, n_qubits, qubits=qubits, inverse=True, do_swaps=do_swaps)


def qft_matrix_explicit(n_qubits: int, *, inverse: bool = False) -> torch.Tensor:
    """Construct the explicit `2^n x 2^n` DFT (or IDFT) matrix."""
    _check_n_qubits(n_qubits)
    dim = 1 << n_qubits
    idx = torch.arange(dim, dtype=DTYPE_REAL, device=DEVICE_CPU)
    sign = -1.0 if inverse else 1.0
    phases = sign * (2.0 * math.pi / dim) * torch.outer(idx, idx)
    return torch.exp(1.0j * phases) / math.sqrt(dim)


def qft_matrix_from_circuit(n_qubits: int, *, inverse: bool = False) -> torch.Tensor:
    """Materialize the exact unitary implemented by `apply_qft` on all basis states."""
    _check_n_qubits(n_qubits)
    dim = 1 << n_qubits
    cols = []
    for x in range(dim):
        basis = torch.zeros(dim, dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
        basis[x] = 1.0 + 0.0j
        cols.append(apply_qft(basis, n_qubits, inverse=inverse))
    return torch.stack(cols, dim=1)


# ---------------------------------------------------------------------------
# Quantum Phase Estimation (QPE)
# ---------------------------------------------------------------------------


def qpe_circular_error(estimated_phi: float, true_phi: float) -> float:
    """Shortest distance between two phases on the unit circle `[0, 1)`."""
    diff = (float(estimated_phi) - float(true_phi) + 0.5) % 1.0 - 0.5
    return abs(diff)


def qpe_theoretical_probs(t_qubits: int, phi: float) -> np.ndarray:
    """Exact theoretical QPE measurement distribution `P(k)` for `k = 0..2^t-1`."""
    _check_n_qubits(t_qubits)
    dim = 1 << t_qubits
    k = np.arange(dim, dtype=np.float64)
    delta = (float(phi) % 1.0) - k / dim
    # Use the exact Dirichlet kernel with removable singularity handling at delta in Z.
    sin_pi_delta = np.sin(np.pi * delta)
    probs = np.empty(dim, dtype=np.float64)
    close = np.abs(sin_pi_delta) < 1e-14
    probs[close] = 1.0
    far = ~close
    probs[far] = (np.sin(np.pi * dim * delta[far]) / (dim * sin_pi_delta[far])) ** 2
    return probs


def phase_rotation_unitary(phi: float) -> torch.Tensor:
    """1-qubit diagonal phase gate `diag(1, exp(2*pi*i*phi))`."""
    lam = complex(math.cos(2.0 * math.pi * phi), math.sin(2.0 * math.pi * phi))
    return torch.tensor([[1.0 + 0.0j, 0.0j], [0.0j, lam]], dtype=DTYPE_COMPLEX, device=DEVICE_CPU)


def diagonal_unitary(phases: Sequence[float]) -> torch.Tensor:
    """Construct diagonal unitary `diag(exp(2*pi*i*phases))`."""
    vals = [complex(math.cos(2.0 * math.pi * p), math.sin(2.0 * math.pi * p)) for p in phases]
    dim = len(vals)
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"number of phases must be a power of 2 >= 2, got {dim}")
    return torch.diag(torch.tensor(vals, dtype=DTYPE_COMPLEX, device=DEVICE_CPU))


def _random_haar_like_unitary(dim: int, seed: int) -> torch.Tensor:
    """Deterministic unitary via QR factorization with positive diagonal R (Mezzadri)."""
    gen = torch.Generator(device=DEVICE_CPU).manual_seed(seed)
    real = torch.randn((dim, dim), generator=gen, dtype=DTYPE_REAL)
    imag = torch.randn((dim, dim), generator=gen, dtype=DTYPE_REAL)
    z = torch.complex(real, imag) / math.sqrt(2.0)
    q, r = torch.linalg.qr(z)
    diag = torch.diagonal(r)
    ph = diag / torch.abs(diag)
    return q * ph.unsqueeze(0)


def general_unitary_with_phases(
    phases: Sequence[float],
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, tuple[float, ...]]:
    """Build a dense unitary `U = V diag(exp(2*pi*i*phases)) V^dag` with known eigenpairs.

    Returns `(U, eigenvectors, canonical_phases)` where `eigenvectors[:, j]` is the
    normalized eigenstate for `canonical_phases[j] = phases[j] mod 1.0`.
    """
    d_mat = diagonal_unitary(phases)
    dim = d_mat.shape[0]
    v = _random_haar_like_unitary(dim, seed=seed)
    u = v @ d_mat @ v.conj().T
    canon = tuple(float(p) % 1.0 for p in phases)
    return u, v, canon


@dataclass(frozen=True)
class QPEResult:
    """Result and exact-theory comparison for a QPE simulation."""

    t_qubits: int
    m_target_qubits: int
    true_phi: float | None
    estimated_k: int
    estimated_phi: float
    peak_prob: float
    circular_error: float | None
    two_bin_prob: float
    probs: np.ndarray
    max_dist_error: float | None
    eigen_residual: float | None
    passes_peak_bound: bool
    state_norm_error: float
    wall_time_s: float


def run_qpe(
    unitary: torch.Tensor,
    eigenstate: torch.Tensor,
    t_qubits: int,
    true_phi: float | None = None,
    *,
    check_unitary: bool = True,
) -> QPEResult:
    """Run exact QPE circuit simulation on `t_qubits` phase + `m` target qubits.

    Circuit steps:
    1. Initialize `|0>^t (x) |eigenstate>`.
    2. Apply `H` to all phase qubits `0..t-1`.
    3. Apply controlled-`U^{2^{t-1-j}}` from phase qubit `j` onto targets `t..t+m-1`
       using repeated squaring of `U`.
    4. Apply the exact `O(t^2)` inverse QFT circuit to phase qubits `0..t-1`.
    5. Compute exact marginal probabilities over the phase register.
    """
    _check_n_qubits(t_qubits)
    u = unitary.to(device=DEVICE_CPU, dtype=DTYPE_COMPLEX)
    if u.ndim != 2 or u.shape[0] != u.shape[1]:
        raise ValueError(f"unitary must be square 2D tensor, got shape {tuple(u.shape)}")
    dim_u = u.shape[0]
    if dim_u < 2 or (dim_u & (dim_u - 1)) != 0:
        raise ValueError(f"unitary dimension must be a power of 2 >= 2, got {dim_u}")
    m_qubits = dim_u.bit_length() - 1

    if check_unitary:
        ok, u_err = is_unitary(u, atol=1e-10)
        if not ok:
            raise ValueError(f"matrix is not unitary (||U^dag U - I||_F = {u_err:.3e})")

    psi_u = eigenstate.to(device=DEVICE_CPU, dtype=DTYPE_COMPLEX).reshape(-1)
    if psi_u.numel() != dim_u:
        raise ValueError(f"expected eigenstate length {dim_u}, got {psi_u.numel()}")
    u_norm = float(torch.linalg.vector_norm(psi_u).item())
    if abs(u_norm - 1.0) > 1e-10:
        raise ValueError(f"eigenstate must be normalized (||psi|| = {u_norm})")

    canon_phi: float | None = None
    eigen_residual: float | None = None
    if true_phi is not None:
        canon_phi = float(true_phi) % 1.0
        target_vec = complex(math.cos(2.0 * math.pi * canon_phi), math.sin(2.0 * math.pi * canon_phi)) * psi_u
        eigen_residual = float(torch.linalg.vector_norm(u @ psi_u - target_vec).item())

    n_total = t_qubits + m_qubits
    phase_qs = tuple(range(t_qubits))
    target_qs = tuple(range(t_qubits, n_total))

    t0 = time.perf_counter()
    reg0 = zero_state(t_qubits)
    state = torch.kron(reg0, psi_u)
    state = hadamard_layer(state, phase_qs, n_total)

    # Big-endian bit weight of phase qubit j is 2^(t - 1 - j).
    u_pow = u
    for j in range(t_qubits - 1, -1, -1):
        state = apply_controlled_unitary(state, u_pow, j, target_qs, n_total)
        if j > 0:
            u_pow = u_pow @ u_pow

    state = apply_iqft(state, t_qubits + m_qubits, qubits=phase_qs)
    norm_err = abs(float(torch.linalg.vector_norm(state).item()) - 1.0)

    # Marginalize over the m target qubits.
    probs_t = torch.sum(state.reshape(1 << t_qubits, dim_u).abs() ** 2, dim=1)
    probs = probs_t.to(dtype=DTYPE_REAL).numpy()
    wall_time = time.perf_counter() - t0

    dim_t = 1 << t_qubits
    est_k = int(np.argmax(probs))
    est_phi = est_k / dim_t
    peak_prob = float(probs[est_k])

    two_bin_prob = float(
        probs[est_k] + max(probs[(est_k - 1) % dim_t], probs[(est_k + 1) % dim_t])
    )

    circ_err: float | None = None
    max_dist_err: float | None = None
    if canon_phi is not None:
        circ_err = qpe_circular_error(est_phi, canon_phi)
        th_probs = qpe_theoretical_probs(t_qubits, canon_phi)
        max_dist_err = float(np.max(np.abs(probs - th_probs)))

    return QPEResult(
        t_qubits=t_qubits,
        m_target_qubits=m_qubits,
        true_phi=canon_phi,
        estimated_k=est_k,
        estimated_phi=est_phi,
        peak_prob=peak_prob,
        circular_error=circ_err,
        two_bin_prob=two_bin_prob,
        probs=probs,
        max_dist_error=max_dist_err,
        eigen_residual=eigen_residual,
        passes_peak_bound=(peak_prob >= QPE_PEAK_LOWER_BOUND - 1e-12),
        state_norm_error=norm_err,
        wall_time_s=wall_time,
    )


# ---------------------------------------------------------------------------
# Reproducible CPU Benchmark
# ---------------------------------------------------------------------------


def run_benchmark() -> str:
    """Run reproducible CPU statevector benchmarks for Grover, QFT/IQFT, and QPE."""
    configure_single_thread()

    # 1. Grover amplitude amplification (single- and multi-target up to n=10)
    grover_configs: tuple[tuple[int, tuple[int, ...]], ...] = (
        (4, (5,)),
        (6, (19,)),
        (8, (137,)),
        (10, (701,)),
        (6, (3, 17, 29, 51)),
        (6, tuple(range(0, 64, 4))),  # M=16 = N/4 -> exact P=1.0 at k=1
        (8, (11, 42, 99, 150, 223)),
        (10, tuple(range(7, 1007, 100))),  # M=10
    )
    grover_results = [run_grover(n, marks) for n, marks in grover_configs]
    grover_rows = [
        f"| {r.n_qubits} | {r.n_items} | {r.n_marked} | {r.optimal_k} "
        f"| {r.optimal_sim_prob:.12f} | {r.optimal_theory_prob:.12f} "
        f"| {r.max_prob_error:.2e} | {r.min_after_peak_prob:.6f} "
        f"| {r.wall_time_s * 1e3:.2f} |"
        for r in grover_results
    ]
    grover_max_err = max(r.max_prob_error for r in grover_results)

    # 2. Exact QFT / IQFT vs explicit DFT matrix
    qft_rows: list[str] = []
    qft_max_err = 0.0
    for n in (2, 4, 6, 8):
        t0 = time.perf_counter()
        counts = qft_gate_count(n)
        u_qft = qft_matrix_from_circuit(n, inverse=False)
        f_qft = qft_matrix_explicit(n, inverse=False)
        u_iqft = qft_matrix_from_circuit(n, inverse=True)
        f_iqft = qft_matrix_explicit(n, inverse=True)
        err_fwd = float(torch.linalg.matrix_norm(u_qft - f_qft, ord="fro").item())
        err_inv = float(torch.linalg.matrix_norm(u_iqft - f_iqft, ord="fro").item())

        gen = torch.Generator(device=DEVICE_CPU).manual_seed(100 + n)
        psi = torch.complex(
            torch.randn(1 << n, generator=gen, dtype=DTYPE_REAL),
            torch.randn(1 << n, generator=gen, dtype=DTYPE_REAL),
        )
        psi = psi / torch.linalg.vector_norm(psi)
        rt = apply_iqft(apply_qft(psi, n), n)
        err_rt = float(torch.linalg.vector_norm(rt - psi).item())
        dt_ms = (time.perf_counter() - t0) * 1e3
        qft_max_err = max(qft_max_err, err_fwd, err_inv, err_rt)
        qft_rows.append(
            f"| {n} | {1 << n} | {counts['h']} | {counts['cp']} | {counts['swap']} "
            f"| {counts['total']} | {err_fwd:.2e} | {err_inv:.2e} | {err_rt:.2e} | {dt_ms:.2f} |"
        )

    # n=10 random-state parity check against explicit DFT matrix-vector multiply
    n10 = 10
    t0 = time.perf_counter()
    c10 = qft_gate_count(n10)
    gen10 = torch.Generator(device=DEVICE_CPU).manual_seed(110)
    psi10 = torch.complex(
        torch.randn(1 << n10, generator=gen10, dtype=DTYPE_REAL),
        torch.randn(1 << n10, generator=gen10, dtype=DTYPE_REAL),
    )
    psi10 = psi10 / torch.linalg.vector_norm(psi10)
    qft10 = apply_qft(psi10, n10)
    f10 = qft_matrix_explicit(n10, inverse=False)
    err_fwd10 = float(torch.linalg.vector_norm(qft10 - f10 @ psi10).item())
    iqft10 = apply_iqft(psi10, n10)
    fi10 = qft_matrix_explicit(n10, inverse=True)
    err_inv10 = float(torch.linalg.vector_norm(iqft10 - fi10 @ psi10).item())
    err_rt10 = float(torch.linalg.vector_norm(apply_iqft(qft10, n10) - psi10).item())
    dt10_ms = (time.perf_counter() - t0) * 1e3
    qft_max_err = max(qft_max_err, err_fwd10, err_inv10, err_rt10)
    qft_rows.append(
        f"| {n10} (vec) | {1 << n10} | {c10['h']} | {c10['cp']} | {c10['swap']} "
        f"| {c10['total']} | {err_fwd10:.2e} | {err_inv10:.2e} | {err_rt10:.2e} | {dt10_ms:.2f} |"
    )

    # 3. Quantum Phase Estimation (exact dyadic & irrational, 1q and 2q, diag and general)
    qpe_cases: list[tuple[str, torch.Tensor, torch.Tensor, int, float]] = []

    ket1 = torch.tensor([0.0, 1.0], dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    qpe_cases.append(("1q diag dyadic (3/8)", phase_rotation_unitary(3.0 / 8.0), ket1, 3, 3.0 / 8.0))
    qpe_cases.append(("1q diag dyadic (13/64)", phase_rotation_unitary(13.0 / 64.0), ket1, 6, 13.0 / 64.0))

    u1_dy, v1_dy, p1_dy = general_unitary_with_phases((0.0, 5.0 / 16.0), seed=11)
    qpe_cases.append(("1q general dyadic (5/16)", u1_dy, v1_dy[:, 1], 4, p1_dy[1]))

    u2_dy, v2_dy, p2_dy = general_unitary_with_phases((0.125, 11.0 / 32.0, 0.75, 0.5), seed=17)
    qpe_cases.append(("2q general dyadic (11/32)", u2_dy, v2_dy[:, 1], 5, p2_dy[1]))

    qpe_cases.append(("1q diag irrational (1/3)", phase_rotation_unitary(1.0 / 3.0), ket1, 8, 1.0 / 3.0))
    phi_gold = (math.sqrt(5.0) - 1.0) / 2.0
    u1_ir, v1_ir, p1_ir = general_unitary_with_phases((0.0, phi_gold), seed=23)
    qpe_cases.append(("1q general golden ratio", u1_ir, v1_ir[:, 1], 8, p1_ir[1]))

    phi_inv2pi = 1.0 / (2.0 * math.pi)
    qpe_cases.append(("1q diag irrational (1/2pi)", phase_rotation_unitary(phi_inv2pi), ket1, 8, phi_inv2pi))

    phi_invsqrt2 = 1.0 / math.sqrt(2.0)
    u2_ir, v2_ir, p2_ir = general_unitary_with_phases((0.2, phi_invsqrt2, 0.1, math.e / 4.0), seed=29)
    qpe_cases.append(("2q general irrational (1/sqrt2)", u2_ir, v2_ir[:, 1], 8, p2_ir[1]))
    qpe_cases.append(("2q general irrational (e/4)", u2_ir, v2_ir[:, 3], 8, p2_ir[3]))

    qpe_rows: list[str] = []
    qpe_max_dist_err = 0.0
    qpe_min_irr_peak = 1.0
    for label, u, vec, t_q, phi in qpe_cases:
        res = run_qpe(u, vec, t_qubits=t_q, true_phi=phi)
        assert res.circular_error is not None and res.max_dist_error is not None
        qpe_max_dist_err = max(qpe_max_dist_err, res.max_dist_error)
        if "irrational" in label or "golden" in label:
            qpe_min_irr_peak = min(qpe_min_irr_peak, res.peak_prob)
        bound_status = "pass" if res.passes_peak_bound else "fail"
        qpe_rows.append(
            f"| {label} | {t_q} | {res.m_target_qubits} | {res.true_phi:.8f} "
            f"| {res.estimated_phi:.8f} | {res.circular_error:.2e} "
            f"| {res.peak_prob:.6f} | {bound_status} | {res.max_dist_error:.2e} "
            f"| {res.wall_time_s * 1e3:.2f} |"
        )

    lines = [
        "### Simulation Setup",
        "",
        "All numbers below are exact **CPU statevector simulations** "
        "(PyTorch `complex128`/`float64`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`), "
        "**not** quantum hardware measurements or finite-shot sampling.",
        "",
        "- Qubit ordering: big-endian (`q_0` is MSB).",
        f"- Grover max trajectory error vs `sin^2((2k+1) arcsin(sqrt(M/N)))`: `{grover_max_err:.2e}`.",
        f"- QFT/IQFT max error vs explicit DFT matrix (`n=2..8` full Frobenius norm, `n=10` random vector): `{qft_max_err:.2e}`.",
        f"- QPE max distribution error vs exact Dirichlet kernel: `{qpe_max_dist_err:.2e}`; "
        f"minimum irrational peak probability `{qpe_min_irr_peak:.6f}` vs theoretical bound `4/pi^2 = {QPE_PEAK_LOWER_BOUND:.6f}`.",
        "",
        "### Grover Amplitude Amplification (CPU Statevector)",
        "",
        "| `n` | `N=2^n` | `M` | `k_opt` | Sim `P(k_opt)` | Exact `P(k_opt)` | Max `|dP|` | Min `P` (over-rot) | Time (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *grover_rows,
        "",
        "### Exact QFT & Inverse QFT Parity (`O(n^2)` Circuit vs Explicit DFT)",
        "",
        "| `n` | `N` | `H` | `CP` | `SWAP` | Total Gates | `QFT` err | `IQFT` err | Round-trip err | Time (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *qft_rows,
        "",
        "### Quantum Phase Estimation (CPU Statevector, Exact Dyadic & Irrational)",
        "",
        "| Case | `t` | `m` | True `phi` | Est `phi` | Circ err | Peak `P` | `>= 4/pi^2` | Max `|dP|` | Time (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        *qpe_rows,
        "",
        "### Key Observations",
        "",
        f"- Across single- and multi-target Grover searches up to `n=10` (`N=1024`), simulated success "
        f"probabilities match `sin^2((2k+1) arcsin(sqrt(M/N)))` to `{grover_max_err:.2e}`. "
        f"When `M = N/4` (`n=6, M=16`), `k_opt = 1` hits `P = 1.000000000000` exactly; "
        f"iterating past `k_opt` causes sharp over-rotation oscillation (dropping toward `0`).",
        f"- The `O(n^2)` gate-decomposed QFT and inverse QFT match the explicit DFT matrix "
        f"to `{qft_max_err:.2e}` (including full unitary matrix parity for `n=2,4,6,8` and "
        f"random-state DFT parity for `n=10`).",
        f"- In QPE, exact dyadic eigenphases (`j/2^t`) are recovered with probability `1.000000` "
        f"for both diagonal and general non-diagonal 1- and 2-qubit unitaries, while irrational phases "
        f"stay strictly above the theoretical peak bound `4/pi^2 = {QPE_PEAK_LOWER_BOUND:.6f}` "
        f"(observed minimum `{qpe_min_irr_peak:.6f}`).",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
