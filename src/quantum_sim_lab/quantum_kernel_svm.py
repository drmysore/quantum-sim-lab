"""ZZ/IQP quantum fidelity kernel, KTA, dual SMO SVM, and concentration diagnostics.

Conventions:
- Single-threaded CPU execution (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).
- Double precision (`torch.complex128` amplitudes, `torch.float64` / `np.float64` real values).
- Big-endian qubit ordering matching `quantum_sim_lab.statevector_vqe`.
- Pure PyTorch + NumPy implementation (no scipy / sklearn).
- All quantum kernel evaluations are exact CPU statevector simulations, not
  quantum hardware measurements or finite-shot swap-test / compute-uncompute samples.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from quantum_sim_lab.statevector_vqe import (
    DEVICE_CPU,
    DTYPE_COMPLEX,
    DTYPE_REAL,
    StatevectorSimulator,
)

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Feature-map topology and ZZ / IQP statevector encoding
# ---------------------------------------------------------------------------


def entanglement_edges(n_qubits: int, entanglement: str = "full") -> list[tuple[int, int]]:
    """Return qubit pairs `(i, j)` for the requested ZZ entangling graph."""
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    mode = entanglement.lower()
    if mode == "full":
        return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    if mode == "linear":
        return [(i, i + 1) for i in range(n_qubits - 1)]
    if mode == "circular":
        edges = [(i, i + 1) for i in range(n_qubits - 1)]
        if n_qubits > 2:
            edges.append((n_qubits - 1, 0))
        return edges
    raise ValueError(
        f"Unsupported entanglement {entanglement!r}; expected 'full', 'linear', or 'circular'"
    )


def _as_2d_real_tensor(x: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(device=DEVICE_CPU, dtype=DTYPE_REAL)
    else:
        t = torch.as_tensor(np.asarray(x, dtype=np.float64), device=DEVICE_CPU, dtype=DTYPE_REAL)
    if t.ndim != 2:
        raise ValueError(f"expected 2D feature array (n_samples, n_features), got shape {tuple(t.shape)}")
    return t


def _as_1d_real_tensor(x: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(device=DEVICE_CPU, dtype=DTYPE_REAL)
    else:
        t = torch.as_tensor(np.asarray(x, dtype=np.float64), device=DEVICE_CPU, dtype=DTYPE_REAL)
    if t.ndim != 1:
        raise ValueError(f"expected 1D feature vector (n_features,), got shape {tuple(t.shape)}")
    return t


def zz_feature_map_phases(
    x: np.ndarray | torch.Tensor,
    *,
    entanglement: str = "full",
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Compute ZZ-feature-map single- and two-qubit phase angles.

    Follows Havlicek et al. (Nature 2019) at `alpha=1.0`:
      phi_i(x)    = alpha * x_i
      phi_{ij}(x) = alpha * (pi - x_i) * (pi - x_j)
    for the diagonal unitary
      D(x) = exp(i * sum_i phi_i(x) Z_i + i * sum_{(i,j)} phi_{ij}(x) Z_i Z_j).
    """
    if isinstance(x, torch.Tensor):
        xt = x.to(device=DEVICE_CPU, dtype=DTYPE_REAL)
    else:
        xt = torch.as_tensor(np.asarray(x, dtype=np.float64), device=DEVICE_CPU, dtype=DTYPE_REAL)
    if xt.ndim not in (1, 2):
        raise ValueError(f"expected 1D or 2D feature array, got shape {tuple(xt.shape)}")
    n_qubits = xt.shape[-1]
    edges = entanglement_edges(n_qubits, entanglement=entanglement)
    scale = float(alpha)
    phi_1 = scale * xt
    if edges:
        idx_i = [i for i, _ in edges]
        idx_j = [j for _, j in edges]
        phi_2 = scale * (math.pi - xt[..., idx_i]) * (math.pi - xt[..., idx_j])
    else:
        phi_2 = torch.zeros((*xt.shape[:-1], 0), dtype=DTYPE_REAL, device=DEVICE_CPU)
    return phi_1, phi_2, edges


def _apply_hadamard_all_batch(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Apply `H^{\\otimes N}` to a batch of statevectors of shape `(M, 2^N)`."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    batch = states.shape[0]
    work = states
    for q in range(n_qubits):
        left = 1 << q
        right = 1 << (n_qubits - 1 - q)
        view = work.reshape(batch, left, 2, right)
        a = view[:, :, 0, :]
        b = view[:, :, 1, :]
        work = torch.stack((a + b, a - b), dim=2) * inv_sqrt2
    return work.reshape(batch, 1 << n_qubits)


def _basis_spins(n_qubits: int) -> torch.Tensor:
    """Return Z-eigenvalue table of shape `(2^N, N)` with entries in `{+1, -1}` (big-endian)."""
    dim = 1 << n_qubits
    basis = torch.arange(dim, device=DEVICE_CPU, dtype=torch.int64).unsqueeze(1)
    shifts = torch.arange(n_qubits - 1, -1, -1, device=DEVICE_CPU, dtype=torch.int64).unsqueeze(0)
    bits = (basis >> shifts) & 1
    return (1.0 - 2.0 * bits.to(DTYPE_REAL))


def encode_zz_feature_map_batch(
    x: np.ndarray | torch.Tensor,
    *,
    reps: int = 2,
    entanglement: str = "full",
    alpha: float = 1.0,
) -> torch.Tensor:
    """Encode a batch `(M, N)` into ZZ/IQP statevectors `(M, 2^N)` (`complex128`).

    Circuit: `[D(x) H^{\\otimes N}]^{reps} |0>^{\\otimes N}`, where `D(x)` is diagonal
    in the computational basis.
    """
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    xt = _as_2d_real_tensor(x)
    n_samples, n_qubits = xt.shape
    if n_qubits < 1:
        raise ValueError("feature dimension n_qubits must be >= 1")
    phi_1, phi_2, edges = zz_feature_map_phases(xt, entanglement=entanglement, alpha=alpha)

    spins = _basis_spins(n_qubits)  # (2^N, N)
    theta = phi_1 @ spins.T  # (M, 2^N)
    if edges:
        idx_i = [i for i, _ in edges]
        idx_j = [j for _, j in edges]
        pair_spins = spins[:, idx_i] * spins[:, idx_j]  # (2^N, E)
        theta = theta + phi_2 @ pair_spins.T
    diag_phase = torch.exp(1.0j * theta.to(DTYPE_COMPLEX))  # (M, 2^N)

    dim = 1 << n_qubits
    # First layer H^{\otimes N} |0> is the uniform superposition |+>^{\otimes N}.
    states = torch.full((n_samples, dim), 1.0 / math.sqrt(float(dim)), dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    states = states * diag_phase
    for _ in range(reps - 1):
        states = _apply_hadamard_all_batch(states, n_qubits)
        states = states * diag_phase
    return states


def encode_zz_feature_map(
    x: np.ndarray | torch.Tensor,
    *,
    reps: int = 2,
    entanglement: str = "full",
    alpha: float = 1.0,
) -> torch.Tensor:
    """Encode a single feature vector `(N,)` into a ZZ/IQP statevector `(2^N,)`."""
    xt = _as_1d_real_tensor(x)
    return encode_zz_feature_map_batch(
        xt.unsqueeze(0), reps=reps, entanglement=entanglement, alpha=alpha
    )[0]


def zz_feature_map_statevector_gatelevel(
    x: np.ndarray | torch.Tensor,
    *,
    reps: int = 2,
    entanglement: str = "full",
    alpha: float = 1.0,
) -> torch.Tensor:
    """Explicit gate-by-gate ZZ feature map built on `statevector_vqe.StatevectorSimulator`.

    Uses `RZ(-2 * phi) = exp(+i * phi * Z)` and `CNOT(i, j) RZ(-2 * phi, j) CNOT(i, j)
    = exp(+i * phi * Z_i Z_j)`. Intended as an exact cross-check for the batched encoder.
    """
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    xt = _as_1d_real_tensor(x)
    n_qubits = xt.shape[0]
    phi_1, phi_2, edges = zz_feature_map_phases(xt, entanglement=entanglement, alpha=alpha)

    sim = StatevectorSimulator(n_qubits)
    for _ in range(reps):
        for q in range(n_qubits):
            sim.h(q)
        for q in range(n_qubits):
            sim.rz(-2.0 * phi_1[q], q)
        for e_idx, (i, j) in enumerate(edges):
            sim.cnot(i, j)
            sim.rz(-2.0 * phi_2[e_idx], j)
            sim.cnot(i, j)
    return sim.state


# ---------------------------------------------------------------------------
# Fidelity & classical kernels, matrix checks, and KTA
# ---------------------------------------------------------------------------


def quantum_fidelity_kernel(
    states_a: torch.Tensor,
    states_b: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute exact fidelity kernel `K_ij = |<phi_a(i) | phi_b(j)>|^2`."""
    if states_a.ndim != 2:
        raise ValueError(f"states_a must be 2D (n_samples, 2^N), got shape {tuple(states_a.shape)}")
    a = states_a.to(device=DEVICE_CPU, dtype=DTYPE_COMPLEX)
    if states_b is None:
        b = a
    else:
        if states_b.ndim != 2:
            raise ValueError(
                f"states_b must be 2D (n_samples, 2^N), got shape {tuple(states_b.shape)}"
            )
        if states_b.shape[1] != a.shape[1]:
            raise ValueError(
                f"statevector dimensions differ: {a.shape[1]} vs {states_b.shape[1]}"
            )
        b = states_b.to(device=DEVICE_CPU, dtype=DTYPE_COMPLEX)
    overlaps = a.conj() @ b.T
    kernel = overlaps.abs().pow(2)
    return kernel.detach().cpu().numpy().astype(np.float64, copy=False)


def zz_kernel_matrix(
    x_a: np.ndarray | torch.Tensor,
    x_b: np.ndarray | torch.Tensor | None = None,
    *,
    reps: int = 2,
    entanglement: str = "full",
    alpha: float = 1.0,
) -> np.ndarray:
    """Compute exact ZZ-feature-map fidelity kernel matrix between `x_a` and `x_b`."""
    states_a = encode_zz_feature_map_batch(
        x_a, reps=reps, entanglement=entanglement, alpha=alpha
    )
    if x_b is None:
        return quantum_fidelity_kernel(states_a)
    states_b = encode_zz_feature_map_batch(
        x_b, reps=reps, entanglement=entanglement, alpha=alpha
    )
    return quantum_fidelity_kernel(states_a, states_b)


def linear_kernel_matrix(
    x_a: np.ndarray,
    x_b: np.ndarray | None = None,
) -> np.ndarray:
    """Compute classical linear kernel `K_ij = x_a[i] . x_b[j]`."""
    a = np.asarray(x_a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"x_a must be 2D, got shape {a.shape}")
    if x_b is None:
        b = a
    else:
        b = np.asarray(x_b, dtype=np.float64)
        if b.ndim != 2 or b.shape[1] != a.shape[1]:
            raise ValueError(f"x_b shape {b.shape} incompatible with x_a shape {a.shape}")
    return np.ascontiguousarray(a @ b.T, dtype=np.float64)


def default_rbf_gamma(x: np.ndarray) -> float:
    """Scale heuristic `gamma = 1 / (d * var(x))` matching standard SVM defaults."""
    a = np.asarray(x, dtype=np.float64)
    var = float(np.var(a))
    if var <= 0.0:
        return 1.0 / max(1, a.shape[1])
    return 1.0 / (a.shape[1] * var)


def rbf_kernel_matrix(
    x_a: np.ndarray,
    x_b: np.ndarray | None = None,
    *,
    gamma: float | None = None,
) -> np.ndarray:
    """Compute classical RBF (Gaussian) kernel `K_ij = exp(-gamma ||x_a[i] - x_b[j]||^2)`."""
    a = np.asarray(x_a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"x_a must be 2D, got shape {a.shape}")
    if x_b is None:
        b = a
    else:
        b = np.asarray(x_b, dtype=np.float64)
        if b.ndim != 2 or b.shape[1] != a.shape[1]:
            raise ValueError(f"x_b shape {b.shape} incompatible with x_a shape {a.shape}")
    g = default_rbf_gamma(a) if gamma is None else float(gamma)
    if g <= 0.0:
        raise ValueError(f"gamma must be > 0, got {g}")
    sq_a = np.sum(a * a, axis=1, keepdims=True)
    sq_b = np.sum(b * b, axis=1, keepdims=True).T
    sq_dist = np.maximum(0.0, sq_a + sq_b - 2.0 * (a @ b.T))
    return np.ascontiguousarray(np.exp(-g * sq_dist), dtype=np.float64)


@dataclass(frozen=True)
class KernelDiagnostics:
    """Symmetry, PSD, unit-diagonal, and off-diagonal spread metrics for a Gram matrix."""

    symmetry_error: float
    max_symmetry_error: float
    min_eigenvalue: float
    max_eigenvalue: float
    trace: float
    unit_diagonal_error: float
    is_symmetric: bool
    is_psd: bool
    is_unit_diagonal: bool
    is_valid: bool
    off_diagonal_mean: float
    off_diagonal_std: float
    off_diagonal_var: float
    off_diagonal_min: float
    off_diagonal_max: float


def validate_kernel_matrix(
    kernel: np.ndarray,
    *,
    atol: float = 1e-10,
    check_unit_diagonal: bool = True,
) -> KernelDiagnostics:
    """Check symmetry, PSD spectrum, unit diagonal, and off-diagonal statistics."""
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError(f"kernel matrix must be square 2D, got shape {k.shape}")
    if k.shape[0] < 1:
        raise ValueError("kernel matrix must be non-empty")

    diff = k - k.T
    sym_err = float(np.linalg.norm(diff, ord="fro"))
    max_sym_err = float(np.max(np.abs(diff)))
    k_sym = 0.5 * (k + k.T)
    evals = np.linalg.eigvalsh(k_sym)
    min_eig = float(evals[0])
    max_eig = float(evals[-1])
    tr = float(np.trace(k))
    unit_diag_err = float(np.max(np.abs(np.diag(k) - 1.0)))

    is_sym = max_sym_err <= atol
    is_psd = min_eig >= -atol
    is_unit_diag = unit_diag_err <= atol
    is_valid = is_sym and is_psd and (is_unit_diag if check_unit_diagonal else True)

    n = k.shape[0]
    if n > 1:
        tri = k[np.triu_indices(n, k=1)]
        off_mean = float(np.mean(tri))
        off_var = float(np.var(tri))
        off_std = float(np.std(tri))
        off_min = float(np.min(tri))
        off_max = float(np.max(tri))
    else:
        off_mean = off_var = off_std = off_min = off_max = 0.0

    return KernelDiagnostics(
        symmetry_error=sym_err,
        max_symmetry_error=max_sym_err,
        min_eigenvalue=min_eig,
        max_eigenvalue=max_eig,
        trace=tr,
        unit_diagonal_error=unit_diag_err,
        is_symmetric=is_sym,
        is_psd=is_psd,
        is_unit_diagonal=is_unit_diag,
        is_valid=is_valid,
        off_diagonal_mean=off_mean,
        off_diagonal_std=off_std,
        off_diagonal_var=off_var,
        off_diagonal_min=off_min,
        off_diagonal_max=off_max,
    )


def _validate_binary_labels(labels: np.ndarray, expected_len: int) -> np.ndarray:
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if y.shape[0] != expected_len:
        raise ValueError(f"label length {y.shape[0]} does not match kernel size {expected_len}")
    unique = set(np.unique(y).tolist())
    if not unique.issubset({-1.0, 1.0}):
        raise ValueError(f"binary labels must lie in {{-1, +1}}, got {sorted(unique)}")
    return y


def kernel_target_alignment(kernel: np.ndarray, labels: np.ndarray) -> float:
    """Compute Cristianini et al. (2001) Kernel-Target Alignment `<K, y y^T>_F / (m ||K||_F)`."""
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError(f"kernel must be square 2D, got shape {k.shape}")
    y = _validate_binary_labels(labels, k.shape[0])
    k_norm = float(np.linalg.norm(k, ord="fro"))
    if k_norm == 0.0:
        return 0.0
    m = float(y.shape[0])
    return float((y @ k @ y) / (m * k_norm))


def centered_kernel_target_alignment(kernel: np.ndarray, labels: np.ndarray) -> float:
    """Compute Cortes et al. (2012) centered KTA `<H K H, H y y^T H>_F / (||K_c||_F ||K_yc||_F)`."""
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError(f"kernel must be square 2D, got shape {k.shape}")
    y = _validate_binary_labels(labels, k.shape[0])
    yc = y - float(np.mean(y))
    row_mean = np.mean(k, axis=1, keepdims=True)
    col_mean = np.mean(k, axis=0, keepdims=True)
    grand_mean = float(np.mean(k))
    kc = k - row_mean - col_mean + grand_mean
    kc_norm = float(np.linalg.norm(kc, ord="fro"))
    yc_norm_sq = float(np.dot(yc, yc))
    if kc_norm == 0.0 or yc_norm_sq == 0.0:
        return 0.0
    return float((yc @ kc @ yc) / (kc_norm * yc_norm_sq))


# ---------------------------------------------------------------------------
# Pure-NumPy dual soft-margin SVM solver (Keerthi et al. 2001 two-threshold SMO)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualSVMModel:
    """Fitted kernel soft-margin SVM from exact dual SMO optimization."""

    alphas: np.ndarray
    bias: float
    c: float
    support_indices: np.ndarray
    support_labels: np.ndarray
    support_alphas: np.ndarray
    dual_objective: float
    equality_error: float
    kkt_violation: float
    iterations: int
    converged: bool

    def decision_function(self, k_test: np.ndarray) -> np.ndarray:
        """Evaluate `f(x) = sum_{s in SV} alpha_s y_s K(x, x_s) + b`."""
        kt = np.asarray(k_test, dtype=np.float64)
        if kt.ndim != 2:
            raise ValueError(f"k_test must be 2D (n_test, n_train), got shape {kt.shape}")
        if self.support_indices.size == 0:
            return np.full(kt.shape[0], self.bias, dtype=np.float64)
        coef = self.support_alphas * self.support_labels
        return kt[:, self.support_indices] @ coef + self.bias

    def predict(self, k_test: np.ndarray) -> np.ndarray:
        """Return predicted labels in `{-1, +1}`."""
        scores = self.decision_function(k_test)
        return np.where(scores >= 0.0, 1.0, -1.0)


def fit_dual_svm(
    k_train: np.ndarray,
    y_train: np.ndarray,
    *,
    c: float = 1.0,
    tol: float = 1e-6,
    max_iter: int = 20000,
    sv_atol: float = 1e-9,
) -> DualSVMModel:
    """Solve the dual soft-margin SVM QP via Keerthi et al. (2001) maximal-violating-pair SMO.

    Maximizes:
      W(alpha) = sum_i alpha_i - 0.5 * sum_{i,j} alpha_i alpha_j y_i y_j K_{ij}
    subject to:
      0 <= alpha_i <= C,   sum_i alpha_i y_i = 0.
    """
    k = np.asarray(k_train, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError(f"k_train must be square 2D, got shape {k.shape}")
    m = k.shape[0]
    y = _validate_binary_labels(y_train, m)
    if not (np.any(y == 1.0) and np.any(y == -1.0)):
        raise ValueError("y_train must contain both classes -1 and +1")
    c_val = float(c)
    if c_val <= 0.0:
        raise ValueError(f"regularization C must be > 0, got {c_val}")

    # Symmetrize copy for exact dual QP arithmetic.
    k_sym = 0.5 * (k + k.T)
    diag = np.diag(k_sym)

    alpha = np.zeros(m, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)  # g_i = sum_j alpha_j y_j K_{ij}
    r = y.copy()  # r_i = y_i - g_i

    pos = y > 0.0
    neg = ~pos
    eps_box = 1e-12 * max(1.0, c_val)

    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        i_low_mask = (pos & (alpha < c_val - eps_box)) | (neg & (alpha > eps_box))
        i_high_mask = (neg & (alpha < c_val - eps_box)) | (pos & (alpha > eps_box))
        if not (np.any(i_low_mask) and np.any(i_high_mask)):
            converged = True
            break

        # Pick i in I_low maximizing r_i, and j in I_high minimizing r_j.
        r_low = np.where(i_low_mask, r, -np.inf)
        r_high = np.where(i_high_mask, r, np.inf)
        i = int(np.argmax(r_low))
        j = int(np.argmin(r_high))

        b_low = float(r[i])
        b_high = float(r[j])
        if b_low - b_high <= tol:
            converged = True
            break
        if i == j:
            break

        yi, yj = float(y[i]), float(y[j])
        ai, aj = float(alpha[i]), float(alpha[j])
        if yi != yj:
            low = max(0.0, aj - ai)
            high = min(c_val, c_val + aj - ai)
        else:
            low = max(0.0, ai + aj - c_val)
            high = min(c_val, ai + aj)
        if high - low <= 1e-15:
            break

        eta = float(diag[i] + diag[j] - 2.0 * k_sym[i, j])
        slope = yj * (b_high - b_low)  # dW/d(alpha_j) at current point
        if eta > 1e-12:
            aj_new = aj + slope / eta
        else:
            # Linear/degenerate direction: step to the feasible endpoint increasing W.
            aj_new = high if slope > 0.0 else low
        aj_new = min(high, max(low, aj_new))
        ai_new = ai + yi * yj * (aj - aj_new)

        dai = ai_new - ai
        daj = aj_new - aj
        if abs(daj) <= 1e-15 and abs(dai) <= 1e-15:
            break

        alpha[i] = ai_new
        alpha[j] = aj_new
        g = g + (dai * yi) * k_sym[:, i] + (daj * yj) * k_sym[:, j]
        r = y - g

    # Recompute g cleanly from final alpha to eliminate accumulated drift.
    ay = alpha * y
    g = k_sym @ ay
    r = y - g
    i_low_mask = (pos & (alpha < c_val - eps_box)) | (neg & (alpha > eps_box))
    i_high_mask = (neg & (alpha < c_val - eps_box)) | (pos & (alpha > eps_box))
    b_low = float(np.max(r[i_low_mask])) if np.any(i_low_mask) else 0.0
    b_high = float(np.min(r[i_high_mask])) if np.any(i_high_mask) else 0.0
    free_mask = (alpha > eps_box) & (alpha < c_val - eps_box)
    if np.any(free_mask):
        bias = float(np.mean(r[free_mask]))
    else:
        bias = 0.5 * (b_low + b_high)
    kkt_violation = max(0.0, b_low - b_high)
    eq_err = float(abs(np.sum(ay)))
    dual_obj = float(np.sum(alpha) - 0.5 * np.dot(ay, g))

    sv_idx = np.flatnonzero(alpha > sv_atol)
    return DualSVMModel(
        alphas=alpha,
        bias=bias,
        c=c_val,
        support_indices=sv_idx,
        support_labels=y[sv_idx].copy(),
        support_alphas=alpha[sv_idx].copy(),
        dual_objective=dual_obj,
        equality_error=eq_err,
        kkt_violation=kkt_violation,
        iterations=iters,
        converged=converged,
    )


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: {yt.shape} vs {yp.shape}")
    return float(np.mean(yt == yp))


# ---------------------------------------------------------------------------
# Synthetic datasets (quantum-friendly and classical non-quantum-friendly)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinaryDataset:
    """Train/test split for a binary classification dataset with labels in `{-1, +1}`."""

    name: str
    description: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    n_features: int


def _random_unitary_np(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-distributed unitary via QR decomposition (Mezzadri 2007)."""
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = np.where(np.abs(diag) > 0.0, diag / np.abs(diag), 1.0 + 0.0j)
    return q * phases


def _parity_z_diagonal(n_qubits: int) -> np.ndarray:
    """Diagonal eigenvalues of `Z^{\\otimes N}` in big-endian basis order."""
    dim = 1 << n_qubits
    diag = np.empty(dim, dtype=np.float64)
    for b in range(dim):
        diag[b] = 1.0 if (b.bit_count() % 2 == 0) else -1.0
    return diag


def make_quantum_adhoc_dataset(
    n_qubits: int = 2,
    n_train: int = 60,
    n_test: int = 40,
    *,
    gap: float = 0.25,
    reps: int = 2,
    entanglement: str = "full",
    alpha: float = 1.0,
    seed: int = 42,
) -> BinaryDataset:
    """Generate Havlicek et al. (Nature 2019) ad-hoc ZZ-feature-map separable dataset.

    Labels are `sign(<phi(x) | V^dag Z^{xN} V | phi(x)>)` for a fixed Haar-random
    unitary `V`, rejecting points inside `|<phi(x) | O | phi(x)>| < gap`.
    Both train and test splits are class-balanced.
    """
    if n_train % 2 != 0 or n_test % 2 != 0:
        raise ValueError("n_train and n_test must be even for class-balanced splits")
    rng = np.random.default_rng(seed)
    dim = 1 << n_qubits
    v = _random_unitary_np(dim, rng)
    z_diag = _parity_z_diagonal(n_qubits)
    # Observable O = V^dag diag(Z^{xN}) V
    obs = torch.as_tensor(v.conj().T @ (z_diag[:, None] * v), dtype=DTYPE_COMPLEX, device=DEVICE_CPU)

    need_pos = (n_train + n_test) // 2
    need_neg = (n_train + n_test) // 2
    pos_x: list[np.ndarray] = []
    neg_x: list[np.ndarray] = []

    batch_size = 256
    max_batches = 200
    for _ in range(max_batches):
        if len(pos_x) >= need_pos and len(neg_x) >= need_neg:
            break
        cand = rng.uniform(0.0, 2.0 * math.pi, size=(batch_size, n_qubits))
        states = encode_zz_feature_map_batch(
            cand, reps=reps, entanglement=entanglement, alpha=alpha
        )
        # s_i = <phi_i | O | phi_i>
        o_states = states @ obs.T
        scores = (states.conj() * o_states).sum(dim=1).real.numpy()
        for idx in range(batch_size):
            sc = float(scores[idx])
            if sc >= gap and len(pos_x) < need_pos:
                pos_x.append(cand[idx])
            elif sc <= -gap and len(neg_x) < need_neg:
                neg_x.append(cand[idx])
    if len(pos_x) < need_pos or len(neg_x) < need_neg:
        raise RuntimeError(
            f"failed to sample enough ad-hoc points with gap={gap}: "
            f"pos={len(pos_x)}/{need_pos}, neg={len(neg_x)}/{need_neg}"
        )

    pos_arr = np.asarray(pos_x, dtype=np.float64)
    neg_arr = np.asarray(neg_x, dtype=np.float64)
    n_pos_tr = n_train // 2

    x_train = np.vstack([pos_arr[:n_pos_tr], neg_arr[:n_pos_tr]])
    y_train = np.concatenate([np.ones(n_pos_tr), -np.ones(n_pos_tr)])
    x_test = np.vstack([pos_arr[n_pos_tr:], neg_arr[n_pos_tr:]])
    y_test = np.concatenate([np.ones(n_test // 2), -np.ones(n_test // 2)])

    perm_tr = rng.permutation(n_train)
    perm_te = rng.permutation(n_test)
    return BinaryDataset(
        name=f"quantum_adhoc_{n_qubits}q",
        description=f"Havlicek et al. ad-hoc ZZ-separable ({n_qubits}q, reps={reps}, gap={gap:.2f})",
        x_train=x_train[perm_tr],
        y_train=y_train[perm_tr],
        x_test=x_test[perm_te],
        y_test=y_test[perm_te],
        n_features=n_qubits,
    )


def make_xor_dataset(
    n_train: int = 80,
    n_test: int = 60,
    *,
    noise: float = 0.35,
    seed: int = 7,
) -> BinaryDataset:
    """Generate a balanced 2D linearly-inseparable XOR Gaussian-cluster dataset."""
    if n_train % 4 != 0 or n_test % 4 != 0:
        raise ValueError("n_train and n_test must be multiples of 4 for balanced quadrants")
    rng = np.random.default_rng(seed)
    centers = (
        (np.array([1.0, 1.0]), 1.0),
        (np.array([-1.0, -1.0]), 1.0),
        (np.array([1.0, -1.0]), -1.0),
        (np.array([-1.0, 1.0]), -1.0),
    )

    def _sample(total: int) -> tuple[np.ndarray, np.ndarray]:
        per = total // 4
        xs = []
        ys = []
        for center, label in centers:
            xs.append(center + rng.normal(scale=noise, size=(per, 2)))
            ys.append(np.full(per, label, dtype=np.float64))
        x = np.vstack(xs)
        y = np.concatenate(ys)
        perm = rng.permutation(total)
        return x[perm], y[perm]

    x_tr, y_tr = _sample(n_train)
    x_te, y_te = _sample(n_test)
    return BinaryDataset(
        name="xor_quadrants",
        description=f"2D XOR four-quadrant clusters (sigma={noise:.2f})",
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        n_features=2,
    )


def make_concentric_circles_dataset(
    n_train: int = 80,
    n_test: int = 60,
    *,
    r_inner: float = 0.55,
    r_outer: float = 1.60,
    noise: float = 0.14,
    seed: int = 13,
) -> BinaryDataset:
    """Generate a balanced 2D radially-symmetric concentric-circles dataset."""
    if n_train % 2 != 0 or n_test % 2 != 0:
        raise ValueError("n_train and n_test must be even for class-balanced splits")
    rng = np.random.default_rng(seed)

    def _sample(total: int) -> tuple[np.ndarray, np.ndarray]:
        half = total // 2
        ang_in = rng.uniform(0.0, 2.0 * math.pi, size=half)
        ang_out = rng.uniform(0.0, 2.0 * math.pi, size=half)
        pts_in = np.column_stack((r_inner * np.cos(ang_in), r_inner * np.sin(ang_in)))
        pts_out = np.column_stack((r_outer * np.cos(ang_out), r_outer * np.sin(ang_out)))
        pts_in = pts_in + rng.normal(scale=noise, size=pts_in.shape)
        pts_out = pts_out + rng.normal(scale=noise, size=pts_out.shape)
        x = np.vstack((pts_in, pts_out))
        y = np.concatenate((-np.ones(half), np.ones(half)))
        perm = rng.permutation(total)
        return x[perm], y[perm]

    x_tr, y_tr = _sample(n_train)
    x_te, y_te = _sample(n_test)
    return BinaryDataset(
        name="concentric_circles",
        description=f"2D concentric circles (r_in={r_inner:.2f}, r_out={r_outer:.2f}, sigma={noise:.2f})",
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        n_features=2,
    )


def _standardize_pair(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x_train, axis=0, keepdims=True)
    std = np.std(x_train, axis=0, keepdims=True)
    std = np.where(std > 1e-12, std, 1.0)
    return (x_train - mean) / std, (x_test - mean) / std


def _scale_to_pi_box(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Train-fitted affine map into `[0, pi]` for non-angular classical datasets."""
    lo = np.min(x_train, axis=0, keepdims=True)
    hi = np.max(x_train, axis=0, keepdims=True)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return math.pi * (x_train - lo) / span, math.pi * (x_test - lo) / span


# ---------------------------------------------------------------------------
# Evaluation and concentration-of-measure diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelEvalResult:
    """Comparison record for one `(dataset, kernel)` dual SVM experiment."""

    dataset_name: str
    kernel_name: str
    c: float
    train_acc: float
    test_acc: float
    kta_train: float
    centered_kta_train: float
    kta_test: float
    n_support_vectors: int
    kkt_violation: float
    min_eigenvalue: float
    symmetry_error: float
    unit_diagonal_error: float
    wall_time_ms: float


def evaluate_kernels_on_dataset(
    dataset: BinaryDataset,
    *,
    c: float = 5.0,
    reps: int = 2,
    entanglement: str = "full",
    alpha: float = 1.0,
    scale_classical_to_zz: bool = False,
) -> list[KernelEvalResult]:
    """Fit and evaluate ZZ quantum, classical RBF, and linear SVMs on one dataset."""
    if scale_classical_to_zz:
        x_tr_q, x_te_q = _scale_to_pi_box(dataset.x_train, dataset.x_test)
    else:
        x_tr_q, x_te_q = dataset.x_train, dataset.x_test
    x_tr_c, x_te_c = _standardize_pair(dataset.x_train, dataset.x_test)
    gamma = default_rbf_gamma(x_tr_c)

    specs = (
        (
            f"ZZ Quantum (reps={reps}, {entanglement})",
            lambda: (
                zz_kernel_matrix(x_tr_q, reps=reps, entanglement=entanglement, alpha=alpha),
                zz_kernel_matrix(x_te_q, x_tr_q, reps=reps, entanglement=entanglement, alpha=alpha),
                zz_kernel_matrix(x_te_q, reps=reps, entanglement=entanglement, alpha=alpha),
            ),
            True,
        ),
        (
            f"Classical RBF (gamma={gamma:.3f})",
            lambda: (
                rbf_kernel_matrix(x_tr_c, gamma=gamma),
                rbf_kernel_matrix(x_te_c, x_tr_c, gamma=gamma),
                rbf_kernel_matrix(x_te_c, gamma=gamma),
            ),
            True,
        ),
        (
            "Classical Linear",
            lambda: (
                linear_kernel_matrix(x_tr_c),
                linear_kernel_matrix(x_te_c, x_tr_c),
                linear_kernel_matrix(x_te_c),
            ),
            False,
        ),
    )

    results: list[KernelEvalResult] = []
    for kernel_name, builder, check_unit in specs:
        t0 = time.perf_counter()
        k_tr, k_te_tr, k_te = builder()
        diag = validate_kernel_matrix(k_tr, check_unit_diagonal=check_unit)
        kta_tr = kernel_target_alignment(k_tr, dataset.y_train)
        ckta_tr = centered_kernel_target_alignment(k_tr, dataset.y_train)
        kta_te = kernel_target_alignment(k_te, dataset.y_test)
        svm = fit_dual_svm(k_tr, dataset.y_train, c=c)
        train_acc = accuracy_score(dataset.y_train, svm.predict(k_tr))
        test_acc = accuracy_score(dataset.y_test, svm.predict(k_te_tr))
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        results.append(
            KernelEvalResult(
                dataset_name=dataset.name,
                kernel_name=kernel_name,
                c=c,
                train_acc=train_acc,
                test_acc=test_acc,
                kta_train=kta_tr,
                centered_kta_train=ckta_tr,
                kta_test=kta_te,
                n_support_vectors=int(svm.support_indices.size),
                kkt_violation=svm.kkt_violation,
                min_eigenvalue=diag.min_eigenvalue,
                symmetry_error=diag.max_symmetry_error,
                unit_diagonal_error=diag.unit_diagonal_error,
                wall_time_ms=elapsed_ms,
            )
        )
    return results


@dataclass(frozen=True)
class ConcentrationResult:
    """Off-diagonal kernel concentration statistics for one qubit count `N`."""

    n_qubits: int
    hilbert_dim: int
    n_samples: int
    n_pairs: int
    reps: int
    off_diag_mean: float
    off_diag_var: float
    off_diag_std: float
    off_diag_min: float
    off_diag_max: float
    haar_mean: float
    haar_var: float
    ratio_var_to_haar: float
    wall_time_ms: float


def haar_fidelity_moments(n_qubits: int) -> tuple[float, float]:
    """Exact mean and variance of `|<psi|phi>|^2` for Haar-random N-qubit states.

    For `d = 2^N`, `F ~ Beta(1, d - 1)`, so:
      E[F]   = 1 / d
      Var[F] = (d - 1) / (d^2 * (d + 1))
    """
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    d = float(1 << n_qubits)
    return 1.0 / d, (d - 1.0) / (d * d * (d + 1.0))


def measure_kernel_concentration(
    qubit_counts: tuple[int, ...] = (2, 4, 6, 8, 10),
    *,
    n_samples: int = 24,
    reps: int = 2,
    entanglement: str = "full",
    alpha: float = 1.0,
    seed: int = 42,
) -> tuple[list[ConcentrationResult], float]:
    """Measure off-diagonal ZZ-kernel variance decay across qubit counts `N`.

    Returns `(per_n_results, log2_var_slope)` where `log2_var_slope` is the OLS
    slope of `log2(off_diag_var)` versus `N` (Haar asymptotic reference: `-2.0`).
    """
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")
    rng = np.random.default_rng(seed)
    results: list[ConcentrationResult] = []
    ns: list[float] = []
    log2_vars: list[float] = []

    for n in qubit_counts:
        x = rng.uniform(0.0, 2.0 * math.pi, size=(n_samples, n))
        t0 = time.perf_counter()
        k = zz_kernel_matrix(x, reps=reps, entanglement=entanglement, alpha=alpha)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        diag = validate_kernel_matrix(k, check_unit_diagonal=True)
        haar_mean, haar_var = haar_fidelity_moments(n)
        n_pairs = n_samples * (n_samples - 1) // 2
        ratio = diag.off_diagonal_var / haar_var if haar_var > 0.0 else float("nan")
        results.append(
            ConcentrationResult(
                n_qubits=n,
                hilbert_dim=1 << n,
                n_samples=n_samples,
                n_pairs=n_pairs,
                reps=reps,
                off_diag_mean=diag.off_diagonal_mean,
                off_diag_var=diag.off_diagonal_var,
                off_diag_std=diag.off_diagonal_std,
                off_diag_min=diag.off_diagonal_min,
                off_diag_max=diag.off_diagonal_max,
                haar_mean=haar_mean,
                haar_var=haar_var,
                ratio_var_to_haar=ratio,
                wall_time_ms=elapsed_ms,
            )
        )
        ns.append(float(n))
        log2_vars.append(math.log2(max(diag.off_diagonal_var, 1e-300)))

    slope = 0.0
    if len(ns) >= 2:
        ns_arr = np.asarray(ns, dtype=np.float64)
        lv_arr = np.asarray(log2_vars, dtype=np.float64)
        n_centered = ns_arr - np.mean(ns_arr)
        slope = float(np.dot(n_centered, lv_arr - np.mean(lv_arr)) / np.dot(n_centered, n_centered))
    return results, slope


# ---------------------------------------------------------------------------
# Benchmark report (`### ` headings only, honest CPU simulation labeling)
# ---------------------------------------------------------------------------


def run_benchmark() -> str:
    """Run CPU statevector quantum kernel SVM benchmarks and return Markdown (`### ` headings)."""
    torch.set_num_threads(1)

    c_val = 5.0
    ds_adhoc = make_quantum_adhoc_dataset(
        n_qubits=2, n_train=60, n_test=40, gap=0.25, reps=2, entanglement="full", alpha=1.0, seed=42
    )
    ds_xor = make_xor_dataset(n_train=80, n_test=60, noise=0.35, seed=7)
    ds_circles = make_concentric_circles_dataset(
        n_train=80, n_test=60, r_inner=0.55, r_outer=1.60, noise=0.14, seed=13
    )

    all_evals: list[KernelEvalResult] = []
    all_evals.extend(evaluate_kernels_on_dataset(ds_adhoc, c=c_val, scale_classical_to_zz=False))
    all_evals.extend(evaluate_kernels_on_dataset(ds_xor, c=c_val, scale_classical_to_zz=True))
    all_evals.extend(evaluate_kernels_on_dataset(ds_circles, c=c_val, scale_classical_to_zz=True))

    conc_results, log2_slope = measure_kernel_concentration(
        qubit_counts=(2, 4, 6, 8, 10),
        n_samples=24,
        reps=2,
        entanglement="full",
        alpha=1.0,
        seed=42,
    )

    svm_rows = [
        f"| `{r.dataset_name}` | {r.kernel_name} | {r.train_acc:.3f} | {r.test_acc:.3f} "
        f"| {r.kta_train:+.3f} | {r.centered_kta_train:+.3f} | {r.n_support_vectors} "
        f"| {r.kkt_violation:.2e} | {r.min_eigenvalue:+.2e} | {r.wall_time_ms:.1f} |"
        for r in all_evals
    ]

    conc_rows = [
        f"| {c.n_qubits} | {c.hilbert_dim} | {c.off_diag_mean:.4e} | {c.haar_mean:.4e} "
        f"| {c.off_diag_var:.4e} | {c.haar_var:.4e} | {c.ratio_var_to_haar:.2f}x | {c.wall_time_ms:.1f} |"
        for c in conc_results
    ]

    # Extract concise verbatim summary stats from the measured runs.
    def _find(ds_name: str, prefix: str) -> KernelEvalResult:
        for r in all_evals:
            if r.dataset_name == ds_name and r.kernel_name.startswith(prefix):
                return r
        raise KeyError((ds_name, prefix))

    adhoc_zz = _find("quantum_adhoc_2q", "ZZ Quantum")
    adhoc_rbf = _find("quantum_adhoc_2q", "Classical RBF")
    adhoc_lin = _find("quantum_adhoc_2q", "Classical Linear")
    xor_zz = _find("xor_quadrants", "ZZ Quantum")
    xor_rbf = _find("xor_quadrants", "Classical RBF")
    xor_lin = _find("xor_quadrants", "Classical Linear")
    circ_zz = _find("concentric_circles", "ZZ Quantum")
    circ_rbf = _find("concentric_circles", "Classical RBF")
    circ_lin = _find("concentric_circles", "Classical Linear")

    lines = [
        "### Simulation Setup",
        "",
        "All results below are exact **CPU statevector simulations** "
        "(PyTorch `complex128`/`float64`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, "
        "pure NumPy dual SMO solver, no scipy/sklearn). They are **not** quantum hardware "
        "measurements, finite-shot swap-test estimates, or noisy QPU kernel evaluations.",
        "",
        "- Quantum embedding: Havlicek et al. (2019) ZZ/IQP feature map "
        "`[D(x) H^{xN}]^{reps} |0>^{xN}` with `phi_i(x) = x_i`, "
        "`phi_{ij}(x) = (pi - x_i)(pi - x_j)`, `reps=2`, `entanglement='full'`, `alpha=1.0`.",
        "- Exact fidelity Gram matrix: `K_ij = |<phi(x_i)|phi(x_j)>|^2`.",
        f"- Dual soft-margin SVM: Keerthi et al. (2001) two-threshold SMO, fixed `C = {c_val:.1f}` across all kernels and datasets (no test-set tuning).",
        "- Preprocessing: classical RBF/Linear use train-fitted z-score standardization on all datasets (RBF `gamma = 1 / (d * var(x_train))`); "
        "non-angular classical datasets (`xor_quadrants`, `concentric_circles`) use train-fitted affine scaling into `[0, pi]` for the ZZ feature map.",
        "",
        "### Quantum vs Classical Kernel SVM Comparison (CPU Simulation)",
        "",
        "| Dataset | Kernel | Train Acc | OOS Acc | KTA | cKTA | SVs | KKT Viol. | `lambda_min` | Time (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *svm_rows,
        "",
        "### Concentration-of-Measure Diagnostic (ZZ Feature Map, reps=2, full)",
        "",
        f"Off-diagonal fidelity kernel statistics over `M = {conc_results[0].n_samples}` i.i.d. uniform samples "
        f"`x ~ Uniform([0, 2*pi)^N)` (`{conc_results[0].n_pairs}` unique pairs per `N`). "
        f"Fitted OLS decay slope of `log2(Var[K_ij])` vs `N`: `{log2_slope:.3f}` "
        "(Haar-random asymptotic reference: `-2.000`).",
        "",
        "| `N` | `2^N` | `Mean[K_ij]` | Haar `1/2^N` | `Var[K_ij]` | Haar `Var` | `Var / Haar` | Time (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *conc_rows,
        "",
        "### Key Observations",
        "",
        f"- **Ad-hoc quantum-separable (`quantum_adhoc_2q`):** ZZ Quantum reaches OOS accuracy `{adhoc_zz.test_acc:.3f}` "
        f"(KTA `{adhoc_zz.kta_train:+.3f}`) vs Classical RBF `{adhoc_rbf.test_acc:.3f}` "
        f"(KTA `{adhoc_rbf.kta_train:+.3f}`) and Linear `{adhoc_lin.test_acc:.3f}` (KTA `{adhoc_lin.kta_train:+.3f}`). "
        "This advantage is *by construction* because labels were generated from a linear separator in the ZZ Hilbert space.",
        f"- **Linearly inseparable XOR (`xor_quadrants`):** Classical RBF achieves `{xor_rbf.test_acc:.3f}` "
        f"(KTA `{xor_rbf.kta_train:+.3f}`), ZZ Quantum achieves `{xor_zz.test_acc:.3f}` "
        f"(KTA `{xor_zz.kta_train:+.3f}`), and Linear achieves `{xor_lin.test_acc:.3f}` (KTA `{xor_lin.kta_train:+.3f}`).",
        f"- **Non-quantum-friendly radial (`concentric_circles`):** Classical RBF achieves `{circ_rbf.test_acc:.3f}` "
        f"(KTA `{circ_rbf.kta_train:+.3f}`), outperforming or matching ZZ Quantum `{circ_zz.test_acc:.3f}` "
        f"(KTA `{circ_zz.kta_train:+.3f}`) and Linear `{circ_lin.test_acc:.3f}` (KTA `{circ_lin.kta_train:+.3f}`).",
        f"- **Exponential concentration:** As `N` increases from `{conc_results[0].n_qubits}` to `{conc_results[-1].n_qubits}`, "
        f"off-diagonal variance drops from `{conc_results[0].off_diag_var:.3e}` to `{conc_results[-1].off_diag_var:.3e}` "
        f"(fitted `log2(Var)` slope `{log2_slope:.3f}`), meaning finite-shot estimation on real hardware would require "
        "exponentially many shots to resolve kernel differences without inductive-bias restriction or bandwidth scaling.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
