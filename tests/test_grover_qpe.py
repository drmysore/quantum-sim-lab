"""Unit and integration tests for grover_qpe (CPU PyTorch complex128 + NumPy)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from quantum_sim_lab.grover_qpe import (
    DEVICE_CPU,
    DTYPE_COMPLEX,
    DTYPE_REAL,
    QPE_PEAK_LOWER_BOUND,
    apply_controlled_unitary,
    apply_iqft,
    apply_qft,
    diagonal_unitary,
    general_unitary_with_phases,
    grover_optimal_iterations,
    grover_theoretical_success_prob,
    is_unitary,
    phase_rotation_unitary,
    qft_gate_count,
    qft_matrix_explicit,
    qft_matrix_from_circuit,
    qpe_circular_error,
    qpe_theoretical_probs,
    run_benchmark,
    run_grover,
    run_qpe,
    uniform_superposition,
)


def _random_state(n_qubits: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=DEVICE_CPU).manual_seed(seed)
    real = torch.randn(1 << n_qubits, generator=gen, dtype=DTYPE_REAL)
    imag = torch.randn(1 << n_qubits, generator=gen, dtype=DTYPE_REAL)
    psi = torch.complex(real, imag)
    return psi / torch.linalg.vector_norm(psi)


# ---------------------------------------------------------------------------
# Grover Amplitude Amplification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_qubits", "marked", "expected_k"),
    [
        (2, (3,), 1),  # M=1, N=4 -> exact P=1.0 at k=1
        (4, (5,), 3),
        (6, (19,), 6),
        (8, (137,), 12),
        (10, (701,), 25),
        (4, (1, 7, 13), 1),
        (6, (3, 17, 29, 51), 3),
        (6, tuple(range(0, 64, 4)), 1),  # M=16=N/4 -> exact P=1.0 at k=1
        (8, (11, 42, 99, 150, 223), 5),
        (10, tuple(range(7, 1007, 100)), 7),  # M=10, N=1024
    ],
)
def test_grover_exact_success_probability_and_optimal_k(
    n_qubits: int,
    marked: tuple[int, ...],
    expected_k: int,
) -> None:
    assert grover_optimal_iterations(n_qubits, len(marked)) == expected_k
    res = run_grover(n_qubits, marked)

    assert res.optimal_k == expected_k
    assert res.max_prob_error < 1e-12
    assert res.state_norm_error < 1e-12
    assert abs(res.optimal_sim_prob - res.optimal_theory_prob) < 1e-12

    # Check exact analytical formula at every iteration
    for k, p_sim in zip(res.iterations, res.simulated_probs):
        p_th = math.sin((2 * k + 1) * math.asin(math.sqrt(len(marked) / (1 << n_qubits)))) ** 2
        assert abs(p_sim - p_th) < 1e-12

    # Exact one-step solutions for M = N/4
    if len(marked) * 4 == (1 << n_qubits):
        assert abs(res.optimal_sim_prob - 1.0) < 1e-13


def test_grover_over_rotation_oscillation() -> None:
    # For n=6, M=1, k_opt=6 (P~0.9966), then drops near 0 around k=12, then rises again.
    res = run_grover(6, (19,), max_iterations=25)
    p_peak1 = res.simulated_probs[6]
    p_trough = res.simulated_probs[12]
    p_peak2 = res.simulated_probs[19]

    assert p_peak1 > 0.99
    assert p_trough < 0.01
    assert p_peak2 > 0.95
    assert res.max_prob_error < 1e-12

    # For n=10, M=1, k_opt=25 (P~0.99946), over-rotation collapses probability.
    res10 = run_grover(10, (701,), max_iterations=55)
    assert res10.optimal_k == 25
    assert res10.simulated_probs[25] > 0.999
    assert res10.min_after_peak_prob < 0.01
    assert res10.max_prob_error < 1e-12


def test_grover_validation_errors() -> None:
    psi = uniform_superposition(3)
    with pytest.raises(ValueError, match="non-empty"):
        run_grover(3, ())
    with pytest.raises(ValueError, match="duplicates"):
        run_grover(3, (1, 1))
    with pytest.raises(ValueError, match="out of range"):
        run_grover(3, (8,))
    with pytest.raises(ValueError, match="n_marked"):
        grover_optimal_iterations(3, 0)
    with pytest.raises(ValueError, match="iterations"):
        grover_theoretical_success_prob(3, 1, -1)
    assert psi.numel() == 8


# ---------------------------------------------------------------------------
# Exact QFT and Inverse QFT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4, 5, 6, 7])
def test_qft_and_iqft_match_explicit_dft_matrix(n_qubits: int) -> None:
    counts = qft_gate_count(n_qubits)
    assert counts["h"] == n_qubits
    assert counts["cp"] == n_qubits * (n_qubits - 1) // 2
    assert counts["swap"] == n_qubits // 2
    assert counts["total"] == counts["h"] + counts["cp"] + counts["swap"]

    f_fwd = qft_matrix_explicit(n_qubits, inverse=False)
    f_inv = qft_matrix_explicit(n_qubits, inverse=True)
    u_fwd = qft_matrix_from_circuit(n_qubits, inverse=False)
    u_inv = qft_matrix_from_circuit(n_qubits, inverse=True)

    assert float(torch.linalg.matrix_norm(u_fwd - f_fwd, ord="fro").item()) < 1e-12
    assert float(torch.linalg.matrix_norm(u_inv - f_inv, ord="fro").item()) < 1e-12
    assert float(torch.max(torch.abs(u_fwd - f_fwd)).item()) < 1e-13
    assert float(torch.max(torch.abs(u_inv - f_inv)).item()) < 1e-13

    ok_u, _ = is_unitary(u_fwd, atol=1e-12)
    assert ok_u
    eye = torch.eye(1 << n_qubits, dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    assert float(torch.linalg.matrix_norm(u_inv @ u_fwd - eye, ord="fro").item()) < 1e-12


def test_qft_n10_vector_parity_and_roundtrip() -> None:
    n_qubits = 10
    psi = _random_state(n_qubits, seed=42)
    qft_psi = apply_qft(psi, n_qubits)
    iqft_psi = apply_iqft(psi, n_qubits)

    f_fwd = qft_matrix_explicit(n_qubits, inverse=False)
    f_inv = qft_matrix_explicit(n_qubits, inverse=True)

    assert float(torch.linalg.vector_norm(qft_psi - f_fwd @ psi).item()) < 1e-12
    assert float(torch.linalg.vector_norm(iqft_psi - f_inv @ psi).item()) < 1e-12
    assert float(torch.linalg.vector_norm(apply_iqft(qft_psi, n_qubits) - psi).item()) < 1e-12


def test_qft_known_basis_states_and_subregister() -> None:
    # QFT |0> = |+>^n
    n = 4
    ket0 = torch.zeros(1 << n, dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    ket0[0] = 1.0
    assert torch.allclose(apply_qft(ket0, n), uniform_superposition(n), atol=1e-13)

    # Sub-register QFT on qubits (0, 1, 2) of a 5-qubit state equals F_3 (x) I_2.
    psi5 = _random_state(5, seed=99)
    sub_out = apply_qft(psi5, 5, qubits=(0, 1, 2))
    ref_out = torch.kron(qft_matrix_explicit(3), torch.eye(4, dtype=DTYPE_COMPLEX)) @ psi5
    assert float(torch.linalg.vector_norm(sub_out - ref_out).item()) < 1e-13

    sub_rt = apply_iqft(sub_out, 5, qubits=(0, 1, 2))
    assert float(torch.linalg.vector_norm(sub_rt - psi5).item()) < 1e-13


def test_controlled_unitary_matches_explicit_matrix() -> None:
    u, _, _ = general_unitary_with_phases((0.1, 0.3, 0.5, 0.7), seed=3)
    psi = _random_state(4, seed=77)
    out = apply_controlled_unitary(psi, u, control=2, targets=(0, 3), n_qubits=4)

    # Explicit reference on 4-qubit big-endian basis states.
    ref = torch.zeros_like(psi)
    for x in range(16):
        c_bit = (x >> (3 - 2)) & 1
        if c_bit == 0:
            ref[x] = ref[x] + psi[x]
        else:
            t0 = (x >> (3 - 0)) & 1
            t1 = (x >> (3 - 3)) & 1
            t_in = (t0 << 1) | t1
            base = x & ~((1 << 3) | 1)
            for t_out in range(4):
                y = base | (((t_out >> 1) & 1) << 3) | (t_out & 1)
                ref[y] = ref[y] + u[t_out, t_in] * psi[x]
    assert float(torch.linalg.vector_norm(out - ref).item()) < 1e-13


# ---------------------------------------------------------------------------
# Quantum Phase Estimation (QPE)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("t_qubits", "k_true"),
    [(3, 0), (3, 1), (3, 3), (3, 7), (4, 5), (6, 13), (8, 173)],
)
def test_qpe_exact_dyadic_1q_diagonal(t_qubits: int, k_true: int) -> None:
    phi = k_true / (1 << t_qubits)
    u = phase_rotation_unitary(phi)
    ket1 = torch.tensor([0.0, 1.0], dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    res = run_qpe(u, ket1, t_qubits=t_qubits, true_phi=phi)

    assert res.estimated_k == k_true
    assert res.estimated_phi == pytest.approx(phi, abs=1e-15)
    assert abs(res.peak_prob - 1.0) < 1e-12
    assert res.circular_error == pytest.approx(0.0, abs=1e-15)
    assert res.max_dist_error is not None and res.max_dist_error < 1e-12
    assert res.eigen_residual is not None and res.eigen_residual < 1e-13
    assert res.state_norm_error < 1e-12


def test_qpe_exact_dyadic_1q_and_2q_general_unitaries() -> None:
    # 1-qubit non-diagonal unitary
    u1, v1, p1 = general_unitary_with_phases((0.25, 5.0 / 16.0), seed=11)
    assert float(torch.abs(u1[0, 1]).item()) > 1e-3  # confirm genuinely non-diagonal
    for idx in (0, 1):
        res = run_qpe(u1, v1[:, idx], t_qubits=4, true_phi=p1[idx])
        assert abs(res.peak_prob - 1.0) < 1e-12
        assert res.circular_error is not None and res.circular_error < 1e-14

    # 2-qubit diagonal unitary diag(1, i, -1, -i)
    d2 = diagonal_unitary((0.0, 0.25, 0.5, 0.75))
    for idx, phi in enumerate((0.0, 0.25, 0.5, 0.75)):
        basis = torch.zeros(4, dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
        basis[idx] = 1.0
        res = run_qpe(d2, basis, t_qubits=2, true_phi=phi)
        assert abs(res.peak_prob - 1.0) < 1e-12
        assert res.estimated_k == idx

    # 2-qubit general non-diagonal unitary
    phases2 = (0.125, 11.0 / 32.0, 0.5, 0.75)
    u2, v2, p2 = general_unitary_with_phases(phases2, seed=17)
    assert float(torch.abs(u2[0, 1]).item()) > 1e-3
    for idx in range(4):
        res = run_qpe(u2, v2[:, idx], t_qubits=5, true_phi=p2[idx])
        assert abs(res.peak_prob - 1.0) < 1e-12
        assert res.circular_error is not None and res.circular_error < 1e-14
        assert res.max_dist_error is not None and res.max_dist_error < 1e-12


@pytest.mark.parametrize(
    "phi",
    [
        1.0 / 3.0,
        1.0 / (2.0 * math.pi),
        (math.sqrt(5.0) - 1.0) / 2.0,
        1.0 / math.sqrt(2.0),
        math.e / 4.0,
    ],
)
def test_qpe_irrational_phases_peak_bound_and_dirichlet_parity(phi: float) -> None:
    t_qubits = 8
    # 1-qubit diagonal
    u1 = phase_rotation_unitary(phi)
    ket1 = torch.tensor([0.0, 1.0], dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    res1 = run_qpe(u1, ket1, t_qubits=t_qubits, true_phi=phi)
    assert res1.peak_prob >= QPE_PEAK_LOWER_BOUND - 1e-12
    assert res1.passes_peak_bound
    assert res1.two_bin_prob > 8.0 / (math.pi**2) - 1e-2
    assert res1.max_dist_error is not None and res1.max_dist_error < 1e-12
    assert res1.circular_error is not None and res1.circular_error <= 0.5 / (1 << t_qubits) + 1e-15

    # 2-qubit general non-diagonal
    u2, v2, p2 = general_unitary_with_phases((0.1, phi, 0.4, 0.9), seed=29)
    res2 = run_qpe(u2, v2[:, 1], t_qubits=t_qubits, true_phi=p2[1])
    assert res2.peak_prob >= QPE_PEAK_LOWER_BOUND - 1e-12
    assert res2.passes_peak_bound
    assert res2.max_dist_error is not None and res2.max_dist_error < 1e-12
    assert res2.circular_error is not None and res2.circular_error <= 0.5 / (1 << t_qubits) + 1e-15


def test_qpe_half_bin_worst_case_approaches_4_over_pi_squared() -> None:
    t_qubits = 8
    phi = (37.5) / (1 << t_qubits)  # exact midpoint between bins 37 and 38
    u = phase_rotation_unitary(phi)
    ket1 = torch.tensor([0.0, 1.0], dtype=DTYPE_COMPLEX, device=DEVICE_CPU)
    res = run_qpe(u, ket1, t_qubits=t_qubits, true_phi=phi)

    assert res.peak_prob >= QPE_PEAK_LOWER_BOUND
    assert abs(res.peak_prob - QPE_PEAK_LOWER_BOUND) < 1e-4
    assert abs(res.probs[37] - res.probs[38]) < 1e-13
    assert res.max_dist_error is not None and res.max_dist_error < 1e-12


def test_qpe_superposition_of_eigenstates() -> None:
    u, v, p = general_unitary_with_phases((0.25, 0.625, 0.1, 0.9), seed=5)
    c0, c1 = 0.6, 0.8
    psi = c0 * v[:, 0] + c1 * v[:, 1]
    res = run_qpe(u, psi, t_qubits=4, true_phi=None)

    expected = (c0**2) * qpe_theoretical_probs(4, p[0]) + (c1**2) * qpe_theoretical_probs(4, p[1])
    assert float(np.max(np.abs(res.probs - expected))) < 1e-12
    assert qpe_circular_error(0.99, 0.01) == pytest.approx(0.02, abs=1e-15)


def test_qpe_validation_errors() -> None:
    bad_u = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=DTYPE_COMPLEX)
    ket0 = torch.tensor([1.0, 0.0], dtype=DTYPE_COMPLEX)
    with pytest.raises(ValueError, match="not unitary"):
        run_qpe(bad_u, ket0, t_qubits=2)

    u = phase_rotation_unitary(0.25)
    with pytest.raises(ValueError, match="normalized"):
        run_qpe(u, torch.tensor([2.0, 0.0], dtype=DTYPE_COMPLEX), t_qubits=2)


# ---------------------------------------------------------------------------
# Benchmark Formatting
# ---------------------------------------------------------------------------


def test_run_benchmark_markdown_format() -> None:
    md = run_benchmark()
    headings = [line for line in md.splitlines() if line.startswith("#")]
    assert len(headings) >= 4
    assert all(h.startswith("### ") for h in headings), f"unexpected heading level: {headings}"
    assert "CPU statevector simulations" in md
    assert "not** quantum hardware measurements" in md
    assert "Grover Amplitude Amplification" in md
    assert "Exact QFT & Inverse QFT Parity" in md
    assert "Quantum Phase Estimation" in md
    assert "4/pi^2" in md
