"""Tests for 1D MPS simulator and QEM suite (ZNE + PEC)."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
import torch

from quantum_sim_lab.mps_qem import (
    CNOT_GATE,
    H_GATE,
    MPS,
    DensityMatrix,
    GateOp,
    build_brickwork_circuit,
    build_ghz_circuit,
    build_mitigation_test_circuit,
    build_pauli_observable,
    configure_single_thread,
    dense_entanglement_entropy,
    dense_expectation_pauli,
    depolarizing_inverse_qpd,
    effective_noise_scale,
    exact_pec_expectation,
    extrapolate_exponential,
    extrapolate_linear,
    extrapolate_richardson,
    fold_circuit_global,
    fold_circuit_local,
    pec_overhead,
    run_benchmark,
    run_zne,
    rx_gate,
    ry_gate,
    rz_gate,
    sample_pec_expectation,
    simulate_dense,
    simulate_noisy_expectation,
    verify_depolarizing_inverse,
)


configure_single_thread()


# ---------------------------------------------------------------------------
# MPS canonicalization, parity, entanglement, truncation, scaling
# ---------------------------------------------------------------------------

def test_mps_canonicalization_isometries_and_invariance() -> None:
    ops = build_brickwork_circuit(n_qubits=6, depth=4, seed=11)
    mps = MPS(6, max_bond_dim=16)
    mps.apply_circuit(ops)
    ref_psi = mps.to_statevector()

    for center in (0, 2, 5, 1, 4):
        mps.canonicalize(center)
        assert mps.orthogonality_center == center
        for i in range(center):
            assert mps.left_isometry_error(i) < 1e-12
        for i in range(center + 1, 6):
            assert mps.right_isometry_error(i) < 1e-12
        assert abs(mps.norm() - 1.0) < 1e-12
        psi = mps.to_statevector()
        assert torch.max(torch.abs(psi - ref_psi)).item() < 1e-12

    # Force uncanonicalized path (_center = None).
    mps._center = None
    mps.canonicalize(3)
    for i in range(3):
        assert mps.left_isometry_error(i) < 1e-12
    for i in range(4, 6):
        assert mps.right_isometry_error(i) < 1e-12
    assert torch.max(torch.abs(mps.to_statevector() - ref_psi)).item() < 1e-12


@pytest.mark.parametrize("n_qubits", [2, 6, 10])
def test_mps_ghz_parity_up_to_n10(n_qubits: int) -> None:
    ops = build_ghz_circuit(n_qubits)
    psi_dense = simulate_dense(n_qubits, ops)
    mps = MPS(n_qubits, max_bond_dim=2)
    mps.apply_circuit(ops)

    assert mps.max_current_bond_dim == 2
    assert mps.discarded_weight == 0.0
    psi_mps = mps.to_statevector()
    ov = torch.vdot(psi_dense, psi_mps)
    assert abs(ov) ** 2 == pytest.approx(1.0, abs=1e-12)
    phase = ov / abs(ov)
    assert torch.max(torch.abs(psi_mps - phase * psi_dense)).item() < 1e-12

    for bond in range(n_qubits - 1):
        assert mps.entanglement_entropy(bond, base=2.0) == pytest.approx(1.0, abs=1e-12)
    assert mps.expectation_z(0) == pytest.approx(0.0, abs=1e-12)
    assert mps.expectation_zz(0, n_qubits - 1) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("n_qubits,depth,chi", [(4, 4, 4), (6, 4, 8), (8, 4, 16), (10, 3, 32)])
def test_mps_brickwork_parity_with_dense(n_qubits: int, depth: int, chi: int) -> None:
    ops = build_brickwork_circuit(n_qubits=n_qubits, depth=depth, seed=30 + n_qubits)
    psi_dense = simulate_dense(n_qubits, ops)
    mps = MPS(n_qubits, max_bond_dim=chi)
    mps.apply_circuit(ops)
    psi_mps = mps.to_statevector()

    ov = torch.vdot(psi_dense, psi_mps)
    assert float((abs(ov) ** 2).item()) == pytest.approx(1.0, abs=1e-12)
    phase = ov / abs(ov)
    assert float(torch.max(torch.abs(psi_mps - phase * psi_dense)).item()) < 1e-11

    for bond in (0, n_qubits // 2 - 1, n_qubits - 2):
        s_mps = mps.entanglement_entropy(bond, base=2.0)
        s_dense = dense_entanglement_entropy(psi_dense, n_qubits, bond, base=2.0)
        assert s_mps == pytest.approx(s_dense, abs=1e-11)

    for q in (0, n_qubits // 2, n_qubits - 1):
        assert mps.expectation_z(q) == pytest.approx(
            dense_expectation_pauli(psi_dense, n_qubits, {q: "Z"}), abs=1e-11
        )
    assert mps.expectation_zz(0, n_qubits - 1) == pytest.approx(
        dense_expectation_pauli(psi_dense, n_qubits, {0: "Z", n_qubits - 1: "Z"}), abs=1e-11
    )
    assert mps.expectation_pauli_string({0: "X", 1: "Y", n_qubits - 1: "Z"}) == pytest.approx(
        dense_expectation_pauli(psi_dense, n_qubits, {0: "X", 1: "Y", n_qubits - 1: "Z"}), abs=1e-11
    )


def test_mps_from_statevector_and_fidelity() -> None:
    ops = build_brickwork_circuit(n_qubits=6, depth=4, seed=55)
    psi_dense = simulate_dense(6, ops)
    mps_from_vec = MPS.from_statevector(psi_dense, max_bond_dim=8)
    mps_from_circ = MPS(6, max_bond_dim=8)
    mps_from_circ.apply_circuit(ops)
    assert mps_from_vec.fidelity(mps_from_circ) == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="Refusing dense contraction"):
        MPS(17, max_bond_dim=2).to_statevector(max_qubits=16)


def test_mps_single_step_svd_truncation_exact_error() -> None:
    # Build a 6-qubit state with exact bond dim up to 8, then apply one gate truncating to chi=2.
    ops = build_brickwork_circuit(n_qubits=6, depth=5, seed=77)
    mps_exact = MPS(6, max_bond_dim=16)
    mps_exact.apply_circuit(ops)
    mps_trunc = mps_exact.clone()

    gate = build_brickwork_circuit(2, depth=1, seed=99)[0].matrix
    mps_exact.apply_two_qubit_gate(gate, 2, max_bond_dim=16)
    trunc_err = mps_trunc.apply_two_qubit_gate(gate, 2, max_bond_dim=2, renormalize=True)

    assert trunc_err > 0.0
    assert mps_trunc.bond_dims[2] == 2
    assert mps_trunc.norm() == pytest.approx(1.0, abs=1e-12)
    # Single-step optimal SVD truncation satisfies |<psi|psi_trunc>|^2 == 1 - discarded_weight exactly.
    assert mps_exact.fidelity(mps_trunc) == pytest.approx(1.0 - trunc_err, abs=1e-11)


def test_mps_truncation_monotonic_with_bond_dim() -> None:
    ops = build_brickwork_circuit(n_qubits=8, depth=6, seed=88)
    exact = MPS(8, max_bond_dim=16)
    exact.apply_circuit(ops)

    fidelities = []
    discards = []
    for chi in (2, 4, 8, 16):
        m = MPS(8, max_bond_dim=chi)
        m.apply_circuit(ops)
        assert m.max_current_bond_dim <= chi
        fidelities.append(exact.fidelity(m))
        discards.append(m.discarded_weight)

    assert fidelities[-1] == pytest.approx(1.0, abs=1e-12)
    assert all(fidelities[i] <= fidelities[i + 1] + 1e-12 for i in range(len(fidelities) - 1))
    assert all(discards[i] >= discards[i + 1] - 1e-12 for i in range(len(discards) - 1))


def test_mps_scaling_n24_ghz_and_bounded_brickwork() -> None:
    ghz = MPS(24, max_bond_dim=2)
    ghz.apply_circuit(build_ghz_circuit(24))
    assert ghz.max_current_bond_dim == 2
    assert ghz.total_parameters < 200
    assert ghz.discarded_weight == 0.0
    assert ghz.entanglement_entropy(11, base=2.0) == pytest.approx(1.0, abs=1e-12)
    assert ghz.expectation_zz(0, 23) == pytest.approx(1.0, abs=1e-12)

    bw = MPS(16, max_bond_dim=8)
    bw.apply_circuit(build_brickwork_circuit(16, depth=4, seed=42))
    assert bw.max_current_bond_dim <= 8
    assert bw.entanglement_entropy(7, base=2.0) > 1.0
    assert bw.norm() == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Density matrix & depolarizing channel
# ---------------------------------------------------------------------------

def test_density_matrix_matches_dense_and_depolarizing_formula() -> None:
    ops = build_mitigation_test_circuit(n_qubits=3, n_entangling_layers=2, seed=5)
    psi = simulate_dense(3, ops)
    obs = build_pauli_observable(3, {0: "Z", 2: "X"})
    ideal_psi = float(torch.vdot(psi, obs @ psi).real.item())
    ideal_dm = simulate_noisy_expectation(3, ops, obs, p_1q=0.0, p_2q=0.0)
    assert ideal_dm == pytest.approx(ideal_psi, abs=1e-12)

    # Verify E_p(rho) == (1 - p) rho + p * (I_S / d_S) x Tr_S(rho) for 1q and 2q subsystems.
    rng = np.random.default_rng(12)
    a = rng.standard_normal((8, 8)) + 1.0j * rng.standard_normal((8, 8))
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)

    p = 0.23
    dm1 = DensityMatrix(3, rho)
    dm1.apply_depolarizing((1,), p)
    assert dm1.trace() == pytest.approx(1.0, abs=1e-12)
    assert dm1.purity() < DensityMatrix(3, rho).purity()
    # Partial trace over qubit 1 (r6 axes: q0k, q1k, q2k, q0b, q1b, q2b).
    r6 = rho.reshape(2, 2, 2, 2, 2, 2)
    tr1 = np.einsum("akbikj->abij", r6)
    id_part = np.einsum("abij,xy->axbiyj", tr1, 0.5 * np.eye(2)).reshape(8, 8)
    expected1 = (1.0 - p) * rho + p * id_part
    assert np.linalg.norm(dm1.data - expected1) < 1e-13

    dm2 = DensityMatrix(3, rho)
    dm2.apply_depolarizing((0, 2), p)
    # Explicit partial trace over qubits 0 and 2: sum over a==d and c==f in rho[a,b,c,d,e,f].
    tr_q1 = np.einsum("abcaec->be", r6)
    expected_id2 = np.zeros((2, 2, 2, 2, 2, 2), dtype=np.complex128)
    for a_i in range(2):
        for c_i in range(2):
            expected_id2[a_i, :, c_i, a_i, :, c_i] = 0.25 * tr_q1
    expected2 = (1.0 - p) * rho + p * expected_id2.reshape(8, 8)
    assert np.linalg.norm(dm2.data - expected2) < 1e-13


# ---------------------------------------------------------------------------
# ZNE unitary folding & extrapolation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scale", [1.0, 2.0, 3.0, 5.0])
def test_zne_folding_preserves_noiseless_expectation(scale: float) -> None:
    ops = build_mitigation_test_circuit(n_qubits=2, n_entangling_layers=2, seed=9)
    obs = build_pauli_observable(2, {0: "Z", 1: "Z"})
    ideal = simulate_noisy_expectation(2, ops, obs, p_1q=0.0, p_2q=0.0)

    fg = fold_circuit_global(ops, scale)
    fl = fold_circuit_local(ops, scale, seed=3)
    assert simulate_noisy_expectation(2, fg, obs, 0.0, 0.0) == pytest.approx(ideal, abs=1e-12)
    assert simulate_noisy_expectation(2, fl, obs, 0.0, 0.0) == pytest.approx(ideal, abs=1e-12)
    assert effective_noise_scale(ops, fg) == pytest.approx(scale, abs=0.25)
    assert effective_noise_scale(ops, fl) == pytest.approx(scale, abs=0.25)


def test_zne_local_folding_matches_exact_depolarizing_scaling() -> None:
    ops = [GateOp("H", H_GATE, (0,)), GateOp("CNOT", CNOT_GATE, (0, 1))]
    obs = build_pauli_observable(2, {0: "Z", 1: "Z"})
    p = 0.05
    for lam in (1, 3, 5):
        folded = fold_circuit_local(ops, float(lam))
        e_folded = simulate_noisy_expectation(2, folded, obs, p_1q=p, p_2q=p)
        p_eff = 1.0 - ((1.0 - p) ** lam)
        e_scaled = simulate_noisy_expectation(2, ops, obs, p_1q=p_eff, p_2q=p_eff)
        assert e_folded == pytest.approx(e_scaled, abs=1e-12)


def test_zne_extrapolators_accuracy_and_variance_amp() -> None:
    scales = [1.0, 3.0, 5.0]
    lin_vals = [0.8 - 0.1 * s for s in scales]
    r_lin = extrapolate_linear(scales, lin_vals)
    assert r_lin.value == pytest.approx(0.8, abs=1e-12)
    assert sum(r_lin.weights) == pytest.approx(1.0, abs=1e-12)

    poly2_vals = [0.9 - 0.15 * s + 0.01 * (s ** 2) for s in scales]
    r_rich = extrapolate_richardson(scales, poly2_vals)
    assert r_rich.value == pytest.approx(0.9, abs=1e-12)
    assert sum(r_rich.weights) == pytest.approx(1.0, abs=1e-12)
    assert r_rich.variance_amplification > r_lin.variance_amplification

    exp_vals = [0.85 * math.exp(-0.2 * s) for s in scales]
    r_exp = extrapolate_exponential(scales, exp_vals)
    assert r_exp.value == pytest.approx(0.85, abs=1e-12)

    off_vals = [0.25 + 0.65 * math.exp(-0.35 * s) for s in scales]
    r_off = extrapolate_exponential(scales, off_vals, allow_offset=True)
    assert r_off.value == pytest.approx(0.90, abs=1e-3)


def test_zne_reduces_bias_on_noisy_circuit() -> None:
    ops = build_mitigation_test_circuit(n_qubits=2, n_entangling_layers=3, seed=7)
    obs = build_pauli_observable(2, {0: "Z", 1: "Z"})
    p_1q, p_2q = 0.015, 0.045
    ideal = simulate_noisy_expectation(2, ops, obs, 0.0, 0.0)
    unmit = simulate_noisy_expectation(2, ops, obs, p_1q, p_2q)

    for method in ("linear", "richardson", "exponential"):
        res = run_zne(2, ops, obs, p_1q, p_2q, scale_factors=(1.0, 3.0, 5.0), folding="local", method=method)
        assert abs(res.value - ideal) < abs(unmit - ideal)
        assert res.variance_amplification > 1.0


# ---------------------------------------------------------------------------
# PEC exact inverse, overhead, and Monte Carlo variance amplification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_q,p", [(1, 0.02), (1, 0.25), (2, 0.04), (2, 0.15)])
def test_depolarizing_inverse_qpd_exact(n_q: int, p: float) -> None:
    qpd = depolarizing_inverse_qpd(n_q, p)
    d_sq = float(4 ** n_q)
    expected_gamma = (1.0 + (1.0 - 2.0 / d_sq) * p) / (1.0 - p)
    assert sum(qpd.coeffs.values()) == pytest.approx(1.0, abs=1e-13)
    assert sum(qpd.probs.values()) == pytest.approx(1.0, abs=1e-13)
    assert qpd.gamma == pytest.approx(expected_gamma, abs=1e-13)
    assert verify_depolarizing_inverse(n_q, p, seed=4) < 1e-12


def test_exact_pec_recovers_ideal_expectation() -> None:
    ops = build_mitigation_test_circuit(n_qubits=2, n_entangling_layers=3, seed=7)
    obs = build_pauli_observable(2, {0: "Z", 1: "Z"})
    p_1q, p_2q = 0.02, 0.06
    ideal = simulate_noisy_expectation(2, ops, obs, 0.0, 0.0)
    unmit = simulate_noisy_expectation(2, ops, obs, p_1q, p_2q)
    pec = exact_pec_expectation(2, ops, obs, p_1q, p_2q)
    assert abs(unmit - ideal) > 0.05
    assert pec == pytest.approx(ideal, abs=1e-12)


def test_pec_monte_carlo_unbiased_and_variance_matches_gamma_squared() -> None:
    # Compact circuit so Gamma^2 is moderate and Monte Carlo checks converge tightly.
    ops = [
        GateOp("RY0", ry_gate(0.6), (0,)),
        GateOp("RX1", rx_gate(0.4), (1,)),
        GateOp("CNOT", CNOT_GATE, (0, 1)),
        GateOp("RZ0", rz_gate(0.5), (0,)),
    ]
    obs = build_pauli_observable(2, {0: "Z", 1: "Z"})
    p_1q, p_2q = 0.04, 0.08
    ideal = simulate_noisy_expectation(2, ops, obs, 0.0, 0.0)
    ovh = pec_overhead(3, 1, p_1q, p_2q)

    n_shots = 2000
    n_trials = 120
    rng = np.random.default_rng(123)
    pec_cache: dict[tuple[int, ...], float] = {}
    estimates = [
        sample_pec_expectation(
            2, ops, obs, p_1q, p_2q, n_shots=n_shots, rng=rng, ideal_expectation=ideal, exp_cache=pec_cache
        ).estimate
        for _ in range(n_trials)
    ]
    mean_est = float(np.mean(estimates))
    emp_var = float(np.var(estimates, ddof=1))
    theo_var = (ovh["variance_factor"] - ideal ** 2) / n_shots
    se_of_mean = math.sqrt(theo_var / n_trials)

    assert abs(mean_est - ideal) < 4.0 * se_of_mean
    # Chi-squared 1-sigma band on variance for 119 dof is ~13%; use generous 35% band for deterministic CI.
    assert emp_var == pytest.approx(theo_var, rel=0.35)


def test_pec_overhead_exponential_scaling() -> None:
    o1 = pec_overhead(4, 2, 0.01, 0.05)
    o2 = pec_overhead(8, 4, 0.01, 0.05)
    assert o2["total_gamma"] == pytest.approx(o1["total_gamma"] ** 2, rel=1e-12)
    assert o2["variance_factor"] == pytest.approx(o1["variance_factor"] ** 2, rel=1e-12)


def test_run_benchmark_format_and_honesty() -> None:
    report = run_benchmark()
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 4
    assert all(h.startswith("### ") for h in headings)
    assert not any(re.match(r"^#{1,2}\s", line) for line in report.splitlines())
    lower = report.lower()
    assert "cpu" in lower
    assert "not physical quantum hardware" in lower
