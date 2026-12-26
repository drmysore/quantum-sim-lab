"""Tests for barren-plateau scaling, variational compiling, and QCBM (CPU simulation)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from quantum_sim_lab.statevector_vqe import (
    DTYPE_COMPLEX,
    DTYPE_REAL,
    gate_cnot,
    gate_i,
    gate_x,
    pauli_expectation_state,
    zero_state,
)
from quantum_sim_lab.variational_compiling import (
    apply_barren_plateau_ansatz_batch,
    apply_hea_state,
    bars_and_stripes_bitstrings,
    bars_and_stripes_distribution,
    bell_state,
    bimodal_target_distribution,
    bitstring_kernel_matrix,
    compile_target_state,
    compile_unitary_hst,
    fit_exponential_decay,
    fit_polynomial_decay,
    ghz_state,
    global_zero_cost,
    hea_unitary_matrix,
    hilbert_schmidt_unitary_loss,
    kl_divergence,
    local_z_cost,
    measure_barren_plateau_point,
    mmd_loss_squared,
    overlap_loss,
    parameter_shift_grad_zero,
    run_barren_plateau_experiment,
    run_benchmark,
    state_fidelity,
    state_hilbert_schmidt_distance_sq,
    total_variation_distance,
    train_qcbm,
    uniform_distribution,
    w_state,
)


def test_barren_plateau_ansatz_is_normalized() -> None:
    gen = torch.Generator(device="cpu").manual_seed(0)
    n_qubits, depth, batch = 4, 3, 12
    angles = torch.rand((batch, depth + 1, n_qubits), generator=gen, dtype=DTYPE_REAL) * (2.0 * math.pi)
    axis_ids = torch.randint(0, 3, (batch, depth + 1, n_qubits), generator=gen, dtype=torch.int64)
    states = apply_barren_plateau_ansatz_batch(angles, axis_ids, n_qubits=n_qubits, depth=depth)
    norms = torch.linalg.vector_norm(states, dim=1)
    assert torch.allclose(norms, torch.ones(batch, dtype=DTYPE_REAL), atol=1e-12)


@pytest.mark.parametrize("cost_type", ["global", "local"])
def test_autograd_matches_parameter_shift_rule(cost_type: str) -> None:
    gen = torch.Generator(device="cpu").manual_seed(123)
    n_qubits, depth, batch = 4, 3, 8
    raw = torch.rand((batch, depth + 1, n_qubits), generator=gen, dtype=DTYPE_REAL) * (2.0 * math.pi)
    axis_ids = torch.randint(0, 3, (batch, depth + 1, n_qubits), generator=gen, dtype=torch.int64)
    angles = raw.detach().clone().requires_grad_(True)

    states = apply_barren_plateau_ansatz_batch(angles, axis_ids, n_qubits=n_qubits, depth=depth)
    costs = global_zero_cost(states) if cost_type == "global" else local_z_cost(states, n_qubits)
    costs.sum().backward()
    assert angles.grad is not None
    grad_auto = angles.grad[:, 0, 0].detach()

    grad_ps = parameter_shift_grad_zero(raw, axis_ids, n_qubits=n_qubits, depth=depth, cost_type=cost_type)
    assert torch.allclose(grad_auto, grad_ps, atol=1e-12)


def test_global_and_local_costs_match_definitions() -> None:
    n_qubits = 3
    z0 = zero_state(n_qubits)
    assert math.isclose(float(global_zero_cost(z0).item()), 0.0, abs_tol=1e-14)
    assert math.isclose(float(local_z_cost(z0, n_qubits).item()), 0.0, abs_tol=1e-14)

    all_one = torch.zeros(1 << n_qubits, dtype=DTYPE_COMPLEX)
    all_one[-1] = 1.0
    assert math.isclose(float(global_zero_cost(all_one).item()), 1.0, abs_tol=1e-14)
    assert math.isclose(float(local_z_cost(all_one, n_qubits).item()), 2.0, abs_tol=1e-14)

    # Cross-check local_z_cost against statevector_vqe.pauli_expectation_state
    w3 = w_state(n_qubits)
    expected_z = 0.0
    for q in range(n_qubits):
        pstr = "".join("Z" if i == q else "I" for i in range(n_qubits))
        expected_z += float(pauli_expectation_state(w3, pstr, n_qubits).item())
    expected_local = 1.0 - expected_z / n_qubits
    assert math.isclose(float(local_z_cost(w3, n_qubits).item()), expected_local, abs_tol=1e-13)
    assert math.isclose(float(local_z_cost(w3.unsqueeze(0), n_qubits).item()), expected_local, abs_tol=1e-13)


def test_decay_fit_helpers_exact_recovery() -> None:
    ns = [2, 4, 6, 8]
    exp_vars = [0.5 * (0.5**n) for n in ns]
    slope, intercept, base, r2 = fit_exponential_decay(ns, exp_vars)
    assert math.isclose(slope, math.log(0.5), abs_tol=1e-12)
    assert math.isclose(intercept, math.log(0.5), abs_tol=1e-12)
    assert math.isclose(base, 0.5, abs_tol=1e-12)
    assert math.isclose(r2, 1.0, abs_tol=1e-12)

    poly_vars = [3.0 * (n**-2.0) for n in ns]
    exponent, p_intercept, p_r2 = fit_polynomial_decay(ns, poly_vars)
    assert math.isclose(exponent, -2.0, abs_tol=1e-12)
    assert math.isclose(p_intercept, math.log(3.0), abs_tol=1e-12)
    assert math.isclose(p_r2, 1.0, abs_tol=1e-12)


def test_barren_plateau_shallow_vs_deep_physics() -> None:
    results = run_barren_plateau_experiment(
        qubit_counts=(2, 4, 6, 8),
        depths=(1, 10),
        n_samples=192,
        seed=99,
    )
    by_key = {(r.depth, r.cost_type): r for r in results}

    g1 = by_key[(1, "global")]
    l1 = by_key[(1, "local")]
    g10 = by_key[(10, "global")]
    l10 = by_key[(10, "local")]

    # Shallow: local cost avoids the severe exponential decay of global cost
    assert l1.exp_slope > g1.exp_slope
    assert g1.exp_slope < -0.55
    assert l1.points[-1].grad_var > 5.0 * g1.points[-1].grad_var

    # Deep: both global and local gradients decay exponentially
    assert g10.exp_slope < -0.45
    assert l10.exp_slope < -0.35

    # Zero-mean gradient sanity check
    for pt in (*g1.points, *l1.points, *g10.points, *l10.points):
        assert abs(pt.grad_mean) < 0.2


def test_target_states_and_hilbert_schmidt_identities() -> None:
    bell = bell_state()
    ghz3 = ghz_state(3)
    w3 = w_state(3)

    assert math.isclose(float(torch.linalg.vector_norm(bell).item()), 1.0, abs_tol=1e-14)
    assert math.isclose(float(torch.linalg.vector_norm(ghz3).item()), 1.0, abs_tol=1e-14)
    assert math.isclose(float(torch.linalg.vector_norm(w3).item()), 1.0, abs_tol=1e-14)
    # Big-endian W_3 support: |001>=1, |010>=2, |100>=4
    for idx in (1, 2, 4):
        assert math.isclose(float(abs(w3[idx].item()) ** 2), 1.0 / 3.0, abs_tol=1e-14)
    assert math.isclose(float(abs(ghz3[0].item()) ** 2), 0.5, abs_tol=1e-14)
    assert math.isclose(float(abs(ghz3[7].item()) ** 2), 0.5, abs_tol=1e-14)

    # Pure-state HS distance matches direct density-matrix Tr[(rho - sigma)^2]
    gen = torch.Generator(device="cpu").manual_seed(5)
    params = torch.rand(12, generator=gen, dtype=DTYPE_REAL)
    psi = apply_hea_state(params, n_qubits=3, depth=1, use_rz=True)
    rho = torch.outer(psi, psi.conj())
    sigma = torch.outer(w3, w3.conj())
    diff = rho - sigma
    direct_hs_sq = float(torch.trace(diff @ diff).real.item())
    formula_hs_sq = float(state_hilbert_schmidt_distance_sq(psi, w3).item())
    assert math.isclose(formula_hs_sq, direct_hs_sq, abs_tol=1e-13)
    assert math.isclose(float(state_fidelity(w3, w3).item()), 1.0, abs_tol=1e-14)
    assert math.isclose(float(overlap_loss(w3, w3).item()), 0.0, abs_tol=1e-14)

    # Unitary HST loss identities
    cnot = gate_cnot()
    assert math.isclose(float(hilbert_schmidt_unitary_loss(cnot, cnot).item()), 0.0, abs_tol=1e-14)
    phased = cnot * torch.exp(torch.tensor(1.23j, dtype=DTYPE_COMPLEX))
    assert math.isclose(float(hilbert_schmidt_unitary_loss(phased, cnot).item()), 0.0, abs_tol=1e-14)
    assert math.isclose(float(hilbert_schmidt_unitary_loss(gate_x(), gate_i()).item()), 1.0, abs_tol=1e-14)


def test_variational_state_and_unitary_compiling() -> None:
    res_bell = compile_target_state(bell_state(), 2, depth=1, target_name="Bell", seed=7, n_restarts=2)
    res_ghz3 = compile_target_state(ghz_state(3), 3, depth=1, target_name="GHZ3", seed=7, n_restarts=2)
    res_w3 = compile_target_state(w_state(3), 3, depth=2, target_name="W3", seed=7, n_restarts=3)

    for res in (res_bell, res_ghz3, res_w3):
        assert res.fidelity > 0.99999
        assert math.isclose(res.hs_distance_sq, 2.0 * res.overlap_loss, abs_tol=1e-12)
        assert len(res.history_loss) >= 1

    # Verify HEA unitary matrix is unitary and CNOT compiles accurately
    u_res = compile_unitary_hst(gate_cnot(), 2, depth=1, target_name="CNOT", seed=7, n_restarts=3)
    assert u_res.hst_loss < 1e-8
    assert u_res.avg_gate_fidelity > 0.99999
    u_mat = hea_unitary_matrix(torch.tensor(u_res.params, dtype=DTYPE_REAL), 2, depth=1)
    assert torch.allclose(u_mat.conj().T @ u_mat, torch.eye(4, dtype=DTYPE_COMPLEX), atol=1e-12)


def test_qcbm_distributions_kernel_and_metrics() -> None:
    bimod = bimodal_target_distribution(n_qubits=4, centers=(3.0, 12.0), sigma=1.25)
    assert math.isclose(float(bimod.sum().item()), 1.0, abs_tol=1e-14)
    assert bool((bimod >= 0.0).all())
    # Distinct local maxima at 3 and 12 with lower valley at 7/8
    assert bimod[3] > bimod[7] and bimod[12] > bimod[8]

    bas_idx = bars_and_stripes_bitstrings(2, 2)
    assert bas_idx == [0, 3, 5, 10, 12, 15]
    bas = bars_and_stripes_distribution(2, 2)
    assert math.isclose(float(bas.sum().item()), 1.0, abs_tol=1e-14)
    assert int((bas > 0.0).sum().item()) == 6
    assert torch.allclose(bas[bas_idx], torch.full((6,), 1.0 / 6.0, dtype=DTYPE_REAL), atol=1e-14)

    for metric in ("hamming", "integer"):
        k = bitstring_kernel_matrix(4, bandwidths=(0.5, 1.0, 2.0), metric=metric)
        assert torch.allclose(k, k.T, atol=1e-14)
        assert torch.allclose(torch.diag(k), torch.ones(16, dtype=DTYPE_REAL), atol=1e-14)
        evals = torch.linalg.eigvalsh(k)
        assert float(evals.min().item()) >= -1e-12
        assert math.isclose(float(mmd_loss_squared(bas, bas, k).item()), 0.0, abs_tol=1e-14)
        assert float(mmd_loss_squared(bimod, bas, k).item()) > 0.0

    unif = uniform_distribution(4)
    assert math.isclose(total_variation_distance(bas, bas), 0.0, abs_tol=1e-14)
    assert math.isclose(total_variation_distance(bas, unif), 10.0 / 16.0, abs_tol=1e-14)
    assert math.isclose(kl_divergence(bas, bas), 0.0, abs_tol=1e-14)
    assert math.isclose(kl_divergence(bas, unif), math.log(16.0 / 6.0), abs_tol=1e-14)


def test_qcbm_beats_uniform_baseline() -> None:
    res_bimod = train_qcbm(
        bimodal_target_distribution(4, centers=(3.0, 12.0), sigma=1.25),
        n_qubits=4,
        depth=3,
        target_name="Bimodal",
        bandwidths=(0.5, 1.0, 2.0, 4.0),
        metric="integer",
        seed=7,
        max_iter=150,
        n_restarts=2,
    )
    assert math.isclose(float(np.sum(res_bimod.model_probs)), 1.0, abs_tol=1e-12)
    assert res_bimod.mmd_sq < res_bimod.uniform_mmd_sq * 0.05
    assert res_bimod.tv_distance < res_bimod.uniform_tv_distance * 0.3
    assert res_bimod.kl_divergence < res_bimod.uniform_kl_divergence * 0.3

    res_bas = train_qcbm(
        bars_and_stripes_distribution(2, 2),
        n_qubits=4,
        depth=3,
        target_name="BAS2x2",
        bandwidths=(0.25, 0.5, 1.0, 2.0),
        metric="hamming",
        seed=7,
        max_iter=150,
        n_restarts=2,
    )
    assert math.isclose(float(np.sum(res_bas.model_probs)), 1.0, abs_tol=1e-12)
    assert res_bas.mmd_sq < res_bas.uniform_mmd_sq * 0.05
    assert res_bas.tv_distance < res_bas.uniform_tv_distance * 0.25
    assert res_bas.kl_divergence < res_bas.uniform_kl_divergence * 0.25


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        measure_barren_plateau_point(2, 1, cost_type="invalid")
    with pytest.raises(ValueError):
        fit_exponential_decay([2, 4], [0.1, 0.0])
    with pytest.raises(ValueError):
        bitstring_kernel_matrix(2, metric="cosine")
    with pytest.raises(ValueError):
        ghz_state(1)
    with pytest.raises(ValueError):
        w_state(1)


def test_run_benchmark_markdown_contract() -> None:
    md = run_benchmark()
    headings = [line for line in md.splitlines() if line.startswith("#")]
    assert len(headings) >= 4
    assert all(h.startswith("### ") for h in headings)
    assert "CPU statevector simulation" in md
    assert "Barren-Plateau" in md
    assert "QCBM" in md
