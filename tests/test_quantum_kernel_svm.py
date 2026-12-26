"""Unit and integration tests for quantum_kernel_svm (CPU PyTorch + NumPy)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from quantum_sim_lab.quantum_kernel_svm import (
    accuracy_score,
    centered_kernel_target_alignment,
    encode_zz_feature_map,
    encode_zz_feature_map_batch,
    entanglement_edges,
    evaluate_kernels_on_dataset,
    fit_dual_svm,
    haar_fidelity_moments,
    kernel_target_alignment,
    linear_kernel_matrix,
    make_concentric_circles_dataset,
    make_quantum_adhoc_dataset,
    make_xor_dataset,
    measure_kernel_concentration,
    quantum_fidelity_kernel,
    rbf_kernel_matrix,
    run_benchmark,
    validate_kernel_matrix,
    zz_feature_map_statevector_gatelevel,
    zz_kernel_matrix,
)


def test_entanglement_edges_and_validation() -> None:
    assert entanglement_edges(2, "full") == [(0, 1)]
    assert entanglement_edges(3, "full") == [(0, 1), (0, 2), (1, 2)]
    assert entanglement_edges(4, "linear") == [(0, 1), (1, 2), (2, 3)]
    assert entanglement_edges(4, "circular") == [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert entanglement_edges(2, "circular") == [(0, 1)]
    assert entanglement_edges(1, "full") == []

    with pytest.raises(ValueError):
        entanglement_edges(0, "full")
    with pytest.raises(ValueError):
        entanglement_edges(3, "star")
    with pytest.raises(ValueError):
        encode_zz_feature_map(np.array([0.1, 0.2]), reps=0)
    with pytest.raises(ValueError):
        encode_zz_feature_map_batch(np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        zz_feature_map_statevector_gatelevel(np.array([[0.1, 0.2]]))


@pytest.mark.parametrize("n_qubits", [2, 3, 4])
@pytest.mark.parametrize("entanglement", ["full", "linear", "circular"])
@pytest.mark.parametrize("reps", [1, 2])
def test_zz_encoder_matches_gatelevel_simulator(
    n_qubits: int, entanglement: str, reps: int
) -> None:
    rng = np.random.default_rng(100 + n_qubits * 10 + reps)
    x_batch = rng.uniform(0.0, 2.0 * math.pi, size=(4, n_qubits))
    alpha = 1.0 if reps == 2 else 1.5

    fast_batch = encode_zz_feature_map_batch(
        x_batch, reps=reps, entanglement=entanglement, alpha=alpha
    )
    assert fast_batch.shape == (4, 1 << n_qubits)

    for idx in range(x_batch.shape[0]):
        fast_one = encode_zz_feature_map(
            x_batch[idx], reps=reps, entanglement=entanglement, alpha=alpha
        )
        ref = zz_feature_map_statevector_gatelevel(
            x_batch[idx], reps=reps, entanglement=entanglement, alpha=alpha
        )
        assert abs(float(torch.linalg.vector_norm(fast_one).item()) - 1.0) < 1e-12
        assert torch.allclose(fast_batch[idx], ref, atol=1e-12)
        assert torch.allclose(fast_one, ref, atol=1e-12)


def test_kernel_properties_psd_symmetry_unit_diagonal() -> None:
    rng = np.random.default_rng(21)
    x_a = rng.uniform(0.0, 2.0 * math.pi, size=(12, 3))
    x_b = rng.uniform(0.0, 2.0 * math.pi, size=(5, 3))

    k_zz = zz_kernel_matrix(x_a, reps=2, entanglement="full")
    diag_zz = validate_kernel_matrix(k_zz, atol=1e-11, check_unit_diagonal=True)
    assert diag_zz.is_valid
    assert diag_zz.max_symmetry_error < 1e-12
    assert diag_zz.unit_diagonal_error < 1e-12
    assert diag_zz.min_eigenvalue >= -1e-12
    assert np.all(k_zz >= -1e-15) and np.all(k_zz <= 1.0 + 1e-12)

    k_ab = zz_kernel_matrix(x_a, x_b, reps=2, entanglement="full")
    k_ba = zz_kernel_matrix(x_b, x_a, reps=2, entanglement="full")
    assert np.allclose(k_ab, k_ba.T, atol=1e-12)

    k_rbf = rbf_kernel_matrix(x_a, gamma=0.4)
    diag_rbf = validate_kernel_matrix(k_rbf, atol=1e-11, check_unit_diagonal=True)
    assert diag_rbf.is_valid

    k_lin = linear_kernel_matrix(x_a)
    diag_lin = validate_kernel_matrix(k_lin, atol=1e-11, check_unit_diagonal=False)
    assert diag_lin.is_valid

    # Explicitly verify validator catches asymmetric and indefinite matrices.
    k_asym = k_zz.copy()
    k_asym[0, 1] += 0.25
    assert not validate_kernel_matrix(k_asym).is_symmetric

    k_indef = np.array([[1.0, 2.0], [2.0, 1.0]])
    diag_indef = validate_kernel_matrix(k_indef)
    assert not diag_indef.is_psd
    assert diag_indef.min_eigenvalue < -0.9

    # Cross-kernel shape validation
    states = encode_zz_feature_map_batch(x_a, reps=1)
    assert np.allclose(quantum_fidelity_kernel(states), zz_kernel_matrix(x_a, reps=1), atol=1e-12)
    with pytest.raises(ValueError):
        rbf_kernel_matrix(x_a, gamma=-0.5)


def test_kernel_target_alignment_exact_cases() -> None:
    y = np.array([1.0, 1.0, -1.0, -1.0])
    m = len(y)
    k_ideal = np.outer(y, y)
    assert abs(kernel_target_alignment(k_ideal, y) - 1.0) < 1e-12
    assert abs(centered_kernel_target_alignment(k_ideal, y) - 1.0) < 1e-12
    assert abs(kernel_target_alignment(-k_ideal, y) - (-1.0)) < 1e-12

    k_eye = np.eye(m)
    assert abs(kernel_target_alignment(k_eye, y) - (1.0 / math.sqrt(m))) < 1e-12
    assert abs(centered_kernel_target_alignment(k_eye, y) - (1.0 / math.sqrt(m - 1))) < 1e-12

    k_const = np.ones((m, m))
    assert abs(kernel_target_alignment(k_const, y)) < 1e-12
    assert abs(centered_kernel_target_alignment(k_const, y)) < 1e-12

    # Imbalanced labels: uncentered KTA of constant matrix is nonzero, centered is 0.
    y_imb = np.array([1.0, 1.0, 1.0, -1.0])
    assert kernel_target_alignment(k_const, y_imb) > 0.2
    assert abs(centered_kernel_target_alignment(k_const, y_imb)) < 1e-12

    with pytest.raises(ValueError):
        kernel_target_alignment(k_eye, np.array([0.0, 1.0, 0.0, 1.0]))
    with pytest.raises(ValueError):
        kernel_target_alignment(k_eye, np.array([1.0, -1.0]))


def test_dual_svm_strong_duality_and_kkt_conditions() -> None:
    # Linearly separable dataset: check exact primal-dual agreement.
    rng = np.random.default_rng(5)
    x_pos = rng.normal(loc=[2.2, 2.2], scale=0.45, size=(20, 2))
    x_neg = rng.normal(loc=[-2.2, -2.2], scale=0.45, size=(20, 2))
    x = np.vstack([x_pos, x_neg])
    y = np.concatenate([np.ones(20), -np.ones(20)])
    k_lin = linear_kernel_matrix(x)

    c_val = 2.0
    model = fit_dual_svm(k_lin, y, c=c_val, tol=1e-8)
    assert model.converged
    assert model.equality_error < 1e-10
    assert model.kkt_violation <= 1e-7
    assert np.all(model.alphas >= -1e-12) and np.all(model.alphas <= c_val + 1e-12)
    assert accuracy_score(y, model.predict(k_lin)) == 1.0

    w = (model.alphas * y) @ x
    margins = y * (x @ w + model.bias)
    primal_obj = 0.5 * float(np.dot(w, w)) + c_val * float(np.sum(np.maximum(0.0, 1.0 - margins)))
    assert abs(primal_obj - model.dual_objective) < 1e-5

    # Overlapping noisy dataset: active box constraints (alpha == C) and strong duality.
    x_pos_n = rng.normal(loc=[0.6, 0.6], scale=0.9, size=(25, 2))
    x_neg_n = rng.normal(loc=[-0.6, -0.6], scale=0.9, size=(25, 2))
    xn = np.vstack([x_pos_n, x_neg_n])
    yn = np.concatenate([np.ones(25), -np.ones(25)])
    kn = linear_kernel_matrix(xn)
    model_n = fit_dual_svm(kn, yn, c=0.5, tol=1e-8)
    assert model_n.converged
    assert np.any(model_n.alphas >= 0.5 - 1e-7)
    wn = (model_n.alphas * yn) @ xn
    margins_n = yn * (xn @ wn + model_n.bias)
    primal_n = 0.5 * float(np.dot(wn, wn)) + 0.5 * float(np.sum(np.maximum(0.0, 1.0 - margins_n)))
    assert abs(primal_n - model_n.dual_objective) < 1e-4

    # Degenerate duplicate points (eta == 0 pairs) remain finite and feasible.
    x_dup = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    y_dup = np.array([1.0, 1.0, -1.0, -1.0])
    model_dup = fit_dual_svm(linear_kernel_matrix(x_dup), y_dup, c=1.0, tol=1e-7)
    assert np.isfinite(model_dup.dual_objective)
    assert model_dup.equality_error < 1e-10
    assert accuracy_score(y_dup, model_dup.predict(linear_kernel_matrix(x_dup))) == 1.0

    # Validation errors
    with pytest.raises(ValueError):
        fit_dual_svm(k_lin, np.ones_like(y), c=1.0)
    with pytest.raises(ValueError):
        fit_dual_svm(k_lin, y, c=0.0)


def test_zz_vs_classical_datasets_honest_comparison() -> None:
    ds_adhoc = make_quantum_adhoc_dataset(
        n_qubits=2, n_train=60, n_test=40, gap=0.25, reps=2, seed=42
    )
    res_adhoc = evaluate_kernels_on_dataset(ds_adhoc, c=5.0, scale_classical_to_zz=False)
    zz_a, rbf_a, lin_a = res_adhoc
    assert zz_a.test_acc >= 0.90
    assert zz_a.test_acc > rbf_a.test_acc + 0.15
    assert zz_a.test_acc > lin_a.test_acc + 0.20
    assert zz_a.kta_train > lin_a.kta_train
    assert zz_a.kta_train > rbf_a.kta_train
    assert all(r.kkt_violation < 1e-4 for r in res_adhoc)

    ds_xor = make_xor_dataset(n_train=80, n_test=60, noise=0.35, seed=7)
    res_xor = evaluate_kernels_on_dataset(ds_xor, c=5.0, scale_classical_to_zz=True)
    zz_x, rbf_x, lin_x = res_xor
    assert rbf_x.test_acc >= 0.95
    assert rbf_x.test_acc > lin_x.test_acc + 0.15
    assert rbf_x.kta_train > lin_x.kta_train
    assert zz_x.test_acc > lin_x.test_acc

    # Non-quantum-friendly dataset: classical RBF must match or outperform ZZ.
    ds_circ = make_concentric_circles_dataset(
        n_train=80, n_test=60, r_inner=0.55, r_outer=1.60, noise=0.14, seed=13
    )
    res_circ = evaluate_kernels_on_dataset(ds_circ, c=5.0, scale_classical_to_zz=True)
    zz_c, rbf_c, lin_c = res_circ
    assert rbf_c.test_acc >= 0.95
    assert rbf_c.test_acc >= zz_c.test_acc
    assert rbf_c.kta_train >= zz_c.kta_train
    assert rbf_c.test_acc > lin_c.test_acc + 0.25


def test_concentration_of_measure_exponential_decay() -> None:
    mean_1, var_1 = haar_fidelity_moments(1)
    assert abs(mean_1 - 0.5) < 1e-12
    assert abs(var_1 - (1.0 / 12.0)) < 1e-12

    results, slope = measure_kernel_concentration(
        qubit_counts=(2, 4, 6, 8, 10), n_samples=16, reps=2, entanglement="full", seed=42
    )
    assert [r.n_qubits for r in results] == [2, 4, 6, 8, 10]
    by_n = {r.n_qubits: r for r in results}
    assert by_n[10].off_diag_var < by_n[6].off_diag_var < by_n[2].off_diag_var
    assert by_n[10].off_diag_mean < by_n[6].off_diag_mean < by_n[2].off_diag_mean
    assert by_n[10].off_diag_var < 1e-4
    # Empirical log2(Var) decay slope should track exponential decay (~ -2 for Haar).
    assert slope < -1.0


def test_run_benchmark_markdown_format() -> None:
    md = run_benchmark()
    headings = [line for line in md.splitlines() if line.startswith("#")]
    assert len(headings) >= 3
    assert all(h.startswith("### ") for h in headings), f"unexpected heading level: {headings}"
    assert "CPU statevector simulations" in md
    assert "quantum hardware" in md
    assert "quantum_adhoc_2q" in md
    assert "concentric_circles" in md
    assert "log2(Var" in md
