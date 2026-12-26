"""Strict unit and physics tests for rotated planar surface code QEC."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from quantum_sim_lab.surface_code_qec import (
    DEFAULT_DISTANCES,
    DEFAULT_ERROR_RATES,
    RotatedSurfaceCode,
    binomial_estimate,
    run_benchmark,
    simulate_code_capacity,
    simulate_phenomenological,
)


@pytest.mark.parametrize("bad_d", [-1, 0, 1, 2, 4, 6])
def test_invalid_distance_raises(bad_d: int) -> None:
    with pytest.raises(ValueError, match="odd integer >= 3"):
        RotatedSurfaceCode(bad_d)


@pytest.mark.parametrize("d", [3, 5, 7])
def test_css_invariants_and_algebra(d: int) -> None:
    code = RotatedSurfaceCode(d)
    expected_stabs = (d * d - 1) // 2

    assert code.n_data == d * d
    assert code.H_X.shape == (expected_stabs, d * d)
    assert code.H_Z.shape == (expected_stabs, d * d)
    assert code.X_L.shape == (d * d,)
    assert code.Z_L.shape == (d * d,)

    # CSS commutativity: H_X @ H_Z^T == 0 (mod 2).
    assert np.all(((code.H_X @ code.H_Z.T) & 1) == 0)

    # Stabilizer weights are 2 on boundaries and 4 in the interior.
    assert set(np.sum(code.H_X, axis=1).tolist()) == {2, 4}
    assert set(np.sum(code.H_Z, axis=1).tolist()) == {2, 4}

    # Each data qubit participates in 1 or 2 stabilizers of each type.
    assert set(np.sum(code.H_X, axis=0).tolist()).issubset({1, 2})
    assert set(np.sum(code.H_Z, axis=0).tolist()).issubset({1, 2})

    # Logical operators commute with all stabilizers and anti-commute with each other.
    assert np.all(((code.H_Z @ code.X_L) & 1) == 0)
    assert np.all(((code.H_X @ code.Z_L) & 1) == 0)
    assert ((code.X_L @ code.Z_L) & 1) == 1

    checks = code.verify_css_invariants()
    assert all(checks.values()), f"CSS checks failed for d={d}: {checks}"


@pytest.mark.parametrize("d", [3, 5, 7])
@pytest.mark.parametrize("error_type", ["X", "Z"])
def test_zero_syndrome_returns_zero_correction(d: int, error_type: str) -> None:
    code = RotatedSurfaceCode(d)
    n_stabs = code.n_z_stabs if error_type == "X" else code.n_x_stabs
    syn = np.zeros(n_stabs, dtype=np.uint8)
    assert not np.any(code.decode_mwpm(syn, error_type))
    assert not np.any(code.decode_greedy(syn, error_type))

    det = np.zeros((d, n_stabs), dtype=np.uint8)
    assert not np.any(code.decode_mwpm_3d(det, error_type))
    assert not np.any(code.decode_greedy_3d(det, error_type))


@pytest.mark.parametrize("d", [3, 5, 7])
def test_mwpm_corrects_all_weight_1_errors(d: int) -> None:
    code = RotatedSurfaceCode(d)
    for q in range(code.n_data):
        err = np.zeros(code.n_data, dtype=np.uint8)
        err[q] = 1

        # X error decoded via Z stabilizers.
        sz = code.syndrome_z(err)
        corr_x = code.decode_mwpm(sz, "X")
        res_x = err ^ corr_x
        assert np.all(code.syndrome_z(res_x) == 0)
        assert not code.has_logical_error(res_x, "X")

        # Z error decoded via X stabilizers.
        sx = code.syndrome_x(err)
        corr_z = code.decode_mwpm(sx, "Z")
        res_z = err ^ corr_z
        assert np.all(code.syndrome_x(res_z) == 0)
        assert not code.has_logical_error(res_z, "Z")


def test_d5_mwpm_corrects_all_weight_2_errors() -> None:
    code = RotatedSurfaceCode(5)
    for q1, q2 in itertools.combinations(range(code.n_data), 2):
        err = np.zeros(code.n_data, dtype=np.uint8)
        err[q1] = 1
        err[q2] = 1

        res_x = err ^ code.decode_mwpm(code.syndrome_z(err), "X")
        assert np.all(code.syndrome_z(res_x) == 0)
        assert not code.has_logical_error(res_x, "X")

        res_z = err ^ code.decode_mwpm(code.syndrome_x(err), "Z")
        assert np.all(code.syndrome_x(res_z) == 0)
        assert not code.has_logical_error(res_z, "Z")


def test_d3_has_uncorrectable_weight_2_error() -> None:
    code = RotatedSurfaceCode(3)
    # Two Z errors on top row (0,0) and (0,2) mimic (0,1), forming Z_L.
    err_z = np.zeros(code.n_data, dtype=np.uint8)
    err_z[0] = 1
    err_z[2] = 1
    res_z = err_z ^ code.decode_mwpm(code.syndrome_x(err_z), "Z")
    assert np.all(code.syndrome_x(res_z) == 0)
    assert code.has_logical_error(res_z, "Z")

    # Two X errors on left col (0,0) and (2,0) mimic (1,0), forming X_L.
    err_x = np.zeros(code.n_data, dtype=np.uint8)
    err_x[0] = 1
    err_x[6] = 1
    res_x = err_x ^ code.decode_mwpm(code.syndrome_z(err_x), "X")
    assert np.all(code.syndrome_z(res_x) == 0)
    assert code.has_logical_error(res_x, "X")


@pytest.mark.parametrize("d", [3, 5])
def test_random_residuals_always_in_codespace(d: int) -> None:
    code = RotatedSurfaceCode(d)
    rng = np.random.default_rng(42 + d)
    for _ in range(40):
        err_x, err_z = code.inject_code_capacity_errors(0.11, rng)
        for decoder_fn in (code.decode_mwpm, code.decode_greedy):
            res_x = err_x ^ decoder_fn(code.syndrome_z(err_x), "X")
            res_z = err_z ^ decoder_fn(code.syndrome_x(err_z), "Z")
            assert np.all(code.syndrome_z(res_x) == 0)
            assert np.all(code.syndrome_x(res_z) == 0)

        cum_x, cum_z, det_x, det_z = code.inject_phenomenological_errors(
            0.05, 0.05, d, rng
        )
        for decoder_3d in (code.decode_mwpm_3d, code.decode_greedy_3d):
            res_x = cum_x ^ decoder_3d(det_z, "X")
            res_z = cum_z ^ decoder_3d(det_x, "Z")
            assert np.all(code.syndrome_z(res_x) == 0)
            assert np.all(code.syndrome_x(res_z) == 0)


def test_single_measurement_error_decoded_cleanly_3d() -> None:
    code = RotatedSurfaceCode(3)
    # A single measurement flip at (t=1, u=0) toggles detector events at t=1 and t=2.
    det = np.zeros((3, code.n_x_stabs), dtype=np.uint8)
    det[1, 0] = 1
    det[2, 0] = 1
    corr_mwpm = code.decode_mwpm_3d(det, "Z", space_weight=1.0, time_weight=1.0)
    corr_greedy = code.decode_greedy_3d(det, "Z", space_weight=1.0, time_weight=1.0)
    assert not np.any(corr_mwpm)
    assert not np.any(corr_greedy)


def test_binomial_estimate_exact_formula() -> None:
    est = binomial_estimate(25, 100)
    assert est.rate == pytest.approx(0.25)
    assert est.std_error == pytest.approx(math.sqrt(0.25 * 0.75 / 100))
    assert 0.0 <= est.ci95_low <= est.rate <= est.ci95_high <= 1.0

    est0 = binomial_estimate(0, 200)
    assert est0.rate == 0.0
    assert est0.std_error == 0.0
    assert est0.ci95_low == 0.0
    assert est0.ci95_high > 0.0

    est_all = binomial_estimate(50, 50)
    assert est_all.rate == 1.0
    assert est_all.std_error == 0.0
    assert est_all.ci95_high == 1.0

    with pytest.raises(ValueError):
        binomial_estimate(0, 0)
    with pytest.raises(ValueError):
        binomial_estimate(5, 4)


def test_threshold_behavior_and_decoder_advantage() -> None:
    # Below threshold (p=0.01): larger code suppresses logical errors.
    r3_low = simulate_code_capacity(3, 0.01, shots=1000, decoder="mwpm", seed=101)
    r5_low = simulate_code_capacity(5, 0.01, shots=1000, decoder="mwpm", seed=102)
    assert r5_low.logical_any.rate < r3_low.logical_any.rate

    # Above threshold (p=0.14): larger code amplifies logical errors.
    r3_high = simulate_code_capacity(3, 0.14, shots=800, decoder="mwpm", seed=201)
    r7_high = simulate_code_capacity(7, 0.14, shots=800, decoder="mwpm", seed=202)
    assert r7_high.logical_any.rate > r3_high.logical_any.rate

    # MWPM should outperform or match greedy nearest-neighbor decoder.
    r_mwpm = simulate_code_capacity(5, 0.05, shots=800, decoder="mwpm", seed=303)
    r_greedy = simulate_code_capacity(5, 0.05, shots=800, decoder="greedy", seed=303)
    assert r_mwpm.logical_any.rate <= r_greedy.logical_any.rate

    # Phenomenological smoke check returns valid error bands.
    ph = simulate_phenomenological(3, 0.03, shots=120, q=0.03, rounds=3, decoder="mwpm", seed=404)
    assert ph.noise_model == "phenomenological"
    assert ph.rounds == 3
    assert 0.0 <= ph.logical_any.rate <= 1.0
    assert ph.logical_any.std_error >= 0.0


def test_run_benchmark_formatting_and_honesty() -> None:
    report = run_benchmark(
        distances=DEFAULT_DISTANCES,
        error_rates=DEFAULT_ERROR_RATES,
        phenom_rates=(0.01, 0.03),
        code_capacity_shots=25,
        phenom_shots=20,
        seed=7,
    )
    assert "### " in report
    for line in report.splitlines():
        if line.startswith("#"):
            assert line.startswith("### "), f"Only '### ' headings allowed, got: {line!r}"

    lower = report.lower()
    assert "cpu monte carlo" in lower
    assert "not physical quantum hardware" in lower
    for p in DEFAULT_ERROR_RATES:
        assert f"| {p:.2f} |" in report
    assert "PASS" in report
