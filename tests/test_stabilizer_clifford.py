"""Tests for the Aaronson-Gottesman CHP stabilizer tableau simulator and RB."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quantum_sim_lab import stabilizer_clifford as sc


def test_initial_tableau_shape_and_invariants() -> None:
    for n in (1, 4, 16):
        tab = sc.StabilizerTableau(n)
        assert tab.tableau.shape == (2 * n, 2 * n + 1)
        assert tab.tableau.dtype == np.uint8
        assert set(np.unique(tab.tableau)).issubset({0, 1})
        assert tab.symplectic_invariants_ok()
        assert tab.identity_tableau_matches()
        assert tab.stabilizers() == [
            "+" + "I" * i + "Z" + "I" * (n - 1 - i) for i in range(n)
        ]
        assert tab.destabilizers() == [
            "+" + "I" * i + "X" + "I" * (n - 1 - i) for i in range(n)
        ]
    tab4 = sc.StabilizerTableau(4)
    probs = tab4.exact_probabilities()
    assert math.isclose(float(probs[0]), 1.0, abs_tol=1e-15)
    assert math.isclose(float(np.sum(probs)), 1.0, abs_tol=1e-15)
    assert tab4.basis_probability("0000") == 1.0
    assert tab4.basis_probability("0001") == 0.0


def test_clifford_gate_identities() -> None:
    # Single-qubit identities on exact Heisenberg tableau.
    identities_1q = [
        [("H", (0,)), ("H", (0,))],
        [("S", (0,)), ("S", (0,)), ("S", (0,)), ("S", (0,))],
        [("S", (0,)), ("SDG", (0,))],
        [("S", (0,)), ("S", (0,)), ("Z", (0,))],
        [("H", (0,)), ("Z", (0,)), ("H", (0,)), ("X", (0,))],
        [("X", (0,)), ("Y", (0,)), ("Z", (0,))],
    ]
    for seq in identities_1q:
        tab = sc.StabilizerTableau(1)
        tab.apply_circuit(seq)
        assert tab.symplectic_invariants_ok()
        assert tab.identity_tableau_matches(), f"failed identity: {seq}"

    # Two-qubit identities including CZ == H_t CNOT H_t.
    identities_2q = [
        [("CNOT", (0, 1)), ("CNOT", (0, 1))],
        [("CNOT", (1, 0)), ("CNOT", (1, 0))],
        [("CZ", (0, 1)), ("CZ", (0, 1))],
        [("CZ", (0, 1)), ("H", (1,)), ("CNOT", (0, 1)), ("H", (1,))],
        [("CZ", (1, 0)), ("H", (0,)), ("CNOT", (1, 0)), ("H", (0,))],
        [("CNOT", (0, 1)), ("CNOT", (1, 0)), ("CNOT", (0, 1)), ("CNOT", (0, 1)), ("CNOT", (1, 0)), ("CNOT", (0, 1))],
    ]
    for seq in identities_2q:
        tab = sc.StabilizerTableau(2)
        tab.apply_circuit(seq)
        assert tab.symplectic_invariants_ok()
        assert tab.identity_tableau_matches(), f"failed identity: {seq}"


def test_ghz_and_linear_cluster_stabilizers() -> None:
    rng = np.random.default_rng(7)
    for n in (3, 8, 32):
        tab = sc.StabilizerTableau(n)
        tab.apply_circuit(sc.ghz_circuit(n))
        assert tab.symplectic_invariants_ok()
        assert tab.expectation_pauli("X" * n) == 1
        assert tab.expectation_pauli("Z" + "I" * (n - 2) + "Z") == 1
        assert tab.expectation_pauli("Z" + "I" * (n - 1)) == 0
        bits = tab.measure_all(rng=rng)
        assert len(set(bits)) == 1

    # Verify all K_i = Z_{i-1} X_i Z_{i+1} == +1 for linear cluster states.
    for n in (4, 16, 32):
        tab = sc.StabilizerTableau(n)
        tab.apply_circuit(sc.linear_cluster_circuit(n))
        assert tab.symplectic_invariants_ok()
        for i in range(n):
            p = ["I"] * n
            p[i] = "X"
            if i > 0:
                p[i - 1] = "Z"
            if i + 1 < n:
                p[i + 1] = "Z"
            assert tab.expectation_pauli("".join(p)) == 1
        # Anticommuting single-qubit Z_i must have expectation 0.
        assert tab.expectation_pauli("Z" + "I" * (n - 1)) == 0


def test_measurement_deterministic_and_random_updates() -> None:
    rng = np.random.default_rng(19)
    # Bell state: first measurement random, second deterministic and correlated.
    counts = {"00": 0, "11": 0}
    for _ in range(200):
        tab = sc.StabilizerTableau(2)
        tab.h(0)
        tab.cnot(0, 1)
        b0, was_rand0 = tab._measure_with_info(0, rng=rng)
        assert was_rand0
        b1, was_rand1 = tab._measure_with_info(1, rng=rng)
        assert not was_rand1
        assert b0 == b1
        # Repeated measurement stays deterministic with identical outcome.
        b0_rep, was_rand_rep = tab._measure_with_info(0, rng=rng)
        assert not was_rand_rep
        assert b0_rep == b0
        assert tab.symplectic_invariants_ok()
        counts[f"{b0}{b1}"] += 1

    assert counts["00"] + counts["11"] == 200
    assert 60 <= counts["00"] <= 140

    # Forcing an impossible deterministic outcome raises ValueError.
    tab_z = sc.StabilizerTableau(1)
    tab_z.x_gate(0)
    assert tab_z.is_deterministic_z(0) == (True, 1)
    with pytest.raises(ValueError, match="cannot force deterministic"):
        tab_z.measure(0, forced_outcome=0)

    # basis_probability matches exact_probabilities on a random entangled state.
    tab_r = sc.StabilizerTableau(4)
    tab_r.apply_circuit(sc.random_clifford_circuit(4, 5, rng))
    probs = tab_r.exact_probabilities()
    assert math.isclose(float(np.sum(probs)), 1.0, abs_tol=1e-15)
    for idx in range(16):
        assert math.isclose(tab_r.basis_probability(idx), float(probs[idx]), abs_tol=1e-15)


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4, 5, 6])
def test_statevector_parity_up_to_n6(n_qubits: int) -> None:
    res = sc.verify_statevector_parity(
        n_qubits=n_qubits,
        n_circuits=5,
        n_layers=6,
        n_paulis_per_circuit=8,
        seed=2026,
    )
    assert res.max_prob_err < 1e-12
    assert res.max_exp_err < 1e-12
    assert res.max_post_meas_err < 1e-12
    assert res.torch_allclose


def test_c1_c2_groups_and_exact_inversion() -> None:
    rng = np.random.default_rng(55)
    assert len(sc._C1_ELEMENTS) == 24
    # All 24 single-qubit Cliffords produce distinct signed Heisenberg tableaus.
    c1_sigs = set()
    for seq in sc._C1_ELEMENTS:
        t = sc.StabilizerTableau(1)
        t.apply_circuit(seq)
        c1_sigs.add(t.tableau.tobytes())
    assert len(c1_sigs) == 24

    symp_list, symp_inv = sc._get_c2_tables()
    assert len(symp_list) == 720
    assert len(symp_inv) == 720

    # Verify random products of C_1 and C_2 elements invert exactly.
    for n in (1, 2):
        for _ in range(30):
            tab = sc.StabilizerTableau(n)
            for _ in range(8):
                tab.apply_circuit(sc.sample_uniform_clifford(n, rng))
            inv = sc.clifford_inverse_from_tableau(tab)
            tab.apply_circuit(inv)
            assert tab.identity_tableau_matches()


def test_rb_decay_fit_exact_synthetic() -> None:
    lengths = [1, 5, 10, 20, 40, 80, 120]
    true_a, true_p, true_b = 0.48, 0.972, 0.50
    y = [true_a * (true_p**m) + true_b for m in lengths]
    fit_a, fit_p, fit_b, r2, _ = sc.fit_rb_decay(lengths, y, n_qubits=1)
    assert math.isclose(fit_a, true_a, abs_tol=1e-6)
    assert math.isclose(fit_p, true_p, abs_tol=1e-6)
    assert math.isclose(fit_b, true_b, abs_tol=1e-6)
    assert r2 > 1.0 - 1e-12


def test_randomized_benchmarking_noiseless_and_noisy() -> None:
    # Noiseless RB must yield exact 1.0 survival across all sequence lengths.
    for n in (1, 2):
        res0 = sc.run_randomized_benchmarking(
            n_qubits=n,
            sequence_lengths=(1, 5, 15),
            depol_param_p=1.0,
            n_sequences=40,
            spam_error=0.0,
            seed=99,
        )
        assert all(prob == 1.0 for prob in res0.survival_probs)

    # Noisy 1q RB recovers injected error per Clifford accurately.
    rb1 = sc.run_randomized_benchmarking(
        n_qubits=1,
        sequence_lengths=(1, 5, 10, 20, 35, 50, 80, 120),
        depol_param_p=0.985,
        n_sequences=600,
        spam_error=0.02,
        seed=101,
    )
    assert rb1.r_squared > 0.95
    assert abs(rb1.fit_p - rb1.true_p) < max(0.008, 4.0 * rb1.fit_p_stderr)
    assert abs(rb1.fit_epc - rb1.true_epc) < max(0.004, 4.0 * rb1.fit_epc_stderr)

    # Noisy 2q RB recovers injected error per Clifford accurately.
    rb2 = sc.run_randomized_benchmarking(
        n_qubits=2,
        sequence_lengths=(1, 4, 8, 14, 22, 35, 50),
        depol_param_p=0.960,
        n_sequences=500,
        spam_error=0.02,
        seed=202,
    )
    assert rb2.r_squared > 0.95
    assert abs(rb2.fit_p - rb2.true_p) < max(0.012, 4.0 * rb2.fit_p_stderr)
    assert abs(rb2.fit_epc - rb2.true_epc) < max(0.009, 4.0 * rb2.fit_epc_stderr)


def test_rb_pauli_frame_matches_dual_tableau_bit_for_bit() -> None:
    """Confirm packed bitmask Pauli-frame RB matches explicit dual-tableau updates."""
    rng = np.random.default_rng(314)
    for n in (1, 2):
        init_rows = [1 << i for i in range(2 * n)]
        mask_n = (1 << n) - 1
        for _ in range(25):
            ideal = sc.StabilizerTableau(n)
            noisy = sc.StabilizerTableau(n)
            rows = list(init_rows)
            syndrome = 0
            for _ in range(10):
                cliff = sc.sample_uniform_clifford(n, rng)
                ideal.apply_circuit(cliff)
                noisy.apply_circuit(cliff)
                sc._apply_ops_bit_rows(rows, cliff, n)
                assert sc._symp_key_from_rows(rows, n) == ideal.symplectic_key()
                # Inject the exact same Pauli fault into both representations.
                px, pz = sc._sample_pauli_masks(n, 0.7, rng)
                if px or pz:
                    p_chars = []
                    for q in range(n):
                        bx = (px >> q) & 1
                        bz = (pz >> q) & 1
                        p_chars.append(sc._XZ_TO_PAULI[(bx, bz)])
                    noisy.apply_pauli_string("".join(p_chars))
                    for i in range(n, 2 * n):
                        v = rows[i]
                        anti = ((v & pz) ^ ((v >> n) & px)).bit_count() & 1
                        syndrome ^= anti << i

            inv = sc.clifford_inverse_from_tableau(ideal)
            noisy.apply_circuit(inv)
            sc._apply_ops_bit_rows(rows, inv, n)
            assert rows == init_rows

            px_end, pz_end = sc._sample_pauli_masks(n, 0.7, rng)
            if px_end or pz_end:
                p_chars = [
                    sc._XZ_TO_PAULI[((px_end >> q) & 1, (pz_end >> q) & 1)]
                    for q in range(n)
                ]
                noisy.apply_pauli_string("".join(p_chars))

            dual_bits = int(noisy.measure_all(rng=rng)[::-1], 2)
            fast_bits = ((syndrome >> n) & mask_n) ^ px_end
            assert fast_bits == dual_bits


def test_validation_and_guards() -> None:
    with pytest.raises(ValueError):
        sc.StabilizerTableau(0)
    with pytest.raises(ValueError):
        sc.StabilizerTableau(2, np.zeros((3, 5), dtype=np.uint8))

    tab = sc.StabilizerTableau(3)
    with pytest.raises(ValueError):
        tab.h(3)
    with pytest.raises(ValueError):
        tab.cnot(1, 1)
    with pytest.raises(ValueError):
        tab.cz(0, 5)
    with pytest.raises(ValueError):
        tab.apply_gate("T", 0)
    with pytest.raises(ValueError):
        tab.expectation_pauli("XX")
    with pytest.raises(ValueError):
        tab.expectation_pauli("IXW")
    with pytest.raises(RuntimeError, match="anticommuting"):
        # Row 0 is X_0 and row 3 is Z_0 (anticommute).
        sc._rowsum_inplace(tab.tableau, 0, 3, 3)

    big = sc.StabilizerTableau(16)
    with pytest.raises(ValueError, match="refuses n=16"):
        big.exact_probabilities()


def test_scaling_benchmark_and_headings() -> None:
    rows, exponents = sc.benchmark_clifford_scaling(
        qubit_counts=(32, 64), n_random_layers=4, repeats=2, seed=42
    )
    assert len(rows) == 6
    assert all(r.check_passed and r.gates_per_sec > 0.0 for r in rows)
    assert all(math.isfinite(v) for v in exponents.values())
