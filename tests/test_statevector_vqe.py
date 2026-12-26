"""Unit and integration tests for statevector_vqe (CPU PyTorch + NumPy)."""

from __future__ import annotations

import math

import pytest
import torch

from quantum_sim_lab.statevector_vqe import (
    DTYPE_COMPLEX,
    DTYPE_REAL,
    DensityMatrixSimulator,
    StatevectorSimulator,
    amplitude_damping_kraus,
    apply_single_qubit_kraus_dm,
    build_hamiltonian_matrix,
    check_cptp,
    depolarizing_kraus,
    exact_diagonalization,
    gate_cnot,
    gate_cz,
    gate_h,
    gate_rx,
    gate_ry,
    gate_rz,
    gate_x,
    gate_y,
    gate_z,
    h2_hamiltonian_2q,
    hamiltonian_expectation_dm,
    hamiltonian_expectation_state,
    pauli_expectation_dm,
    pauli_expectation_state,
    pauli_string_matrix,
    phase_damping_kraus,
    prepare_hea_density_matrix,
    prepare_hea_state,
    run_benchmark,
    run_vqe,
    tfim_hamiltonian,
    validate_density_matrix,
)


def _embed_single_qubit(op: torch.Tensor, qubit: int, n_qubits: int) -> torch.Tensor:
    eye = torch.eye(2, dtype=DTYPE_COMPLEX)
    factors = [eye] * n_qubits
    factors[qubit] = op
    mat = factors[0]
    for f in factors[1:]:
        mat = torch.kron(mat, f)
    return mat


def _embed_two_qubit_cnot(control: int, target: int, n_qubits: int) -> torch.Tensor:
    dim = 1 << n_qubits
    mat = torch.zeros((dim, dim), dtype=DTYPE_COMPLEX)
    shift_c = n_qubits - 1 - control
    shift_t = n_qubits - 1 - target
    for col in range(dim):
        if (col >> shift_c) & 1:
            row = col ^ (1 << shift_t)
        else:
            row = col
        mat[row, col] = 1.0
    return mat


def _random_state(n_qubits: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    real = torch.randn(1 << n_qubits, generator=gen, dtype=DTYPE_REAL)
    imag = torch.randn(1 << n_qubits, generator=gen, dtype=DTYPE_REAL)
    psi = torch.complex(real, imag)
    return psi / torch.linalg.vector_norm(psi)


def test_single_qubit_gates_unitary_and_actions() -> None:
    eye = torch.eye(2, dtype=DTYPE_COMPLEX)
    for g in (gate_x(), gate_y(), gate_z(), gate_h(), gate_rx(0.73), gate_ry(-1.2), gate_rz(2.1)):
        assert torch.allclose(g.conj().T @ g, eye, atol=1e-12)

    sim = StatevectorSimulator(1)
    sim.x(0)
    assert torch.allclose(sim.state, torch.tensor([0.0, 1.0], dtype=DTYPE_COMPLEX), atol=1e-12)

    sim = StatevectorSimulator(1)
    sim.y(0)
    assert torch.allclose(sim.state, torch.tensor([0.0, 1.0j], dtype=DTYPE_COMPLEX), atol=1e-12)

    sim = StatevectorSimulator(1)
    sim.h(0)
    sim.z(0)
    s = 1.0 / math.sqrt(2.0)
    assert torch.allclose(sim.state, torch.tensor([s, -s], dtype=DTYPE_COMPLEX), atol=1e-12)

    sim = StatevectorSimulator(1)
    sim.rx(math.pi, 0)
    assert torch.allclose(sim.state, torch.tensor([0.0, -1.0j], dtype=DTYPE_COMPLEX), atol=1e-12)

    sim = StatevectorSimulator(1)
    sim.ry(math.pi, 0)
    assert torch.allclose(sim.state, torch.tensor([0.0, 1.0], dtype=DTYPE_COMPLEX), atol=1e-12)

    sim = StatevectorSimulator(1)
    sim.h(0)
    sim.rz(math.pi, 0)
    assert torch.allclose(sim.state, torch.tensor([-1.0j * s, 1.0j * s], dtype=DTYPE_COMPLEX), atol=1e-12)


def test_two_qubit_gates_arbitrary_order() -> None:
    sim = StatevectorSimulator(2)
    sim.h(0)
    sim.cnot(0, 1)
    s = 1.0 / math.sqrt(2.0)
    assert torch.allclose(sim.state, torch.tensor([s, 0.0, 0.0, s], dtype=DTYPE_COMPLEX), atol=1e-12)

    # Verify CNOT matches explicit matrix for both control < target and control > target
    psi = _random_state(4, seed=11)
    for c, t in ((0, 1), (1, 3), (3, 0), (2, 1)):
        sv = StatevectorSimulator(4, psi)
        sv.cnot(c, t)
        expected = _embed_two_qubit_cnot(c, t, 4) @ psi
        assert torch.allclose(sv.state, expected, atol=1e-12)

    # Verify CZ symmetry and action on |11>
    sv_ab = StatevectorSimulator(2)
    sv_ab.h(0)
    sv_ab.h(1)
    sv_ab.cz(0, 1)
    sv_ba = StatevectorSimulator(2)
    sv_ba.h(0)
    sv_ba.h(1)
    sv_ba.cz(1, 0)
    assert torch.allclose(sv_ab.state, sv_ba.state, atol=1e-12)
    assert torch.allclose(sv_ab.state, torch.tensor([0.5, 0.5, 0.5, -0.5], dtype=DTYPE_COMPLEX), atol=1e-12)


def test_pauli_and_hamiltonian_expectations_match_matrix() -> None:
    n_qubits = 3
    psi = _random_state(n_qubits, seed=19)
    rho = torch.outer(psi, psi.conj())

    for label in ("III", "IXZ", "YIX", "ZZZ", "XYI", "ZYX"):
        mat = pauli_string_matrix(label)
        ref = torch.vdot(psi, mat @ psi).real
        sv_val = pauli_expectation_state(psi, label, n_qubits)
        dm_val = pauli_expectation_dm(rho, label, n_qubits)
        assert torch.allclose(sv_val, ref, atol=1e-12)
        assert torch.allclose(dm_val, ref, atol=1e-12)

    terms = tfim_hamiltonian(n_qubits=4, j=1.3, h=0.7)
    psi4 = _random_state(4, seed=23)
    rho4 = torch.outer(psi4, psi4.conj())
    h_mat = build_hamiltonian_matrix(terms, 4)
    ref_e = torch.vdot(psi4, h_mat @ psi4).real
    assert torch.allclose(hamiltonian_expectation_state(psi4, terms, 4), ref_e, atol=1e-12)
    assert torch.allclose(hamiltonian_expectation_dm(rho4, terms, 4), ref_e, atol=1e-12)


@pytest.mark.parametrize("p_or_g", [0.0, 0.25, 1.0])
def test_kraus_channels_cptp_and_density_matrix_invariants(p_or_g: float) -> None:
    for builder in (depolarizing_kraus, amplitude_damping_kraus, phase_damping_kraus):
        kraus = builder(p_or_g)
        ok, err = check_cptp(kraus)
        assert ok, f"{builder.__name__}({p_or_g}) failed CPTP with err={err}"

    # Verify tensor-axis Kraus application equals explicit Kronecker product on 3 qubits
    psi = _random_state(3, seed=31)
    rho = torch.outer(psi, psi.conj())
    for qubit in range(3):
        for kraus in (
            depolarizing_kraus(0.15),
            amplitude_damping_kraus(0.22),
            phase_damping_kraus(0.31),
        ):
            got = apply_single_qubit_kraus_dm(rho, kraus, qubit, 3)
            ref = torch.zeros_like(rho)
            for k in kraus:
                k_full = _embed_single_qubit(k, qubit, 3)
                ref = ref + k_full @ rho @ k_full.conj().T
            assert torch.allclose(got, ref, atol=1e-12)
            diag = validate_density_matrix(got)
            assert diag.is_valid, f"invalid density matrix: {diag}"

    # Sequential noisy circuit remains trace=1, Hermitian, PSD
    dm = DensityMatrixSimulator(3)
    dm.h(0)
    dm.depolarize(0.05, 0)
    dm.cnot(0, 1)
    dm.amplitude_damp(0.08, 1)
    dm.cnot(1, 2)
    dm.phase_damp(0.12, 2)
    diag = dm.diagnostics()
    assert diag.is_valid
    assert diag.trace_error < 1e-12
    assert diag.hermiticity_error < 1e-12
    assert diag.min_eigenvalue >= -1e-12
    assert diag.purity < 1.0


def test_noise_channel_analytical_limits() -> None:
    # Depolarizing p=1 -> maximally mixed state I/2
    dm = DensityMatrixSimulator(1)
    dm.h(0)
    dm.depolarize(1.0, 0)
    assert torch.allclose(dm.rho, 0.5 * torch.eye(2, dtype=DTYPE_COMPLEX), atol=1e-12)

    # Amplitude damping gamma=1 -> |1> decays completely to |0>
    dm = DensityMatrixSimulator(1)
    dm.x(0)
    dm.amplitude_damp(1.0, 0)
    expected_zero = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=DTYPE_COMPLEX)
    assert torch.allclose(dm.rho, expected_zero, atol=1e-12)

    # Phase damping gamma=1 -> off-diagonal coherence vanishes, populations remain 0.5
    dm = DensityMatrixSimulator(1)
    dm.h(0)
    dm.phase_damp(1.0, 0)
    expected_dephased = torch.tensor([[0.5, 0.0], [0.0, 0.5]], dtype=DTYPE_COMPLEX)
    assert torch.allclose(dm.rho, expected_dephased, atol=1e-12)


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        depolarizing_kraus(-0.1)
    with pytest.raises(ValueError):
        amplitude_damping_kraus(1.1)
    with pytest.raises(ValueError):
        phase_damping_kraus(1.5)
    sv = StatevectorSimulator(2)
    with pytest.raises(ValueError):
        sv.x(2)
    with pytest.raises(ValueError):
        sv.cnot(1, 1)
    with pytest.raises(ValueError):
        sv.expectation_pauli("Z")


def test_hamiltonians_and_exact_diag() -> None:
    h2 = h2_hamiltonian_2q()
    h2_mat = build_hamiltonian_matrix(h2, 2)
    assert torch.allclose(h2_mat, h2_mat.conj().T, atol=1e-12)
    evals, _ = exact_diagonalization(h2, 2)
    # Well-known STO-3G H2 electronic ground-state energy at R = 0.735 A
    assert abs(float(evals[0].item()) - (-1.85727503020238)) < 1e-6

    # TFIM limiting cases (OBC)
    e_x, _ = exact_diagonalization(tfim_hamiltonian(4, j=0.0, h=1.5), 4)
    assert abs(float(e_x[0].item()) - (-6.0)) < 1e-12
    e_z, _ = exact_diagonalization(tfim_hamiltonian(4, j=1.2, h=0.0), 4)
    assert abs(float(e_z[0].item()) - (-3.6)) < 1e-12


def test_autograd_matches_finite_difference() -> None:
    terms = h2_hamiltonian_2q()
    theta0 = torch.tensor([0.2, -0.4, 0.7, -0.1], dtype=DTYPE_REAL, requires_grad=True)
    e_sv = hamiltonian_expectation_state(prepare_hea_state(theta0, 2, layers=1), terms, 2)
    e_sv.backward()
    grad_sv = theta0.grad.clone()

    theta1 = theta0.detach().clone().requires_grad_(True)
    e_dm = hamiltonian_expectation_dm(
        prepare_hea_density_matrix(theta1, 2, layers=1, depolarizing_p=0.03), terms, 2
    )
    e_dm.backward()
    grad_dm = theta1.grad.clone()

    eps = 1e-6
    for i in range(theta0.numel()):
        tp = theta0.detach().clone()
        tm = theta0.detach().clone()
        tp[i] += eps
        tm[i] -= eps
        fd_sv = (
            hamiltonian_expectation_state(prepare_hea_state(tp, 2, layers=1), terms, 2)
            - hamiltonian_expectation_state(prepare_hea_state(tm, 2, layers=1), terms, 2)
        ) / (2.0 * eps)
        fd_dm = (
            hamiltonian_expectation_dm(
                prepare_hea_density_matrix(tp, 2, layers=1, depolarizing_p=0.03), terms, 2
            )
            - hamiltonian_expectation_dm(
                prepare_hea_density_matrix(tm, 2, layers=1, depolarizing_p=0.03), terms, 2
            )
        ) / (2.0 * eps)
        assert abs(float(grad_sv[i] - fd_sv)) < 1e-7
        assert abs(float(grad_dm[i] - fd_dm)) < 1e-7


def test_vqe_h2_noiseless_and_noisy() -> None:
    terms = h2_hamiltonian_2q()
    clean = run_vqe(terms, 2, name="H2", layers=1, depolarizing_p=0.0, seed=7, max_iter=80)
    mild = run_vqe(terms, 2, name="H2", layers=1, depolarizing_p=0.01, seed=7, max_iter=80)
    strong = run_vqe(terms, 2, name="H2", layers=1, depolarizing_p=0.05, seed=7, max_iter=80)

    # Noiseless converges well inside chemical accuracy (1.6e-3 Ha)
    assert clean.abs_error < 1e-6
    assert clean.energy_error >= -1e-12
    # Depolarizing noise degrades variational energy monotonically and reduces purity
    assert mild.vqe_energy > clean.vqe_energy + 1e-3
    assert strong.vqe_energy > mild.vqe_energy + 1e-3
    assert strong.purity < mild.purity < 1.0
    assert mild.trace_error < 1e-12
    assert mild.hermiticity_error < 1e-12
    assert mild.min_eigenvalue >= -1e-12


def test_vqe_tfim_4q_noiseless_and_noisy() -> None:
    terms = tfim_hamiltonian(n_qubits=4, j=1.0, h=1.0, periodic=False)
    clean = run_vqe(terms, 4, name="TFIM", layers=3, depolarizing_p=0.0, seed=7, max_iter=120)
    noisy = run_vqe(terms, 4, name="TFIM", layers=3, depolarizing_p=0.02, seed=7, max_iter=120)

    assert clean.abs_error < 1e-3
    assert clean.energy_error >= -1e-12
    assert noisy.vqe_energy > clean.vqe_energy + 0.1
    assert noisy.purity < 1.0
    assert noisy.trace_error < 1e-12
    assert noisy.hermiticity_error < 1e-12
    assert noisy.min_eigenvalue >= -1e-12


def test_run_benchmark_markdown_format() -> None:
    md = run_benchmark()
    lines = md.splitlines()
    headings = [line for line in lines if line.startswith("#")]
    assert len(headings) >= 3
    assert all(h.startswith("### ") for h in headings), f"unexpected heading level: {headings}"
    assert "CPU statevector and density-matrix" in md
    assert "quantum hardware measurements" in md
