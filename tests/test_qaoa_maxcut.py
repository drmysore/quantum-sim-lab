"""Unit and verification tests for quantum_sim_lab.qaoa_maxcut."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from quantum_sim_lab.qaoa_maxcut import (
    Graph,
    apply_rx_layer,
    complete_graph,
    configure_single_thread,
    erdos_renyi_graph,
    expected_random_cut,
    greedy_local_search,
    maxcut_cost_diagonal,
    optimize_qaoa,
    optimize_qaoa_depths,
    qaoa_expectation,
    qaoa_expectation_tensor,
    qaoa_p1_edge_expectation_analytical,
    qaoa_p1_expectation_analytical,
    qaoa_p1_regular_triangle_free_edge,
    qaoa_p1_triangle_free_unweighted,
    qaoa_probabilities,
    qaoa_statevector,
    random_regular_graph,
    ring_graph,
    run_benchmark,
    solve_maxcut_exact,
)


def _dense_qaoa_expectation(
    graph: Graph,
    gammas: list[float],
    betas: list[float],
) -> float:
    """Reference dense matrix_exp simulation for small graphs (n <= 5)."""
    n = graph.num_nodes
    dim = 1 << n
    diag = maxcut_cost_diagonal(graph, dtype=torch.float64)
    c_mat = torch.diag(diag.to(torch.complex128))

    sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    eye2 = torch.eye(2, dtype=torch.complex128)
    b_mat = torch.zeros((dim, dim), dtype=torch.complex128)
    for q in range(n):
        # LSB = qubit 0 => Kronecker order is q_{n-1} kron ... kron q_0.
        op = torch.tensor([[1.0]], dtype=torch.complex128)
        for pos in range(n - 1, -1, -1):
            op = torch.kron(op, sx if pos == q else eye2)
        b_mat = b_mat + op

    state = torch.full((dim,), 1.0 / math.sqrt(dim), dtype=torch.complex128)
    for g, b in zip(gammas, betas):
        state = torch.matrix_exp((-1j * g) * c_mat) @ state
        state = torch.matrix_exp((-1j * b) * b_mat) @ state
    return float(torch.vdot(state, c_mat @ state).real.item())


def test_graph_validation_and_merging() -> None:
    g = Graph.from_edges(3, [(1, 0, 1.5), (0, 1, 0.5), (1, 2)])
    assert g.num_nodes == 3
    assert g.num_edges == 2
    assert g.edges == ((0, 1, 2.0), (1, 2, 1.0))
    assert math.isclose(g.total_weight, 3.0)
    assert not g.is_unweighted
    assert g.is_triangle_free()

    with pytest.raises(ValueError, match="Self-loops"):
        Graph.from_edges(3, [(1, 1, 1.0)])
    with pytest.raises(ValueError, match="out of range"):
        Graph.from_edges(3, [(0, 3, 1.0)])
    with pytest.raises(ValueError, match="finite"):
        Graph.from_edges(3, [(0, 1, float("nan"))])
    with pytest.raises(ValueError, match="num_nodes"):
        Graph(num_nodes=0, edges=())


def test_graph_from_networkx() -> None:
    nx = pytest.importorskip("networkx")
    ng = nx.Graph()
    ng.add_edge("a", "b", weight=2.5)
    ng.add_edge("b", "c", weight=1.0)
    ng.add_edge("a", "c")  # default weight = 1.0
    g = Graph.from_networkx(ng)
    assert g.num_nodes == 3
    assert g.num_edges == 3
    assert not g.is_triangle_free()
    assert math.isclose(g.total_weight, 4.5)


def test_graph_generators_deterministic_and_regular() -> None:
    r1 = random_regular_graph(10, d=3, seed=42)
    r2 = random_regular_graph(10, d=3, seed=42)
    assert r1 == r2
    assert r1.is_regular() == 3
    assert r1.num_edges == 15

    rw = random_regular_graph(8, d=3, seed=7, weighted=True)
    assert rw.is_regular() == 3
    assert not rw.is_unweighted

    er1 = erdos_renyi_graph(10, p=0.45, seed=11)
    er2 = erdos_renyi_graph(10, p=0.45, seed=11)
    assert er1 == er2

    ring = ring_graph(6)
    assert ring.is_regular() == 2
    assert ring.is_triangle_free()

    with pytest.raises(ValueError, match="even"):
        random_regular_graph(5, d=3)


def test_cost_diagonal_and_exact_solver() -> None:
    # Known exact MaxCut values.
    assert math.isclose(solve_maxcut_exact(ring_graph(6)).max_cut, 6.0)
    assert math.isclose(solve_maxcut_exact(ring_graph(5)).max_cut, 4.0)
    assert math.isclose(solve_maxcut_exact(complete_graph(3)).max_cut, 2.0)
    assert math.isclose(solve_maxcut_exact(complete_graph(4)).max_cut, 4.0)
    assert math.isclose(solve_maxcut_exact(complete_graph(5)).max_cut, 6.0)

    wg = erdos_renyi_graph(6, p=0.6, seed=5, weighted=True)
    res = solve_maxcut_exact(wg)
    mask = (1 << wg.num_nodes) - 1
    for z in range(1 << wg.num_nodes):
        val = float(res.cost_diag[z].item())
        assert math.isclose(val, wg.cut_value(z), abs_tol=1e-12)
        assert math.isclose(val, float(res.cost_diag[z ^ mask].item()), abs_tol=1e-12)
    assert math.isclose(expected_random_cut(wg), float(res.cost_diag.mean().item()), abs_tol=1e-12)


def test_rx_layer_unitarity_and_symmetry() -> None:
    configure_single_thread()
    n = 4
    rng = np.random.default_rng(0)
    raw = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi = torch.tensor(raw / np.linalg.norm(raw), dtype=torch.complex128)

    out = apply_rx_layer(psi, 0.73, n)
    assert math.isclose(float(torch.linalg.norm(out).item()), 1.0, abs_tol=1e-12)

    # exp(-i * pi * X) = -I, so n qubits pick up (-1)^n.
    out_pi = apply_rx_layer(psi, math.pi, n)
    assert torch.allclose(out_pi, ((-1) ** n) * psi, atol=1e-12)

    # exp(-i * (pi/2) * X) = -i X, so applying it flips all bits with phase (-i)^n.
    out_half = apply_rx_layer(psi, 0.5 * math.pi, n)
    expected = ((-1j) ** n) * torch.flip(psi, dims=(0,))
    assert torch.allclose(out_half, expected, atol=1e-12)


def test_statevector_matches_dense_matrix_exp() -> None:
    graphs = [
        complete_graph(3),
        Graph.from_edges(4, [(0, 1, 1.3), (1, 2, 0.7), (2, 3, 2.1), (3, 0, 0.9), (0, 2, 1.5)]),
        ring_graph(4),
    ]
    angles = [
        ([0.42], [0.27]),
        ([0.35, 0.71], [0.48, 0.19]),
        ([0.21, 0.55, 0.89], [0.62, 0.34, 0.12]),
    ]
    for g in graphs:
        diag = maxcut_cost_diagonal(g)
        for gammas, betas in angles:
            sv = qaoa_expectation(diag, gammas, betas, g.num_nodes)
            ref = _dense_qaoa_expectation(g, gammas, betas)
            assert math.isclose(sv, ref, abs_tol=1e-12)
            probs = qaoa_probabilities(diag, gammas, betas, g.num_nodes)
            assert math.isclose(float(probs.sum().item()), 1.0, abs_tol=1e-12)


def test_p1_single_edge_exact_optimum() -> None:
    g = ring_graph(2)
    diag = maxcut_cost_diagonal(g)
    val = qaoa_expectation(diag, [0.5 * math.pi], [0.125 * math.pi], 2)
    ana = qaoa_p1_expectation_analytical(g, 0.5 * math.pi, 0.125 * math.pi)
    assert math.isclose(val, 1.0, abs_tol=1e-12)
    assert math.isclose(ana, 1.0, abs_tol=1e-12)


@pytest.mark.parametrize(
    "graph",
    [
        ring_graph(2),
        ring_graph(5),
        ring_graph(6),
        complete_graph(3),
        complete_graph(4),
        Graph.from_edges(3, [(0, 1, 0.7), (1, 2, 1.9), (0, 2, 2.3)]),  # weighted triangle
        random_regular_graph(8, d=3, seed=42),
        random_regular_graph(8, d=3, seed=7, weighted=True),
        erdos_renyi_graph(8, p=0.5, seed=11),
        erdos_renyi_graph(7, p=0.55, seed=19, weighted=True),
    ],
)
def test_p1_analytical_matches_statevector(graph: Graph) -> None:
    diag = maxcut_cost_diagonal(graph)
    test_points = [(0.13, 0.29), (0.61, 0.37), (1.17, 0.52), (2.05, 1.11)]
    for gamma, beta in test_points:
        ana = qaoa_p1_expectation_analytical(graph, gamma, beta)
        sv = qaoa_expectation(diag, [gamma], [beta], graph.num_nodes)
        assert math.isclose(ana, sv, abs_tol=1e-11)

    if graph.is_unweighted and graph.is_triangle_free():
        for gamma, beta in test_points:
            tf = qaoa_p1_triangle_free_unweighted(graph, gamma, beta)
            sv = qaoa_expectation(diag, [gamma], [beta], graph.num_nodes)
            assert math.isclose(tf, sv, abs_tol=1e-11)


def test_p1_triangle_free_edge_rejects_invalid_graphs() -> None:
    with pytest.raises(ValueError, match="triangles"):
        qaoa_p1_triangle_free_unweighted(complete_graph(3), 0.5, 0.3)
    with pytest.raises(ValueError, match="unit edge weights"):
        qaoa_p1_triangle_free_unweighted(ring_graph(4, weight=2.0), 0.5, 0.3)

    # Single edge formula matches sum over all edges.
    g = complete_graph(4)
    gamma, beta = 0.61, 0.37
    total = sum(
        qaoa_p1_edge_expectation_analytical(g, u, v, gamma, beta) for u, v, _ in g.edges
    )
    assert math.isclose(total, qaoa_p1_expectation_analytical(g, gamma, beta), abs_tol=1e-12)


def test_p1_farhi_regular_guarantees() -> None:
    # d=2 (ring): max ratio 3/4 at gamma=pi/4, beta=pi/8.
    r2 = qaoa_p1_regular_triangle_free_edge(2, 0.25 * math.pi, 0.125 * math.pi)
    assert math.isclose(r2, 0.75, abs_tol=1e-12)

    # d=3 triangle-free: max ratio 1/2 + 1/(3*sqrt(3)) ~= 0.692450.
    g_opt = math.atan(1.0 / math.sqrt(2.0))
    r3 = qaoa_p1_regular_triangle_free_edge(3, g_opt, 0.125 * math.pi)
    assert math.isclose(r3, 0.5 + 1.0 / (3.0 * math.sqrt(3.0)), abs_tol=1e-12)


def test_autograd_matches_finite_differences() -> None:
    g = random_regular_graph(6, d=3, seed=3, weighted=True)
    diag = maxcut_cost_diagonal(g)
    gammas = torch.tensor([0.33, 0.71], dtype=torch.float64, requires_grad=True)
    betas = torch.tensor([0.44, 0.21], dtype=torch.float64, requires_grad=True)
    val = qaoa_expectation_tensor(diag, gammas, betas, g.num_nodes)
    val.backward()
    assert gammas.grad is not None and betas.grad is not None

    eps = 1e-6
    for i in range(2):
        g_np = gammas.detach().numpy().copy()
        b_np = betas.detach().numpy().copy()
        g_np[i] += eps
        f_plus = qaoa_expectation(diag, g_np, b_np, g.num_nodes)
        g_np[i] -= 2.0 * eps
        f_minus = qaoa_expectation(diag, g_np, b_np, g.num_nodes)
        fd = (f_plus - f_minus) / (2.0 * eps)
        assert math.isclose(float(gammas.grad[i].item()), fd, abs_tol=1e-6)

        g_np = gammas.detach().numpy().copy()
        b_np = betas.detach().numpy().copy()
        b_np[i] += eps
        f_plus = qaoa_expectation(diag, g_np, b_np, g.num_nodes)
        b_np[i] -= 2.0 * eps
        f_minus = qaoa_expectation(diag, g_np, b_np, g.num_nodes)
        fd = (f_plus - f_minus) / (2.0 * eps)
        assert math.isclose(float(betas.grad[i].item()), fd, abs_tol=1e-6)


def test_depth_optimization_ring_exact_ratios_and_baselines() -> None:
    # Even ring C_6 has exact QAOA MaxCut optimum (2p + 1) / (2p + 2): 0.75, 5/6, 7/8.
    c6 = ring_graph(6)
    results = optimize_qaoa_depths(c6, depths=(1, 2, 3), num_restarts=6, seed=0, max_iter=50)
    expected_ratios = [0.75, 5.0 / 6.0, 7.0 / 8.0]
    for res, target in zip(results, expected_ratios):
        assert res.approximation_ratio >= target - 1e-3
    assert results[0].p1_analytical_cut is not None
    assert math.isclose(
        results[0].p1_analytical_cut, results[0].expected_cut, abs_tol=1e-10
    )

    # Greedy 1-flip local search always achieves >= 0.5 on positive-weight graphs.
    reg8 = random_regular_graph(8, d=3, seed=42)
    greedy = greedy_local_search(reg8, num_restarts=16, seed=0)
    assert greedy.approximation_ratio >= 0.5 - 1e-12

    reg_res = optimize_qaoa_depths(reg8, depths=(1, 2, 3), num_restarts=5, seed=1, max_iter=45)
    assert reg_res[0].approximation_ratio > 0.68
    assert reg_res[1].approximation_ratio >= reg_res[0].approximation_ratio - 1e-4
    assert reg_res[2].approximation_ratio >= reg_res[1].approximation_ratio - 1e-4


def test_optimize_qaoa_10_and_12_qubit_smoke() -> None:
    g10 = erdos_renyi_graph(10, p=0.45, seed=11)
    r10 = optimize_qaoa(g10, depth=1, num_restarts=2, seed=0, max_iter=25)
    assert r10.approximation_ratio > 0.5

    g12 = random_regular_graph(12, d=3, seed=12)
    exact12 = solve_maxcut_exact(g12)
    r12 = optimize_qaoa(g12, depth=1, num_restarts=2, seed=0, max_iter=20, exact_result=exact12)
    assert r12.approximation_ratio > 0.68
    assert r12.p1_analytical_cut is not None
    assert math.isclose(r12.p1_analytical_cut, r12.expected_cut, abs_tol=1e-10)


def test_run_benchmark_markdown_contract() -> None:
    report = run_benchmark()
    assert isinstance(report, str)
    heading_lines = [line for line in report.splitlines() if line.startswith("#")]
    assert len(heading_lines) >= 2
    for line in heading_lines:
        assert line.startswith("### "), f"Disallowed heading level: {line!r}"
    lower = report.lower()
    assert "cpu statevector" in lower
    assert "not quantum hardware" in lower
