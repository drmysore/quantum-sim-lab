"""Exact CPU statevector simulation and analytical formulas for QAOA on MaxCut.

Implements the standard Farhi et al. (2014) QAOA ansatz:

    |gamma, beta> = prod_{k=1..p} [exp(-i * beta_k * B) * exp(-i * gamma_k * C)] |+>^n

with diagonal cost Hamiltonian

    C = sum_{(u, v) in E} (w_{uv} / 2) * (I - Z_u Z_v)

and transverse-field mixer B = sum_{j=0..n-1} X_j.

All simulations execute strictly on CPU with single-threaded PyTorch
(torch.set_num_threads(1)) and double-precision complex128 arithmetic.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch


def configure_single_thread() -> None:
    """Force single-threaded CPU execution for reproducible benchmarks."""
    torch.set_num_threads(1)


@dataclass(frozen=True)
class Graph:
    """Undirected weighted simple graph on vertices ``0 .. num_nodes - 1``."""

    num_nodes: int
    edges: tuple[tuple[int, int, float], ...]

    def __post_init__(self) -> None:
        if self.num_nodes < 1:
            raise ValueError(f"num_nodes must be >= 1, got {self.num_nodes}")
        merged: dict[tuple[int, int], float] = {}
        for u, v, w in self.edges:
            ui = int(u)
            vi = int(v)
            wf = float(w)
            if not (0 <= ui < self.num_nodes and 0 <= vi < self.num_nodes):
                raise ValueError(
                    f"Edge ({ui}, {vi}) out of range for num_nodes={self.num_nodes}"
                )
            if ui == vi:
                raise ValueError(f"Self-loops are not supported in MaxCut: ({ui}, {vi})")
            if not math.isfinite(wf):
                raise ValueError(f"Edge weight must be finite, got {wf}")
            key = (ui, vi) if ui < vi else (vi, ui)
            merged[key] = merged.get(key, 0.0) + wf
        canonical = tuple(
            (u, v, w) for (u, v), w in sorted(merged.items()) if w != 0.0
        )
        object.__setattr__(self, "edges", canonical)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def total_weight(self) -> float:
        return float(sum(w for _, _, w in self.edges))

    @property
    def is_unweighted(self) -> bool:
        return all(math.isclose(w, 1.0, rel_tol=0.0, abs_tol=1e-12) for _, _, w in self.edges)

    def adjacency_weights(self) -> list[dict[int, float]]:
        """Return list mapping each vertex to ``{neighbor: weight}``."""
        adj: list[dict[int, float]] = [{} for _ in range(self.num_nodes)]
        for u, v, w in self.edges:
            adj[u][v] = w
            adj[v][u] = w
        return adj

    def neighbors(self, node: int) -> dict[int, float]:
        """Return ``{neighbor: weight}`` for ``node``."""
        out: dict[int, float] = {}
        for u, v, w in self.edges:
            if u == node:
                out[v] = w
            elif v == node:
                out[u] = w
        return out

    def degree(self, node: int) -> int:
        """Return unweighted degree of ``node``."""
        return len(self.neighbors(node))

    def is_triangle_free(self) -> bool:
        """Return True iff the graph contains no 3-cycle."""
        adj = self.adjacency_weights()
        for u, v, _ in self.edges:
            if adj[u].keys() & adj[v].keys():
                return False
        return True

    def is_regular(self) -> int | None:
        """Return common unweighted degree if regular, else None."""
        adj = self.adjacency_weights()
        degrees = {len(nbrs) for nbrs in adj}
        if len(degrees) == 1:
            return next(iter(degrees))
        return None

    def cut_value(self, bitstring: int) -> float:
        """Compute exact MaxCut objective for integer bitstring (LSB = node 0)."""
        total = 0.0
        for u, v, w in self.edges:
            if ((bitstring >> u) ^ (bitstring >> v)) & 1:
                total += w
        return total

    @classmethod
    def from_edges(
        cls,
        num_nodes: int,
        edges: Iterable[tuple[int, int] | tuple[int, int, float]],
    ) -> Graph:
        """Construct a Graph from unweighted ``(u, v)`` or weighted ``(u, v, w)`` tuples."""
        normalized: list[tuple[int, int, float]] = []
        for edge in edges:
            if len(edge) == 2:
                u, v = edge
                normalized.append((int(u), int(v), 1.0))
            elif len(edge) == 3:
                u, v, w = edge
                normalized.append((int(u), int(v), float(w)))
            else:
                raise ValueError(f"Expected edge tuple of length 2 or 3, got {edge}")
        return cls(num_nodes=num_nodes, edges=tuple(normalized))

    @classmethod
    def from_networkx(cls, nx_graph: Any, weight_attr: str = "weight") -> Graph:
        """Construct a Graph from a NetworkX-compatible undirected graph object.

        Does not require NetworkX at import time; arbitrary node labels are
        mapped deterministically to ``0 .. n - 1``.
        """
        if getattr(nx_graph, "is_directed", lambda: False)():
            raise ValueError("MaxCut requires an undirected graph")
        nodes = list(nx_graph.nodes())
        try:
            nodes_sorted = sorted(nodes)
        except TypeError:
            nodes_sorted = nodes
        index_map = {node: idx for idx, node in enumerate(nodes_sorted)}
        edges: list[tuple[int, int, float]] = []
        for u, v, data in nx_graph.edges(data=True):
            w = float(data.get(weight_attr, 1.0)) if isinstance(data, dict) else 1.0
            edges.append((index_map[u], index_map[v], w))
        return cls(num_nodes=len(nodes_sorted), edges=tuple(edges))


def ring_graph(n: int, weight: float = 1.0) -> Graph:
    """Create a cycle graph C_n (or single edge K_2 for n=2)."""
    if n < 2:
        raise ValueError(f"ring_graph requires n >= 2, got {n}")
    if n == 2:
        return Graph.from_edges(2, [(0, 1, weight)])
    return Graph.from_edges(n, [(i, (i + 1) % n, weight) for i in range(n)])


def complete_graph(n: int, weight: float = 1.0) -> Graph:
    """Create the complete graph K_n."""
    if n < 2:
        raise ValueError(f"complete_graph requires n >= 2, got {n}")
    edges = [(u, v, weight) for u in range(n) for v in range(u + 1, n)]
    return Graph.from_edges(n, edges)


def _sample_weights(
    edges: list[tuple[int, int]],
    rng: np.random.Generator,
    weighted: bool,
    weight_range: tuple[float, float],
) -> list[tuple[int, int, float]]:
    if not weighted:
        return [(u, v, 1.0) for u, v in edges]
    low, high = weight_range
    if low >= high:
        raise ValueError(f"weight_range must satisfy low < high, got {weight_range}")
    weights = rng.uniform(low, high, size=len(edges))
    return [(u, v, round(float(w), 6)) for (u, v), w in zip(edges, weights)]


def random_regular_graph(
    n: int,
    d: int = 3,
    seed: int = 0,
    *,
    weighted: bool = False,
    weight_range: tuple[float, float] = (0.5, 2.0),
) -> Graph:
    """Deterministically generate a simple d-regular graph on n vertices.

    Uses the pairing/configuration model with restarts, falling back to a
    canonical circulant graph followed by random double-edge swaps if needed.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if d < 0 or d >= n:
        raise ValueError(f"Degree d must satisfy 0 <= d < n, got d={d}, n={n}")
    if (n * d) % 2 != 0:
        raise ValueError(f"n * d must be even for a d-regular graph, got n={n}, d={d}")
    if d == 0:
        return Graph(num_nodes=n, edges=())

    rng = np.random.default_rng(seed)
    stubs = np.repeat(np.arange(n, dtype=np.int64), d)
    edges_list: list[tuple[int, int]] | None = None

    for _ in range(256):
        perm = rng.permutation(stubs)
        edge_set: set[tuple[int, int]] = set()
        valid = True
        for i in range(0, len(perm), 2):
            u = int(perm[i])
            v = int(perm[i + 1])
            if u == v:
                valid = False
                break
            key = (u, v) if u < v else (v, u)
            if key in edge_set:
                valid = False
                break
            edge_set.add(key)
        if valid:
            edges_list = sorted(edge_set)
            break

    if edges_list is None:
        # Circulant seed guarantees existence whenever n * d is even and d < n.
        edge_set = set()
        half = d // 2
        for u in range(n):
            for step in range(1, half + 1):
                v = (u + step) % n
                edge_set.add((u, v) if u < v else (v, u))
        if d % 2 == 1:
            for u in range(n // 2):
                v = u + n // 2
                edge_set.add((u, v))
        edges_list = sorted(edge_set)
        m = len(edges_list)
        if m >= 2:
            for _ in range(10 * m):
                i, j = rng.choice(m, size=2, replace=False)
                a, b = edges_list[i]
                c, e = edges_list[j]
                if len({a, b, c, e}) < 4:
                    continue
                if rng.random() < 0.5:
                    e1 = (min(a, c), max(a, c))
                    e2 = (min(b, e), max(b, e))
                else:
                    e1 = (min(a, e), max(a, e))
                    e2 = (min(b, c), max(b, c))
                if e1 not in edge_set and e2 not in edge_set:
                    edge_set.remove((a, b))
                    edge_set.remove((c, e))
                    edge_set.add(e1)
                    edge_set.add(e2)
                    edges_list[i] = e1
                    edges_list[j] = e2
            edges_list.sort()

    return Graph.from_edges(n, _sample_weights(edges_list, rng, weighted, weight_range))


def erdos_renyi_graph(
    n: int,
    p: float = 0.5,
    seed: int = 0,
    *,
    weighted: bool = False,
    weight_range: tuple[float, float] = (0.5, 2.0),
) -> Graph:
    """Deterministically generate an Erdos-Renyi G(n, p) graph."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"Edge probability p must be in [0, 1], got {p}")
    rng = np.random.default_rng(seed)
    edges_list: list[tuple[int, int]] = []
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                edges_list.append((u, v))
    return Graph.from_edges(n, _sample_weights(edges_list, rng, weighted, weight_range))


def expected_random_cut(graph: Graph) -> float:
    """Exact expected cut value of a uniformly random bipartition."""
    return 0.5 * graph.total_weight


@dataclass(frozen=True)
class ExactMaxCutResult:
    """Brute-force exact solution of MaxCut on a graph."""

    max_cut: float
    optimal_bitstrings: tuple[int, ...]
    num_states: int
    cost_diag: torch.Tensor


@dataclass(frozen=True)
class LocalSearchResult:
    """Multi-start 1-flip greedy local search MaxCut baseline."""

    best_cut: float
    best_bitstring: int
    approximation_ratio: float
    num_restarts: int


@dataclass(frozen=True)
class QAOAResult:
    """Result of CPU statevector QAOA optimization on MaxCut."""

    graph: Graph
    depth: int
    gammas: np.ndarray
    betas: np.ndarray
    expected_cut: float
    exact_max_cut: float
    approximation_ratio: float
    random_cut: float
    optimal_probability: float
    mode_bitstring: int
    mode_cut: float
    num_evaluations: int
    wall_time_s: float
    p1_analytical_cut: float | None = None


def maxcut_cost_diagonal(
    graph: Graph,
    *,
    dtype: torch.dtype = torch.float64,
    max_qubits: int = 16,
) -> torch.Tensor:
    """Build the exact diagonal vector of C in the computational basis (LSB = qubit 0).

    Entry ``diag[z]`` equals ``C(z) = sum_{(u,v) in E} w_{uv} * 1[z_u != z_v]``.
    """
    n = graph.num_nodes
    if n > max_qubits:
        raise ValueError(
            f"Graph has {n} nodes, exceeding max_qubits={max_qubits} for full statevector simulation"
        )
    num_states = 1 << n
    indices = torch.arange(num_states, dtype=torch.int64)
    diag = torch.zeros(num_states, dtype=dtype)
    for u, v, w in graph.edges:
        diff = ((indices >> u) ^ (indices >> v)) & 1
        diag.add_(diff.to(dtype), alpha=w)
    return diag


def solve_maxcut_exact(
    graph: Graph,
    *,
    max_qubits: int = 16,
    tol: float = 1e-12,
) -> ExactMaxCutResult:
    """Solve MaxCut exactly by enumerating all 2^n diagonal eigenvalues on CPU."""
    cost_diag = maxcut_cost_diagonal(graph, dtype=torch.float64, max_qubits=max_qubits)
    max_val = float(cost_diag.max().item())
    opt_mask = cost_diag >= (max_val - tol)
    opt_indices = torch.nonzero(opt_mask, as_tuple=False).flatten().tolist()
    return ExactMaxCutResult(
        max_cut=max_val,
        optimal_bitstrings=tuple(int(i) for i in opt_indices),
        num_states=int(cost_diag.numel()),
        cost_diag=cost_diag,
    )


def apply_rx_layer(
    state: torch.Tensor,
    beta: float | torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Apply exp(-i * beta * sum_j X_j) to a statevector of shape (2**num_nodes,).

    Supports both Python floats (fast out-of-place buffer path) and scalar
    PyTorch tensors requiring autograd.
    """
    if isinstance(beta, torch.Tensor):
        c = torch.cos(beta)
        s = -1j * torch.sin(beta)
        cur = state
        for q in range(num_nodes):
            hi = 1 << (num_nodes - 1 - q)
            lo = 1 << q
            view = cur.reshape(hi, 2, lo)
            psi0 = view[:, 0, :]
            psi1 = view[:, 1, :]
            new0 = c * psi0 + s * psi1
            new1 = s * psi0 + c * psi1
            cur = torch.stack((new0, new1), dim=1).reshape(-1)
        return cur

    beta_f = float(beta)
    c_f = math.cos(beta_f)
    s_c = complex(0.0, -math.sin(beta_f))
    cur = state.clone()
    for q in range(num_nodes):
        hi = 1 << (num_nodes - 1 - q)
        lo = 1 << q
        view = cur.view(hi, 2, lo)
        psi0 = view[:, 0, :].clone()
        psi1 = view[:, 1, :]
        new0 = c_f * psi0 + s_c * psi1
        new1 = s_c * psi0 + c_f * psi1
        view[:, 0, :] = new0
        view[:, 1, :] = new1
    return cur


def _validate_angles(
    gammas: Sequence[float] | np.ndarray | torch.Tensor,
    betas: Sequence[float] | np.ndarray | torch.Tensor,
) -> int:
    depth = len(gammas)
    if depth < 1:
        raise ValueError("QAOA depth p must be >= 1")
    if len(betas) != depth:
        raise ValueError(
            f"gammas and betas must have the same length, got {depth} and {len(betas)}"
        )
    return depth


def qaoa_statevector(
    cost_diag: torch.Tensor,
    gammas: Sequence[float] | np.ndarray | torch.Tensor,
    betas: Sequence[float] | np.ndarray | torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Simulate the exact QAOA statevector |gamma, beta> on CPU."""
    configure_single_thread()
    depth = _validate_angles(gammas, betas)
    num_states = 1 << num_nodes
    if cost_diag.numel() != num_states:
        raise ValueError(
            f"cost_diag has {cost_diag.numel()} entries, expected {num_states} for {num_nodes} qubits"
        )

    use_torch_angles = isinstance(gammas, torch.Tensor) or isinstance(betas, torch.Tensor)
    amp = 1.0 / math.sqrt(num_states)
    state = torch.full((num_states,), amp, dtype=torch.complex128)

    if use_torch_angles:
        gammas_t = gammas if isinstance(gammas, torch.Tensor) else torch.as_tensor(gammas, dtype=torch.float64)
        betas_t = betas if isinstance(betas, torch.Tensor) else torch.as_tensor(betas, dtype=torch.float64)
        for layer in range(depth):
            phase = torch.exp((-1j * gammas_t[layer]) * cost_diag)
            state = state * phase
            state = apply_rx_layer(state, betas_t[layer], num_nodes)
        return state

    for layer in range(depth):
        g = float(gammas[layer])
        b = float(betas[layer])
        phase = torch.exp((-1j * g) * cost_diag)
        state = state * phase
        state = apply_rx_layer(state, b, num_nodes)
    return state


def qaoa_probabilities(
    cost_diag: torch.Tensor,
    gammas: Sequence[float] | np.ndarray | torch.Tensor,
    betas: Sequence[float] | np.ndarray | torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Return exact computational-basis probabilities |<z|gamma, beta>|^2."""
    state = qaoa_statevector(cost_diag, gammas, betas, num_nodes)
    return state.real.square() + state.imag.square()


def qaoa_expectation(
    cost_diag: torch.Tensor,
    gammas: Sequence[float] | np.ndarray | torch.Tensor,
    betas: Sequence[float] | np.ndarray | torch.Tensor,
    num_nodes: int,
) -> float:
    """Compute exact expectation <gamma, beta| C |gamma, beta> via statevector simulation."""
    probs = qaoa_probabilities(cost_diag, gammas, betas, num_nodes)
    return float(torch.dot(probs, cost_diag).item())


def qaoa_expectation_tensor(
    cost_diag: torch.Tensor,
    gammas: torch.Tensor,
    betas: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Differentiable expectation <gamma, beta| C |gamma, beta> for autograd optimization."""
    state = qaoa_statevector(cost_diag, gammas, betas, num_nodes)
    probs = state.real.square() + state.imag.square()
    return torch.dot(probs, cost_diag)


def qaoa_p1_edge_expectation_analytical(
    graph: Graph,
    u: int,
    v: int,
    gamma: float,
    beta: float,
    *,
    _adj: list[dict[int, float]] | None = None,
) -> float:
    """Exact closed-form p=1 QAOA expected cut contribution of edge (u, v).

    Implements the general weighted edge formula (Farhi et al. 2014;
    Wang, Hadfield, Jiang & Rieffel 2018, Theorem 1; Hadfield 2018):

        <C_{uv}> = (w_{uv} / 2) * (1 - <Z_u Z_v>)

    where, writing a_k = gamma * w_{uk}, b_k = gamma * w_{vk},
    T_{uv} = N(u) intersect N(v), A_{uv} = N(u) \\ (N(v) union {v}),
    B_{uv} = N(v) \\ (N(u) union {u}):

        <Z_u Z_v> = -(1/2) sin(4*beta) sin(gamma*w_{uv})
                      * [prod_{k in N(u)\\{v}} cos(a_k) + prod_{k in N(v)\\{u}} cos(b_k)]
                    + (1/2) sin^2(2*beta)
                      * prod_{k in A_{uv}} cos(a_k) * prod_{k in B_{uv}} cos(b_k)
                      * [prod_{k in T_{uv}} cos(a_k - b_k) - prod_{k in T_{uv}} cos(a_k + b_k)].
    """
    adj = _adj if _adj is not None else graph.adjacency_weights()
    if v not in adj[u]:
        raise ValueError(f"Edge ({u}, {v}) is not present in the graph")
    w_uv = adj[u][v]

    n_u = adj[u]
    n_v = adj[v]
    common = n_u.keys() & n_v.keys()

    cos_u_other = 1.0
    for k, w in n_u.items():
        if k != v:
            cos_u_other *= math.cos(gamma * w)

    cos_v_other = 1.0
    for k, w in n_v.items():
        if k != u:
            cos_v_other *= math.cos(gamma * w)

    sin_4b = math.sin(4.0 * beta)
    sin_2b = math.sin(2.0 * beta)

    term_zy_yz = -0.5 * sin_4b * math.sin(gamma * w_uv) * (cos_u_other + cos_v_other)

    if not common:
        term_yy = 0.0
    else:
        cos_a_only = 1.0
        for k, w in n_u.items():
            if k != v and k not in common:
                cos_a_only *= math.cos(gamma * w)
        cos_b_only = 1.0
        for k, w in n_v.items():
            if k != u and k not in common:
                cos_b_only *= math.cos(gamma * w)
        prod_minus = 1.0
        prod_plus = 1.0
        for k in common:
            ak = gamma * n_u[k]
            bk = gamma * n_v[k]
            prod_minus *= math.cos(ak - bk)
            prod_plus *= math.cos(ak + bk)
        term_yy = 0.5 * (sin_2b * sin_2b) * cos_a_only * cos_b_only * (prod_minus - prod_plus)

    zz = term_zy_yz + term_yy
    return 0.5 * w_uv * (1.0 - zz)


def qaoa_p1_expectation_analytical(
    graph: Graph,
    gamma: float,
    beta: float,
) -> float:
    """Exact closed-form p=1 QAOA MaxCut expectation for any weighted undirected graph."""
    adj = graph.adjacency_weights()
    return float(
        sum(
            qaoa_p1_edge_expectation_analytical(graph, u, v, gamma, beta, _adj=adj)
            for u, v, _ in graph.edges
        )
    )


def qaoa_p1_triangle_free_unweighted(
    graph: Graph,
    gamma: float,
    beta: float,
) -> float:
    """Closed-form p=1 formula specialized to unweighted triangle-free graphs.

    For each edge (u, v) in a triangle-free unweighted graph:
        <C_{uv}> = 1/2 + (1/4) sin(4*beta) sin(gamma) (cos^{d_u - 1}(gamma) + cos^{d_v - 1}(gamma)).
    """
    if not graph.is_unweighted:
        raise ValueError("qaoa_p1_triangle_free_unweighted requires unit edge weights")
    if not graph.is_triangle_free():
        raise ValueError("Graph contains triangles; use qaoa_p1_expectation_analytical instead")
    adj = graph.adjacency_weights()
    sin_4b = math.sin(4.0 * beta)
    sin_g = math.sin(gamma)
    cos_g = math.cos(gamma)
    total = 0.0
    for u, v, _ in graph.edges:
        du = len(adj[u])
        dv = len(adj[v])
        total += 0.5 + 0.25 * sin_4b * sin_g * (cos_g ** (du - 1) + cos_g ** (dv - 1))
    return total


def qaoa_p1_regular_triangle_free_edge(degree: int, gamma: float, beta: float) -> float:
    """Farhi et al. (2014) p=1 expected cut fraction per edge for d-regular triangle-free graphs."""
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}")
    return 0.5 + 0.5 * math.sin(4.0 * beta) * math.sin(gamma) * (math.cos(gamma) ** (degree - 1))


def greedy_local_search(
    graph: Graph,
    *,
    num_restarts: int = 32,
    seed: int = 0,
    exact_max_cut: float | None = None,
) -> LocalSearchResult:
    """Multi-start 1-flip greedy local search baseline for MaxCut.

    At each step, flips the single vertex yielding the largest strictly positive
    cut increase until no improving 1-flip exists.
    """
    if num_restarts < 1:
        raise ValueError(f"num_restarts must be >= 1, got {num_restarts}")
    n = graph.num_nodes
    adj = graph.adjacency_weights()
    rng = np.random.default_rng(seed)

    best_cut = -math.inf
    best_bitstring = 0

    for _ in range(num_restarts):
        bits = rng.integers(0, 2, size=n, dtype=np.int8)
        while True:
            best_gain = 1e-12
            best_v = -1
            for v in range(n):
                bv = bits[v]
                gain = 0.0
                for nbr, w in adj[v].items():
                    if bits[nbr] == bv:
                        gain += w
                    else:
                        gain -= w
                if gain > best_gain:
                    best_gain = gain
                    best_v = v
            if best_v == -1:
                break
            bits[best_v] ^= 1

        bitstring = 0
        for i in range(n):
            if bits[i]:
                bitstring |= 1 << i
        cut = graph.cut_value(bitstring)
        if cut > best_cut:
            best_cut = cut
            best_bitstring = bitstring

    if exact_max_cut is None:
        exact_max_cut = solve_maxcut_exact(graph).max_cut
    ratio = best_cut / exact_max_cut if exact_max_cut > 0 else 1.0
    return LocalSearchResult(
        best_cut=best_cut,
        best_bitstring=best_bitstring,
        approximation_ratio=ratio,
        num_restarts=num_restarts,
    )


def _grid_search_p1_analytical(
    graph: Graph,
    gamma_grid: int = 81,
    beta_grid: int = 41,
) -> tuple[float, float, float]:
    """Find a strong starting point (gamma, beta, value) from the closed-form p=1 formula."""
    if graph.num_edges == 0:
        return 0.0, 0.0, 0.0
    if graph.is_unweighted:
        gamma_max = math.pi
    else:
        max_w = max(abs(w) for _, _, w in graph.edges)
        mean_w = sum(abs(w) for _, _, w in graph.edges) / graph.num_edges
        gamma_max = min(2.0 * math.pi / max(mean_w, 1e-6), 4.0 * math.pi / max(max_w, 1e-6))
    gammas = np.linspace(0.0, gamma_max, gamma_grid)
    betas = np.linspace(0.0, 0.5 * math.pi, beta_grid)

    adj = graph.adjacency_weights()
    best_val = -math.inf
    best_g = 0.25 * math.pi
    best_b = 0.125 * math.pi
    for g in gammas:
        gf = float(g)
        # Precompute edge factors that depend only on gamma for speed.
        c_linear = 0.0
        c_quad = 0.0
        for u, v, w_uv in graph.edges:
            n_u = adj[u]
            n_v = adj[v]
            common = n_u.keys() & n_v.keys()
            cos_u_other = 1.0
            for k, w in n_u.items():
                if k != v:
                    cos_u_other *= math.cos(gf * w)
            cos_v_other = 1.0
            for k, w in n_v.items():
                if k != u:
                    cos_v_other *= math.cos(gf * w)
            c_linear += 0.25 * w_uv * math.sin(gf * w_uv) * (cos_u_other + cos_v_other)
            if common:
                cos_a_only = 1.0
                for k, w in n_u.items():
                    if k != v and k not in common:
                        cos_a_only *= math.cos(gf * w)
                cos_b_only = 1.0
                for k, w in n_v.items():
                    if k != u and k not in common:
                        cos_b_only *= math.cos(gf * w)
                prod_minus = 1.0
                prod_plus = 1.0
                for k in common:
                    ak = gf * n_u[k]
                    bk = gf * n_v[k]
                    prod_minus *= math.cos(ak - bk)
                    prod_plus *= math.cos(ak + bk)
                c_quad -= 0.25 * w_uv * cos_a_only * cos_b_only * (prod_minus - prod_plus)

        base = 0.5 * graph.total_weight
        vals = base + c_linear * np.sin(4.0 * betas) + c_quad * (np.sin(2.0 * betas) ** 2)
        idx = int(np.argmax(vals))
        val = float(vals[idx])
        if val > best_val:
            best_val = val
            best_g = gf
            best_b = float(betas[idx])
    return best_g, best_b, best_val


def _interp_initial_angles(
    prev_gammas: np.ndarray,
    prev_betas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """INTERP heuristic (Zhou et al. 2020) lifting depth p-1 angles to depth p."""
    p_prev = len(prev_gammas)
    p_new = p_prev + 1
    g_pad = np.concatenate(([0.0], prev_gammas, [0.0]))
    b_pad = np.concatenate(([0.0], prev_betas, [0.0]))
    g_new = np.empty(p_new, dtype=np.float64)
    b_new = np.empty(p_new, dtype=np.float64)
    for i in range(1, p_new + 1):
        w_left = (i - 1) / p_prev
        w_right = (p_new - i) / p_prev
        g_new[i - 1] = w_left * g_pad[i - 1] + w_right * g_pad[i]
        b_new[i - 1] = w_left * b_pad[i - 1] + w_right * b_pad[i]
    return g_new, b_new


def _optimize_single_start(
    cost_diag: torch.Tensor,
    num_nodes: int,
    init_gammas: np.ndarray,
    init_betas: np.ndarray,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Maximize QAOA expectation from one starting point using PyTorch L-BFGS."""
    depth = len(init_gammas)
    params = torch.tensor(
        np.concatenate([init_gammas, init_betas]),
        dtype=torch.float64,
        requires_grad=True,
    )
    eval_count = 0

    def closure() -> torch.Tensor:
        nonlocal eval_count
        eval_count += 1
        optimizer.zero_grad()
        loss = -qaoa_expectation_tensor(cost_diag, params[:depth], params[depth:], num_nodes)
        loss.backward()
        return loss

    optimizer = torch.optim.LBFGS(
        [params],
        lr=0.8,
        max_iter=max_iter,
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
        line_search_fn="strong_wolfe",
    )
    optimizer.step(closure)

    if not torch.isfinite(params).all():
        return init_gammas.copy(), init_betas.copy(), qaoa_expectation(
            cost_diag, init_gammas, init_betas, num_nodes
        ), eval_count

    gammas_opt = params[:depth].detach().numpy().copy()
    betas_opt = params[depth:].detach().numpy().copy()
    final_val = qaoa_expectation(cost_diag, gammas_opt, betas_opt, num_nodes)
    eval_count += 1
    return gammas_opt, betas_opt, final_val, eval_count


def optimize_qaoa(
    graph: Graph,
    depth: int,
    *,
    num_restarts: int = 8,
    seed: int = 0,
    max_iter: int = 60,
    prev_result: QAOAResult | None = None,
    cost_diag: torch.Tensor | None = None,
    exact_result: ExactMaxCutResult | None = None,
) -> QAOAResult:
    """Optimize QAOA angles (gamma, beta) at depth ``p`` on CPU via autograd L-BFGS.

    Uses analytical grid initialization at ``p = 1``, the INTERP schedule lift
    when ``prev_result`` is provided at ``depth - 1``, linear annealing ramps,
    and deterministic random restarts.
    """
    configure_single_thread()
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    if num_restarts < 1:
        raise ValueError(f"num_restarts must be >= 1, got {num_restarts}")

    t0 = time.perf_counter()
    if exact_result is None:
        exact_result = solve_maxcut_exact(graph)
    if cost_diag is None:
        cost_diag = exact_result.cost_diag

    rng = np.random.default_rng(seed)
    mean_w = (
        sum(abs(w) for _, _, w in graph.edges) / graph.num_edges
        if graph.num_edges > 0
        else 1.0
    )
    g_scale = 1.0 / max(mean_w, 1e-6)

    starts: list[tuple[np.ndarray, np.ndarray]] = []
    if depth == 1:
        g0, b0, _ = _grid_search_p1_analytical(graph)
        starts.append((np.array([g0]), np.array([b0])))
        if num_restarts >= 2:
            starts.append((np.array([0.5 * g_scale]), np.array([0.39])))
    else:
        if prev_result is not None and prev_result.depth == depth - 1:
            starts.append(_interp_initial_angles(prev_result.gammas, prev_result.betas))
        # Smooth linear-ramp annealing schedule (Zhou et al. 2020).
        t_grid = (np.arange(depth, dtype=np.float64) + 0.5) / depth
        starts.append((0.8 * g_scale * t_grid, 0.5 * (1.0 - t_grid)))
        if num_restarts >= 3:
            starts.append((1.2 * g_scale * t_grid, 0.35 * (1.0 - t_grid)))

    while len(starts) < num_restarts:
        g_rand = rng.uniform(0.05 * g_scale, 1.5 * g_scale, size=depth)
        b_rand = rng.uniform(0.05, 0.45 * math.pi, size=depth)
        starts.append((g_rand, b_rand))
    starts = starts[:num_restarts]

    best_val = -math.inf
    best_gammas = starts[0][0]
    best_betas = starts[0][1]
    total_evals = 0

    for init_g, init_b in starts:
        g_opt, b_opt, val, n_eval = _optimize_single_start(
            cost_diag, graph.num_nodes, init_g, init_b, max_iter=max_iter
        )
        total_evals += n_eval
        if val > best_val:
            best_val = val
            best_gammas = g_opt
            best_betas = b_opt

    probs = qaoa_probabilities(cost_diag, best_gammas, best_betas, graph.num_nodes)
    opt_indices = torch.tensor(exact_result.optimal_bitstrings, dtype=torch.int64)
    opt_prob = float(probs[opt_indices].sum().item())
    mode_bitstring = int(torch.argmax(probs).item())
    mode_cut = float(cost_diag[mode_bitstring].item())

    rand_cut = expected_random_cut(graph)
    approx_ratio = (
        best_val / exact_result.max_cut if exact_result.max_cut > 0 else 1.0
    )
    p1_analytical = (
        qaoa_p1_expectation_analytical(graph, float(best_gammas[0]), float(best_betas[0]))
        if depth == 1
        else None
    )
    wall_time_s = time.perf_counter() - t0

    return QAOAResult(
        graph=graph,
        depth=depth,
        gammas=best_gammas,
        betas=best_betas,
        expected_cut=best_val,
        exact_max_cut=exact_result.max_cut,
        approximation_ratio=approx_ratio,
        random_cut=rand_cut,
        optimal_probability=opt_prob,
        mode_bitstring=mode_bitstring,
        mode_cut=mode_cut,
        num_evaluations=total_evals,
        wall_time_s=wall_time_s,
        p1_analytical_cut=p1_analytical,
    )


def optimize_qaoa_depths(
    graph: Graph,
    depths: Sequence[int] = (1, 2, 3),
    *,
    num_restarts: int = 8,
    seed: int = 0,
    max_iter: int = 60,
) -> list[QAOAResult]:
    """Optimize QAOA sequentially across depths, using INTERP warm-starts."""
    exact_result = solve_maxcut_exact(graph)
    results: list[QAOAResult] = []
    prev: QAOAResult | None = None
    for idx, p in enumerate(depths):
        res = optimize_qaoa(
            graph,
            depth=p,
            num_restarts=num_restarts,
            seed=seed + 100 * idx,
            max_iter=max_iter,
            prev_result=prev,
            exact_result=exact_result,
        )
        results.append(res)
        prev = res
    return results


def run_benchmark() -> str:
    """Run reproducible CPU statevector QAOA MaxCut benchmarks and return Markdown.

    Uses ``### `` headings only so output embeds cleanly inside research notes.
    All numbers come from exact CPU float64/complex128 statevector simulation,
    not quantum hardware measurement.
    """
    configure_single_thread()

    cases: list[tuple[str, Graph]] = [
        ("Ring C_10 (n=10, d=2, unweighted)", ring_graph(10)),
        (
            "3-regular unweighted (n=10, d=3, seed=42)",
            random_regular_graph(10, d=3, seed=42),
        ),
        (
            "3-regular weighted (n=8, d=3, seed=7)",
            random_regular_graph(8, d=3, seed=7, weighted=True, weight_range=(0.5, 2.0)),
        ),
        (
            "Erdos-Renyi (n=10, p=0.45, seed=11)",
            erdos_renyi_graph(10, p=0.45, seed=11),
        ),
        ("Complete K_4 (n=4, triangles)", complete_graph(4)),
    ]

    lines: list[str] = [
        "### QAOA MaxCut Benchmark (CPU Statevector Simulation)",
        "",
        "All results below are exact **CPU statevector simulations** (`torch.complex128`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) — not quantum hardware measurements, shot-sampled runs, or noisy device executions.",
        "",
        "### Analytical p=1 Verification (Closed-Form vs Statevector)",
        "",
        "| Graph | n | |E| | Triangles | (gamma, beta) | Analytical <C> | Statevector <C> | Abs Error |",
        "|---|---:|---:|:---:|:---:|---:|---:|---:|",
    ]

    test_gamma, test_beta = 0.61, 0.37
    max_analytic_err = 0.0
    for name, graph in cases:
        diag = maxcut_cost_diagonal(graph)
        ana = qaoa_p1_expectation_analytical(graph, test_gamma, test_beta)
        sv = qaoa_expectation(diag, [test_gamma], [test_beta], graph.num_nodes)
        err = abs(ana - sv)
        max_analytic_err = max(max_analytic_err, err)
        tri = "no" if graph.is_triangle_free() else "yes"
        lines.append(
            f"| {name} | {graph.num_nodes} | {graph.num_edges} | {tri} | "
            f"({test_gamma:.2f}, {test_beta:.2f}) | {ana:.8f} | {sv:.8f} | {err:.2e} |"
        )

    lines.extend(
        [
            "",
            f"Max absolute error across all {len(cases)} graphs (including weighted and triangle-bearing instances): `{max_analytic_err:.2e}`.",
            "",
            "### Depth Scaling (p=1, 2, 3) vs Random and Greedy Baselines",
            "",
            "| Graph | Exact MaxCut | Random (0.500) | Greedy 1-flip | QAOA p=1 | QAOA p=2 | QAOA p=3 | p=3 P(opt) | p=3 Time (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for idx, (name, graph) in enumerate(cases):
        if graph.num_nodes == 4:
            # Skip K_4 in the scaling table or include cleanly; including is informative!
            restarts = 6
        else:
            restarts = 6
        exact = solve_maxcut_exact(graph)
        greedy = greedy_local_search(
            graph, num_restarts=32, seed=100 + idx, exact_max_cut=exact.max_cut
        )
        res_list = optimize_qaoa_depths(
            graph, depths=(1, 2, 3), num_restarts=restarts, seed=200 + idx, max_iter=50
        )
        r1, r2, r3 = res_list
        lines.append(
            f"| {name} | {exact.max_cut:.3f} | 0.5000 | {greedy.approximation_ratio:.4f} | "
            f"{r1.approximation_ratio:.4f} | {r2.approximation_ratio:.4f} | "
            f"{r3.approximation_ratio:.4f} | {r3.optimal_probability:.4f} | {r3.wall_time_s:.3f} |"
        )

    lines.extend(
        [
            "",
            "### Statevector Scaling (3-Regular Unweighted, p=1 CPU Simulation)",
            "",
            "| n (qubits) | 2^n states | |E| | Exact MaxCut | QAOA p=1 Ratio | p=1 Time (s) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for n in (6, 8, 10, 12):
        g = random_regular_graph(n, d=3, seed=n)
        t0 = time.perf_counter()
        exact = solve_maxcut_exact(g)
        res = optimize_qaoa(
            g, depth=1, num_restarts=3, seed=n, max_iter=35, exact_result=exact
        )
        elapsed = time.perf_counter() - t0
        lines.append(
            f"| {n} | {1 << n} | {g.num_edges} | {exact.max_cut:.1f} | "
            f"{res.approximation_ratio:.4f} | {elapsed:.3f} |"
        )

    lines.append("")
    lines.append(
        "Note: On unweighted even rings C_{2k}, analytical p=1 MaxCut ratio is exactly 0.7500; "
        "on triangle-free 3-regular graphs, Farhi et al. (2014) guarantees 0.6924 at p=1."
    )
    return "\n".join(lines)
