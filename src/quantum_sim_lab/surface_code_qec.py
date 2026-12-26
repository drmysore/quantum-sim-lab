"""Rotated planar surface code QEC simulation with MWPM and greedy decoders.

All results produced by this module are CPU-side Monte Carlo simulations of
stabilizer Pauli noise (code-capacity and phenomenological), not physical
quantum hardware measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal

import networkx as nx
import numpy as np

ErrorType = Literal["X", "Z"]
DecoderName = Literal["mwpm", "greedy"]

DEFAULT_DISTANCES: tuple[int, ...] = (3, 5, 7)
DEFAULT_ERROR_RATES: tuple[float, ...] = (0.01, 0.03, 0.05, 0.08, 0.11, 0.14)
DEFAULT_PHENOM_RATES: tuple[float, ...] = (0.01, 0.03, 0.05)

_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class BinomialEstimate:
    """Logical error-rate estimate with exact binomial SE and Wilson 95% CI."""

    failures: int
    shots: int
    rate: float
    std_error: float
    ci95_low: float
    ci95_high: float


def binomial_estimate(failures: int, shots: int) -> BinomialEstimate:
    """Compute point estimate, exact binomial standard error, and Wilson 95% CI."""
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    if failures < 0 or failures > shots:
        raise ValueError(f"failures must be in [0, {shots}], got {failures}")
    p = failures / shots
    se = math.sqrt(p * (1.0 - p) / shots)

    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / shots
    center = (p + z2 / (2.0 * shots)) / denom
    half_width = (
        _Z_95
        * math.sqrt((p * (1.0 - p) + z2 / (4.0 * shots)) / shots)
        / denom
    )
    lo = 0.0 if failures == 0 else max(0.0, center - half_width)
    hi = 1.0 if failures == shots else min(1.0, center + half_width)
    return BinomialEstimate(
        failures=failures,
        shots=shots,
        rate=p,
        std_error=se,
        ci95_low=lo,
        ci95_high=hi,
    )


def _gf2_rank(matrix: np.ndarray) -> int:
    """Compute matrix rank over GF(2) via row reduction."""
    mat = (np.asarray(matrix, dtype=np.uint8) & 1).copy()
    rows, cols = mat.shape
    rank = 0
    for col in range(cols):
        pivot = -1
        for r in range(rank, rows):
            if mat[r, col]:
                pivot = r
                break
        if pivot == -1:
            continue
        if pivot != rank:
            mat[[rank, pivot]] = mat[[pivot, rank]]
        below = np.nonzero(mat[rank + 1 :, col])[0] + rank + 1
        if below.size:
            mat[below] ^= mat[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def _mask_to_vec(mask: int, n_bits: int) -> np.ndarray:
    """Convert an integer bitmask to a length-n_bits uint8 binary vector."""
    vec = np.zeros(n_bits, dtype=np.uint8)
    bit = mask
    while bit:
        lsb = bit & -bit
        idx = lsb.bit_length() - 1
        if idx < n_bits:
            vec[idx] = 1
        bit ^= lsb
    return vec


def _log_odds_weight(prob: float) -> float:
    """Return MWPM edge weight ln((1 - p) / p) clamped to a safe positive range."""
    p = min(max(float(prob), 1e-6), 0.5 - 1e-6)
    return math.log((1.0 - p) / p)


@dataclass(frozen=True)
class SectorGraph:
    """Precomputed 2D syndrome decoding graph for a single Pauli error sector."""

    parity_check: np.ndarray
    nx_graph: nx.Graph
    dist_matrix: np.ndarray
    path_masks: list[list[int]]
    boundary_dist: np.ndarray
    boundary_masks: list[int]
    boundary_side: tuple[str, ...]
    internal_edges: int
    boundary_edges: int


def _build_sector_graph(
    parity_check: np.ndarray,
    data_coords: list[tuple[int, int]],
    boundary_axis: Literal["col", "row"],
    distance: int,
) -> SectorGraph:
    """Construct the decoding graph and precompute shortest-path bitmasks.

    For a rotated surface code parity-check matrix, every data qubit flips
    either two stabilizers (internal edge) or one stabilizer (boundary edge).
    """
    n_stabs, n_data = parity_check.shape
    graph = nx.Graph()
    graph.add_nodes_from(range(n_stabs))

    boundary_dist = np.full(n_stabs, np.inf, dtype=np.float64)
    boundary_masks = [0] * n_stabs
    boundary_side = [""] * n_stabs
    internal_edges = 0
    boundary_edges = 0

    for q in range(n_data):
        stabs = np.nonzero(parity_check[:, q])[0]
        if stabs.size == 2:
            u, v = int(stabs[0]), int(stabs[1])
            if not graph.has_edge(u, v):
                graph.add_edge(u, v, weight=1, qubit=q)
            internal_edges += 1
        elif stabs.size == 1:
            u = int(stabs[0])
            r, c = data_coords[q]
            coord = c if boundary_axis == "col" else r
            side = "low" if coord == 0 else "high"
            if coord not in (0, distance - 1):
                raise ValueError(
                    f"Unexpected weight-1 qubit at {(r, c)} for boundary_axis={boundary_axis}"
                )
            if boundary_dist[u] > 1.0:
                boundary_dist[u] = 1.0
                boundary_masks[u] = 1 << q
                boundary_side[u] = side
            boundary_edges += 1
        else:
            raise ValueError(
                f"Expected data qubit {q} to touch 1 or 2 stabilizers, got {stabs.size}"
            )

    if not nx.is_connected(graph):
        raise ValueError("Decoding graph is not connected.")

    dist_matrix = np.full((n_stabs, n_stabs), np.inf, dtype=np.float64)
    path_masks: list[list[int]] = [[0] * n_stabs for _ in range(n_stabs)]

    # Multi-source BFS gives exact unweighted shortest paths and qubit masks.
    all_paths = dict(nx.all_pairs_shortest_path(graph))
    for u in range(n_stabs):
        for v, path in all_paths[u].items():
            dist_matrix[u, v] = float(len(path) - 1)
            mask = 0
            for a, b in zip(path[:-1], path[1:]):
                mask ^= 1 << int(graph.edges[a, b]["qubit"])
            path_masks[u][v] = mask

    # Compute exact shortest paths from every stabilizer to the boundary.
    bgraph = graph.copy()
    bnode = n_stabs
    bgraph.add_node(bnode)
    direct_side = list(boundary_side)
    for u in range(n_stabs):
        if boundary_dist[u] < np.inf:
            q_bdry = boundary_masks[u].bit_length() - 1
            bgraph.add_edge(u, bnode, weight=1, qubit=q_bdry)

    bdry_paths = nx.single_source_shortest_path(bgraph, bnode)
    for u in range(n_stabs):
        path = bdry_paths[u]  # [bnode, exit_stab, ..., u]
        boundary_dist[u] = float(len(path) - 1)
        boundary_side[u] = direct_side[int(path[1])]
        mask = 0
        for a, b in zip(path[:-1], path[1:]):
            mask ^= 1 << int(bgraph.edges[a, b]["qubit"])
        boundary_masks[u] = mask

    return SectorGraph(
        parity_check=parity_check,
        nx_graph=graph,
        dist_matrix=dist_matrix,
        path_masks=path_masks,
        boundary_dist=boundary_dist,
        boundary_masks=boundary_masks,
        boundary_side=tuple(boundary_side),
        internal_edges=internal_edges,
        boundary_edges=boundary_edges,
    )


class RotatedSurfaceCode:
    """Rotated planar surface code ``[[d^2, 1, d]]`` for odd distances ``d >= 3``.

    Layout conventions:
    - Data qubits sit at integer grid points ``(r, c)``, ``0 <= r, c < d``.
    - Interior plaquettes sit at anchor ``(r, c)``, ``0 <= r, c <= d - 2``,
      covering ``{(r,c), (r,c+1), (r+1,c), (r+1,c+1)}``:
      Z-stabilizer if ``(r + c) % 2 == 0``, X-stabilizer if ``(r + c) % 2 == 1``.
    - Weight-2 boundary X-stabilizers sit on top (``r = -1``, even ``c``) and
      bottom (``r = d - 1``, odd ``c``).
    - Weight-2 boundary Z-stabilizers sit on left (``c = -1``, odd ``r``) and
      right (``c = d - 1``, even ``r``).
    - Logical ``X_L`` runs vertically along column 0; logical ``Z_L`` runs
      horizontally along row 0. They intersect at ``(0, 0)``.
    """

    def __init__(self, distance: int) -> None:
        if distance < 3 or distance % 2 == 0:
            raise ValueError(f"distance must be an odd integer >= 3, got {distance}")
        self.distance = int(distance)
        d = self.distance
        self.n_data = d * d
        self.data_coords: list[tuple[int, int]] = [
            (r, c) for r in range(d) for c in range(d)
        ]

        x_rows: list[np.ndarray] = []
        z_rows: list[np.ndarray] = []
        x_coords: list[tuple[int, int]] = []
        z_coords: list[tuple[int, int]] = []

        def _row_for_support(cells: list[tuple[int, int]]) -> np.ndarray:
            row = np.zeros(self.n_data, dtype=np.uint8)
            for rr, cc in cells:
                if 0 <= rr < d and 0 <= cc < d:
                    row[rr * d + cc] = 1
            return row

        # Interior weight-4 plaquettes.
        for r in range(d - 1):
            for c in range(d - 1):
                cells = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
                if (r + c) % 2 == 0:
                    z_rows.append(_row_for_support(cells))
                    z_coords.append((r, c))
                else:
                    x_rows.append(_row_for_support(cells))
                    x_coords.append((r, c))

        # Top and bottom weight-2 X-stabilizers.
        for c in range(d - 1):
            if (-1 + c) % 2 == 1:
                x_rows.append(_row_for_support([(0, c), (0, c + 1)]))
                x_coords.append((-1, c))
            if (d - 1 + c) % 2 == 1:
                x_rows.append(_row_for_support([(d - 1, c), (d - 1, c + 1)]))
                x_coords.append((d - 1, c))

        # Left and right weight-2 Z-stabilizers.
        for r in range(d - 1):
            if (r - 1) % 2 == 0:
                z_rows.append(_row_for_support([(r, 0), (r + 1, 0)]))
                z_coords.append((r, -1))
            if (r + d - 1) % 2 == 0:
                z_rows.append(_row_for_support([(r, d - 1), (r + 1, d - 1)]))
                z_coords.append((r, d - 1))

        self.H_X = np.stack(x_rows, axis=0).astype(np.uint8)
        self.H_Z = np.stack(z_rows, axis=0).astype(np.uint8)
        self.x_stab_coords = x_coords
        self.z_stab_coords = z_coords
        self.n_x_stabs = int(self.H_X.shape[0])
        self.n_z_stabs = int(self.H_Z.shape[0])

        # Logical X_L along column 0, logical Z_L along row 0.
        self.X_L = np.zeros(self.n_data, dtype=np.uint8)
        self.Z_L = np.zeros(self.n_data, dtype=np.uint8)
        for idx in range(d):
            self.X_L[idx * d + 0] = 1
            self.Z_L[0 * d + idx] = 1

        # X errors trigger H_Z (top/bottom boundaries); Z errors trigger H_X (left/right).
        self.x_error_graph = _build_sector_graph(
            self.H_Z, self.data_coords, boundary_axis="row", distance=d
        )
        self.z_error_graph = _build_sector_graph(
            self.H_X, self.data_coords, boundary_axis="col", distance=d
        )

    def _sector_graph(self, error_type: ErrorType) -> SectorGraph:
        if error_type == "X":
            return self.x_error_graph
        if error_type == "Z":
            return self.z_error_graph
        raise ValueError(f"error_type must be 'X' or 'Z', got {error_type!r}")

    def verify_css_invariants(self) -> dict[str, bool]:
        """Verify CSS commutativity, stabilizer ranks, and logical operator algebra."""
        expected_stabs = (self.distance * self.distance - 1) // 2
        rank_x = _gf2_rank(self.H_X)
        rank_z = _gf2_rank(self.H_Z)
        rank_x_plus_xl = _gf2_rank(np.vstack([self.H_X, self.X_L]))
        rank_z_plus_zl = _gf2_rank(np.vstack([self.H_Z, self.Z_L]))

        checks = {
            "stab_count": self.n_x_stabs == expected_stabs and self.n_z_stabs == expected_stabs,
            "css_commute": bool(np.all(((self.H_X @ self.H_Z.T) & 1) == 0)),
            "x_l_commutes_with_hz": bool(np.all(((self.H_Z @ self.X_L) & 1) == 0)),
            "z_l_commutes_with_hx": bool(np.all(((self.H_X @ self.Z_L) & 1) == 0)),
            "logicals_anticommute": bool(((self.X_L @ self.Z_L) & 1) == 1),
            "full_stabilizer_rank": rank_x == expected_stabs and rank_z == expected_stabs,
            "logicals_nontrivial": rank_x_plus_xl == rank_x + 1 and rank_z_plus_zl == rank_z + 1,
        }
        return checks

    def syndrome_x(self, error_z: np.ndarray) -> np.ndarray:
        """Measure X-stabilizer syndrome induced by a binary Z-error vector."""
        return (self.H_X @ (np.asarray(error_z, dtype=np.uint8) & 1)) & 1

    def syndrome_z(self, error_x: np.ndarray) -> np.ndarray:
        """Measure Z-stabilizer syndrome induced by a binary X-error vector."""
        return (self.H_Z @ (np.asarray(error_x, dtype=np.uint8) & 1)) & 1

    def _decode_mwpm_from_defects(
        self,
        defects: list[int],
        sector: SectorGraph,
    ) -> np.ndarray:
        """Decode a 2D syndrome using exact MWPM with virtual boundary twins."""
        k = len(defects)
        if k == 0:
            return np.zeros(self.n_data, dtype=np.uint8)

        dist = sector.dist_matrix
        bdist = sector.boundary_dist
        G = nx.Graph()
        # Defect nodes are 0..k-1; virtual boundary twin of i is k+i.
        for i in range(k):
            u = defects[i]
            G.add_edge(i, k + i, weight=float(bdist[u]))
        for i in range(k):
            u = defects[i]
            for j in range(i + 1, k):
                v = defects[j]
                G.add_edge(i, j, weight=float(dist[u, v]))
                G.add_edge(k + i, k + j, weight=0.0)

        matching = nx.algorithms.matching.min_weight_matching(G, weight="weight")
        mask = 0
        for a, b in matching:
            if a > b:
                a, b = b, a
            if a < k and b < k:
                mask ^= sector.path_masks[defects[a]][defects[b]]
            elif a < k and b >= k:
                mask ^= sector.boundary_masks[defects[a]]
            # Boundary-boundary pairs carry zero weight and no qubit correction.
        return _mask_to_vec(mask, self.n_data)

    def _decode_greedy_from_defects(
        self,
        defects: list[int],
        sector: SectorGraph,
    ) -> np.ndarray:
        """Decode a 2D syndrome via greedy nearest-neighbor matching."""
        k = len(defects)
        if k == 0:
            return np.zeros(self.n_data, dtype=np.uint8)

        dist = sector.dist_matrix
        bdist = sector.boundary_dist
        candidates: list[tuple[float, int, int, int]] = []
        # Tuple layout: (distance, kind, i, j); kind=0 defect-defect, kind=1 boundary.
        for i in range(k):
            u = defects[i]
            candidates.append((float(bdist[u]), 1, i, -1))
            for j in range(i + 1, k):
                v = defects[j]
                candidates.append((float(dist[u, v]), 0, i, j))
        candidates.sort()

        matched = [False] * k
        remaining = k
        mask = 0
        for _, kind, i, j in candidates:
            if remaining == 0:
                break
            if kind == 1:
                if not matched[i]:
                    matched[i] = True
                    remaining -= 1
                    mask ^= sector.boundary_masks[defects[i]]
            else:
                if not matched[i] and not matched[j]:
                    matched[i] = True
                    matched[j] = True
                    remaining -= 2
                    mask ^= sector.path_masks[defects[i]][defects[j]]
        return _mask_to_vec(mask, self.n_data)

    def decode_mwpm(self, syndrome: np.ndarray, error_type: ErrorType) -> np.ndarray:
        """Decode a 2D syndrome vector for X or Z errors using MWPM."""
        sector = self._sector_graph(error_type)
        defects = [int(i) for i in np.nonzero(np.asarray(syndrome, dtype=np.uint8) & 1)[0]]
        return self._decode_mwpm_from_defects(defects, sector)

    def decode_greedy(self, syndrome: np.ndarray, error_type: ErrorType) -> np.ndarray:
        """Decode a 2D syndrome vector for X or Z errors using greedy nearest-neighbor."""
        sector = self._sector_graph(error_type)
        defects = [int(i) for i in np.nonzero(np.asarray(syndrome, dtype=np.uint8) & 1)[0]]
        return self._decode_greedy_from_defects(defects, sector)

    def decode_mwpm_3d(
        self,
        detector_events: np.ndarray,
        error_type: ErrorType,
        space_weight: float = 1.0,
        time_weight: float = 1.0,
    ) -> np.ndarray:
        """Decode 3D space-time syndrome difference events with exact MWPM."""
        sector = self._sector_graph(error_type)
        t_idx, u_idx = np.nonzero(np.asarray(detector_events, dtype=np.uint8) & 1)
        defects = [(int(t), int(u)) for t, u in zip(t_idx, u_idx)]
        k = len(defects)
        if k == 0:
            return np.zeros(self.n_data, dtype=np.uint8)

        dist = sector.dist_matrix
        bdist = sector.boundary_dist
        G = nx.Graph()
        for i in range(k):
            _, u = defects[i]
            G.add_edge(i, k + i, weight=float(space_weight * bdist[u]))
        for i in range(k):
            ti, ui = defects[i]
            for j in range(i + 1, k):
                tj, uj = defects[j]
                w = space_weight * float(dist[ui, uj]) + time_weight * abs(ti - tj)
                G.add_edge(i, j, weight=w)
                G.add_edge(k + i, k + j, weight=0.0)

        matching = nx.algorithms.matching.min_weight_matching(G, weight="weight")
        mask = 0
        for a, b in matching:
            if a > b:
                a, b = b, a
            if a < k and b < k:
                mask ^= sector.path_masks[defects[a][1]][defects[b][1]]
            elif a < k and b >= k:
                mask ^= sector.boundary_masks[defects[a][1]]
        return _mask_to_vec(mask, self.n_data)

    def decode_greedy_3d(
        self,
        detector_events: np.ndarray,
        error_type: ErrorType,
        space_weight: float = 1.0,
        time_weight: float = 1.0,
    ) -> np.ndarray:
        """Decode 3D space-time syndrome difference events via greedy matching."""
        sector = self._sector_graph(error_type)
        t_idx, u_idx = np.nonzero(np.asarray(detector_events, dtype=np.uint8) & 1)
        defects = [(int(t), int(u)) for t, u in zip(t_idx, u_idx)]
        k = len(defects)
        if k == 0:
            return np.zeros(self.n_data, dtype=np.uint8)

        dist = sector.dist_matrix
        bdist = sector.boundary_dist
        candidates: list[tuple[float, int, int, int]] = []
        for i in range(k):
            ti, ui = defects[i]
            candidates.append((float(space_weight * bdist[ui]), 1, i, -1))
            for j in range(i + 1, k):
                tj, uj = defects[j]
                w = space_weight * float(dist[ui, uj]) + time_weight * abs(ti - tj)
                candidates.append((w, 0, i, j))
        candidates.sort()

        matched = [False] * k
        remaining = k
        mask = 0
        for _, kind, i, j in candidates:
            if remaining == 0:
                break
            if kind == 1:
                if not matched[i]:
                    matched[i] = True
                    remaining -= 1
                    mask ^= sector.boundary_masks[defects[i][1]]
            else:
                if not matched[i] and not matched[j]:
                    matched[i] = True
                    matched[j] = True
                    remaining -= 2
                    mask ^= sector.path_masks[defects[i][1]][defects[j][1]]
        return _mask_to_vec(mask, self.n_data)

    def inject_code_capacity_errors(
        self,
        p: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inject independent X and Z Pauli errors each with probability ``p``."""
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        error_x = (rng.random(self.n_data) < p).astype(np.uint8)
        error_z = (rng.random(self.n_data) < p).astype(np.uint8)
        return error_x, error_z

    def inject_phenomenological_errors(
        self,
        p: float,
        q: float,
        rounds: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Simulate ``rounds`` of independent X/Z data noise and readout noise.

        The final round uses noiseless readout so the cumulative residual after
        correction lies strictly in the code space.
        """
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if not 0.0 <= q <= 1.0:
            raise ValueError(f"q must be in [0, 1], got {q}")
        if rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {rounds}")

        cum_x = np.zeros(self.n_data, dtype=np.uint8)
        cum_z = np.zeros(self.n_data, dtype=np.uint8)
        det_x = np.zeros((rounds, self.n_x_stabs), dtype=np.uint8)
        det_z = np.zeros((rounds, self.n_z_stabs), dtype=np.uint8)
        prev_sx = np.zeros(self.n_x_stabs, dtype=np.uint8)
        prev_sz = np.zeros(self.n_z_stabs, dtype=np.uint8)

        for t in range(rounds):
            cum_x ^= (rng.random(self.n_data) < p).astype(np.uint8)
            cum_z ^= (rng.random(self.n_data) < p).astype(np.uint8)
            sx = (self.H_X @ cum_z) & 1
            sz = (self.H_Z @ cum_x) & 1
            if t < rounds - 1 and q > 0.0:
                sx ^= (rng.random(self.n_x_stabs) < q).astype(np.uint8)
                sz ^= (rng.random(self.n_z_stabs) < q).astype(np.uint8)
            det_x[t] = sx ^ prev_sx
            det_z[t] = sz ^ prev_sz
            prev_sx = sx
            prev_sz = sz

        return cum_x, cum_z, det_x, det_z

    def has_logical_error(self, residual: np.ndarray, error_type: ErrorType) -> bool:
        """Return True if a zero-syndrome residual flips the logical operator."""
        if error_type == "X":
            return bool(((self.Z_L @ residual) & 1) == 1)
        if error_type == "Z":
            return bool(((self.X_L @ residual) & 1) == 1)
        raise ValueError(f"error_type must be 'X' or 'Z', got {error_type!r}")


@dataclass(frozen=True)
class SweepRow:
    """Result record for one (distance, noise_model, decoder, p) Monte Carlo point."""

    distance: int
    noise_model: Literal["code_capacity", "phenomenological"]
    decoder: DecoderName
    p: float
    q: float
    rounds: int
    shots: int
    logical_x: BinomialEstimate
    logical_z: BinomialEstimate
    logical_any: BinomialEstimate


def simulate_code_capacity(
    distance: int,
    p: float,
    shots: int,
    decoder: DecoderName = "mwpm",
    seed: int = 0,
    code: RotatedSurfaceCode | None = None,
) -> SweepRow:
    """Run Monte Carlo code-capacity QEC simulation for one parameter point."""
    sc = code if code is not None else RotatedSurfaceCode(distance)
    if sc.distance != distance:
        raise ValueError(f"code.distance ({sc.distance}) != distance ({distance})")
    if decoder not in ("mwpm", "greedy"):
        raise ValueError(f"decoder must be 'mwpm' or 'greedy', got {decoder!r}")

    rng = np.random.default_rng(seed)
    decode_fn = sc.decode_mwpm if decoder == "mwpm" else sc.decode_greedy
    fail_x = 0
    fail_z = 0
    fail_any = 0

    for _ in range(shots):
        err_x, err_z = sc.inject_code_capacity_errors(p, rng)
        syn_z = sc.syndrome_z(err_x)
        syn_x = sc.syndrome_x(err_z)
        corr_x = decode_fn(syn_z, "X")
        corr_z = decode_fn(syn_x, "Z")
        res_x = err_x ^ corr_x
        res_z = err_z ^ corr_z
        lx = sc.has_logical_error(res_x, "X")
        lz = sc.has_logical_error(res_z, "Z")
        fail_x += int(lx)
        fail_z += int(lz)
        fail_any += int(lx or lz)

    return SweepRow(
        distance=distance,
        noise_model="code_capacity",
        decoder=decoder,
        p=float(p),
        q=0.0,
        rounds=1,
        shots=shots,
        logical_x=binomial_estimate(fail_x, shots),
        logical_z=binomial_estimate(fail_z, shots),
        logical_any=binomial_estimate(fail_any, shots),
    )


def simulate_phenomenological(
    distance: int,
    p: float,
    shots: int,
    q: float | None = None,
    rounds: int | None = None,
    decoder: DecoderName = "mwpm",
    seed: int = 0,
    code: RotatedSurfaceCode | None = None,
) -> SweepRow:
    """Run Monte Carlo multi-round phenomenological QEC simulation."""
    sc = code if code is not None else RotatedSurfaceCode(distance)
    if sc.distance != distance:
        raise ValueError(f"code.distance ({sc.distance}) != distance ({distance})")
    if decoder not in ("mwpm", "greedy"):
        raise ValueError(f"decoder must be 'mwpm' or 'greedy', got {decoder!r}")

    meas_q = float(p if q is None else q)
    n_rounds = int(distance if rounds is None else rounds)
    w_space = _log_odds_weight(p) if p > 0 else 1.0
    w_time = _log_odds_weight(meas_q) if meas_q > 0 else 1.0

    rng = np.random.default_rng(seed)
    decode_fn = sc.decode_mwpm_3d if decoder == "mwpm" else sc.decode_greedy_3d
    fail_x = 0
    fail_z = 0
    fail_any = 0

    for _ in range(shots):
        cum_x, cum_z, det_x, det_z = sc.inject_phenomenological_errors(
            p, meas_q, n_rounds, rng
        )
        corr_x = decode_fn(det_z, "X", space_weight=w_space, time_weight=w_time)
        corr_z = decode_fn(det_x, "Z", space_weight=w_space, time_weight=w_time)
        res_x = cum_x ^ corr_x
        res_z = cum_z ^ corr_z
        lx = sc.has_logical_error(res_x, "X")
        lz = sc.has_logical_error(res_z, "Z")
        fail_x += int(lx)
        fail_z += int(lz)
        fail_any += int(lx or lz)

    return SweepRow(
        distance=distance,
        noise_model="phenomenological",
        decoder=decoder,
        p=float(p),
        q=meas_q,
        rounds=n_rounds,
        shots=shots,
        logical_x=binomial_estimate(fail_x, shots),
        logical_z=binomial_estimate(fail_z, shots),
        logical_any=binomial_estimate(fail_any, shots),
    )


def run_benchmark(
    distances: tuple[int, ...] = DEFAULT_DISTANCES,
    error_rates: tuple[float, ...] = DEFAULT_ERROR_RATES,
    phenom_rates: tuple[float, ...] = DEFAULT_PHENOM_RATES,
    code_capacity_shots: int = 1000,
    phenom_shots: int = 400,
    seed: int = 20261226,
) -> str:
    """Run CPU Monte Carlo surface-code QEC sweeps and return a Markdown report.

    Uses ``### `` headings only and reports exact binomial standard error bands.
    """
    t0 = time.perf_counter()
    codes = {d: RotatedSurfaceCode(d) for d in distances}
    inv_lines: list[str] = []
    for d in distances:
        sc = codes[d]
        checks = sc.verify_css_invariants()
        status = "PASS" if all(checks.values()) else "FAIL"
        inv_lines.append(
            f"| {d} | {sc.n_data} | {sc.n_x_stabs} | {sc.n_z_stabs} | "
            f"{sc.x_error_graph.internal_edges}/{sc.x_error_graph.boundary_edges} | {status} |"
        )

    cc_rows: dict[tuple[int, float, DecoderName], SweepRow] = {}
    for d in distances:
        sc = codes[d]
        for p in error_rates:
            point_seed = seed + d * 10000 + int(round(p * 1000)) * 10
            for decoder in ("mwpm", "greedy"):
                # Same seed for both decoders gives paired noise realizations.
                cc_rows[(d, p, decoder)] = simulate_code_capacity(
                    d, p, code_capacity_shots, decoder=decoder, seed=point_seed, code=sc
                )

    ph_rows: dict[tuple[int, float, DecoderName], SweepRow] = {}
    for d in distances:
        sc = codes[d]
        for p in phenom_rates:
            point_seed = seed + 500000 + d * 10000 + int(round(p * 1000)) * 10
            for decoder in ("mwpm", "greedy"):
                ph_rows[(d, p, decoder)] = simulate_phenomenological(
                    d, p, phenom_shots, q=p, rounds=d, decoder=decoder, seed=point_seed, code=sc
                )

    elapsed = time.perf_counter() - t0

    def _fmt(est: BinomialEstimate) -> str:
        return f"{est.rate:.4f} +/- {est.std_error:.4f}"

    lines = [
        "### Scope & Methodology",
        "",
        "CPU Monte Carlo QEC simulation of the rotated planar surface code `[[d^2, 1, d]]` "
        "using NumPy and NetworkX (`min_weight_matching`), NOT physical quantum hardware measurement.",
        f"- Distances: `{list(distances)}`; code-capacity shots per point: `{code_capacity_shots}`; "
        f"phenomenological (`q = p`, `T = d` rounds) shots per point: `{phenom_shots}`.",
        "- Noise model: independent X and Z Pauli errors each injected at probability `p` "
        "(paired RNG seeds between MWPM and greedy decoders at each `(d, p)` point).",
        "- Error bars: exact binomial standard error `sqrt(p_L (1 - p_L) / N)` on combined "
        "logical failure rate `P(X_L or Z_L)`.",
        f"- Runtime (single-process CPU): `{elapsed:.2f}s`.",
        "",
        "### Code Geometry & CSS Verification",
        "",
        "| d | Data qubits | X stabs | Z stabs | Edges (int/bdry) | CSS checks |",
        "|---:|---:|---:|---:|---:|:---:|",
        *inv_lines,
        "",
        "### Code-Capacity Logical Error Rate: MWPM vs Greedy",
        "",
        "| d | p | MWPM p_L +/- SE | Greedy p_L +/- SE | MWPM p_L(X) | MWPM p_L(Z) | Delta (Greedy-MWPM) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for d in distances:
        for p in error_rates:
            mwpm = cc_rows[(d, p, "mwpm")]
            greedy = cc_rows[(d, p, "greedy")]
            delta = greedy.logical_any.rate - mwpm.logical_any.rate
            lines.append(
                f"| {d} | {p:.2f} | {_fmt(mwpm.logical_any)} | {_fmt(greedy.logical_any)} | "
                f"{mwpm.logical_x.rate:.4f} | {mwpm.logical_z.rate:.4f} | {delta:+.4f} |"
            )

    lines.extend(
        [
            "",
            "### Phenomenological Noise (`q = p`, `T = d` Rounds): MWPM vs Greedy",
            "",
            "| d | p = q | T | MWPM p_L +/- SE | Greedy p_L +/- SE | Delta (Greedy-MWPM) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for d in distances:
        for p in phenom_rates:
            mwpm = ph_rows[(d, p, "mwpm")]
            greedy = ph_rows[(d, p, "greedy")]
            delta = greedy.logical_any.rate - mwpm.logical_any.rate
            lines.append(
                f"| {d} | {p:.2f} | {d} | {_fmt(mwpm.logical_any)} | "
                f"{_fmt(greedy.logical_any)} | {delta:+.4f} |"
            )

    lines.extend(
        [
            "",
            "### Headline Observations (CPU Monte Carlo)",
            "",
        ]
    )
    if 3 in distances and 7 in distances:
        low_p = min(error_rates)
        high_p = max(error_rates)
        mwpm_d3_low = cc_rows[(3, low_p, "mwpm")].logical_any
        mwpm_d7_low = cc_rows[(7, low_p, "mwpm")].logical_any
        mwpm_d3_high = cc_rows[(3, high_p, "mwpm")].logical_any
        mwpm_d7_high = cc_rows[(7, high_p, "mwpm")].logical_any
        greedy_d7_05 = cc_rows.get((7, 0.05, "greedy"))
        mwpm_d7_05 = cc_rows.get((7, 0.05, "mwpm"))
        lines.append(
            f"- Below threshold (code-capacity, `p={low_p:.2f}`): "
            f"MWPM `p_L(d=3)={mwpm_d3_low.rate:.4f} +/- {mwpm_d3_low.std_error:.4f}` vs "
            f"`p_L(d=7)={mwpm_d7_low.rate:.4f} +/- {mwpm_d7_low.std_error:.4f}`."
        )
        lines.append(
            f"- Above threshold (code-capacity, `p={high_p:.2f}`): "
            f"MWPM `p_L(d=3)={mwpm_d3_high.rate:.4f} +/- {mwpm_d3_high.std_error:.4f}` vs "
            f"`p_L(d=7)={mwpm_d7_high.rate:.4f} +/- {mwpm_d7_high.std_error:.4f}`."
        )
        if mwpm_d7_05 is not None and greedy_d7_05 is not None:
            mwpm_est = mwpm_d7_05.logical_any
            greedy_est = greedy_d7_05.logical_any
            lines.append(
                f"- Decoder gap (code-capacity, `d=7`, `p=0.05`): "
                f"MWPM `p_L={mwpm_est.rate:.4f} +/- {mwpm_est.std_error:.4f}` vs "
                f"Greedy `p_L={greedy_est.rate:.4f} +/- {greedy_est.std_error:.4f}`."
            )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
