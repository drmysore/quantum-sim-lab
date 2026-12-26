# Rotated Planar Surface Code QEC (`surface_code_qec`)

> **Simulation Notice:** Every result in this document is produced by a **CPU-side Monte Carlo simulation** (`NumPy` + `NetworkX`, `OMP_NUM_THREADS=1`) of Pauli noise on the rotated planar surface code `[[d^2, 1, d]]`. It is **not** a physical quantum hardware measurement.

## 1. Code Construction & Algebraic Invariants

[`RotatedSurfaceCode`](../../src/quantum_sim_lab/surface_code_qec.py) constructs the rotated planar surface code for odd distances `d >= 3` (`d in {3, 5, 7}`):

- **Data qubits:** `d^2` qubits placed at integer coordinates `(r, c)` with `0 <= r, c < d`.
- **Interior stabilizers (weight 4):** anchor `(r, c)` for `0 <= r, c <= d - 2` covers `{(r, c), (r, c+1), (r+1, c), (r+1, c+1)}`, assigned to `Z` if `(r + c) % 2 == 0` and `X` if `(r + c) % 2 == 1`.
- **Boundary stabilizers (weight 2):**
  - `X`-stabilizers on top (`r = -1`, even `c`) and bottom (`r = d - 1`, odd `c`).
  - `Z`-stabilizers on left (`c = -1`, odd `r`) and right (`c = d - 1`, even `r`).
- **Logical operators:** `X_L` acts on column `0` (`d` qubits); `Z_L` acts on row `0` (`d` qubits). They intersect at `(0, 0)`.

Strictly verified in [`tests/test_surface_code_qec.py`](../../tests/test_surface_code_qec.py):

1. CSS commutativity: `H_X @ H_Z^T == 0 (mod 2)`.
2. Logical commutation with stabilizers: `H_Z @ X_L == 0 (mod 2)` and `H_X @ Z_L == 0 (mod 2)`.
3. Logical anti-commutation: `X_L @ Z_L == 1 (mod 2)`.
4. Full GF(2) stabilizer rank `(d^2 - 1) / 2` for both `H_X` and `H_Z`, with `X_L` and `Z_L` strictly outside the stabilizer row spaces.
5. Exhaustive distance checks: MWPM corrects 100% of weight-1 `X` and `Z` errors for `d = 3, 5, 7` and 100% of weight-2 `X` and `Z` errors (`300` pairs per sector) for `d = 5`; `d = 3` exhibits uncorrectable weight-2 errors producing `X_L` and `Z_L`.

## 2. Noise Models & Decoders

- **Code-capacity noise:** single round with perfect syndrome readout; independent `X` and `Z` data-qubit Pauli flips each with probability `p`.
- **Phenomenological noise:** `T = d` rounds with independent `X`/`Z` data flips (`p`) and ancilla readout flips (`q = p`) on rounds `0 .. T - 2`, followed by noiseless final readout (`t = T - 1`) to project residuals strictly into the code space. Detector events are round-to-round syndrome differences `d_t = s_t ^ s_{t-1}`.
- **MWPM decoder:** exact shortest-path distance matrix (multi-source BFS on the 2D stabilizer graph; exact virtual-boundary shortest paths from every stabilizer node to the spatial boundary). Space-time distances for 3D phenomenological decoding use log-odds edge weights `ln((1 - p) / p)` and `ln((1 - q) / q)`. Matching is solved via `networkx.algorithms.matching.min_weight_matching` on `2|D|` nodes (`|D|` defects plus `|D|` virtual boundary twins connected to each other at weight `0`).
- **Greedy nearest-neighbor decoder:** sorts all defect-defect and defect-boundary candidate pairs by weighted graph distance and greedily matches the closest unmatched endpoints (same paired RNG seeds as MWPM).
- **Uncertainty quantification:** exact binomial standard error `SE = sqrt(p_L (1 - p_L) / N)` on combined logical failure probability `P(X_L or Z_L)` (plus Wilson 95% CI available via `binomial_estimate`).

## 3. CPU Monte Carlo Benchmark Results (Verbatim `run_benchmark()`)

Command executed:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -c "from quantum_sim_lab.surface_code_qec import run_benchmark; print(run_benchmark())"
```

### Scope & Methodology

CPU Monte Carlo QEC simulation of the rotated planar surface code `[[d^2, 1, d]]` using NumPy and NetworkX (`min_weight_matching`), NOT physical quantum hardware measurement.
- Distances: `[3, 5, 7]`; code-capacity shots per point: `1000`; phenomenological (`q = p`, `T = d` rounds) shots per point: `400`.
- Noise model: independent X and Z Pauli errors each injected at probability `p` (paired RNG seeds between MWPM and greedy decoders at each `(d, p)` point).
- Error bars: exact binomial standard error `sqrt(p_L (1 - p_L) / N)` on combined logical failure rate `P(X_L or Z_L)`.
- Runtime (single-process CPU): `113.62s`.

### Code Geometry & CSS Verification

| d | Data qubits | X stabs | Z stabs | Edges (int/bdry) | CSS checks |
|---:|---:|---:|---:|---:|:---:|
| 3 | 9 | 4 | 4 | 3/6 | PASS |
| 5 | 25 | 12 | 12 | 15/10 | PASS |
| 7 | 49 | 24 | 24 | 35/14 | PASS |

### Code-Capacity Logical Error Rate: MWPM vs Greedy

| d | p | MWPM p_L +/- SE | Greedy p_L +/- SE | MWPM p_L(X) | MWPM p_L(Z) | Delta (Greedy-MWPM) |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.01 | 0.0020 +/- 0.0014 | 0.0020 +/- 0.0014 | 0.0000 | 0.0020 | +0.0000 |
| 3 | 0.03 | 0.0310 +/- 0.0055 | 0.0320 +/- 0.0056 | 0.0180 | 0.0130 | +0.0010 |
| 3 | 0.05 | 0.0790 +/- 0.0085 | 0.0800 +/- 0.0086 | 0.0420 | 0.0380 | +0.0010 |
| 3 | 0.08 | 0.1590 +/- 0.0116 | 0.1600 +/- 0.0116 | 0.0830 | 0.0830 | +0.0010 |
| 3 | 0.11 | 0.2360 +/- 0.0134 | 0.2400 +/- 0.0135 | 0.1300 | 0.1200 | +0.0040 |
| 3 | 0.14 | 0.3700 +/- 0.0153 | 0.3820 +/- 0.0154 | 0.1970 | 0.2060 | +0.0120 |
| 5 | 0.01 | 0.0010 +/- 0.0010 | 0.0090 +/- 0.0030 | 0.0010 | 0.0000 | +0.0080 |
| 5 | 0.03 | 0.0180 +/- 0.0042 | 0.0580 +/- 0.0074 | 0.0100 | 0.0080 | +0.0400 |
| 5 | 0.05 | 0.0450 +/- 0.0066 | 0.1520 +/- 0.0114 | 0.0170 | 0.0280 | +0.1070 |
| 5 | 0.08 | 0.1570 +/- 0.0115 | 0.2760 +/- 0.0141 | 0.0770 | 0.0850 | +0.1190 |
| 5 | 0.11 | 0.2780 +/- 0.0142 | 0.4280 +/- 0.0156 | 0.1550 | 0.1500 | +0.1500 |
| 5 | 0.14 | 0.3910 +/- 0.0154 | 0.5310 +/- 0.0158 | 0.2200 | 0.2230 | +0.1400 |
| 7 | 0.01 | 0.0000 +/- 0.0000 | 0.0010 +/- 0.0010 | 0.0000 | 0.0000 | +0.0010 |
| 7 | 0.03 | 0.0080 +/- 0.0028 | 0.0320 +/- 0.0056 | 0.0030 | 0.0050 | +0.0240 |
| 7 | 0.05 | 0.0310 +/- 0.0055 | 0.1090 +/- 0.0099 | 0.0150 | 0.0160 | +0.0780 |
| 7 | 0.08 | 0.1650 +/- 0.0117 | 0.2560 +/- 0.0138 | 0.0850 | 0.0840 | +0.0910 |
| 7 | 0.11 | 0.3040 +/- 0.0145 | 0.3950 +/- 0.0155 | 0.1420 | 0.1920 | +0.0910 |
| 7 | 0.14 | 0.4630 +/- 0.0158 | 0.5020 +/- 0.0158 | 0.2600 | 0.2780 | +0.0390 |

### Phenomenological Noise (`q = p`, `T = d` Rounds): MWPM vs Greedy

| d | p = q | T | MWPM p_L +/- SE | Greedy p_L +/- SE | Delta (Greedy-MWPM) |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.01 | 3 | 0.0375 +/- 0.0095 | 0.0300 +/- 0.0085 | -0.0075 |
| 3 | 0.03 | 3 | 0.1400 +/- 0.0173 | 0.1550 +/- 0.0181 | +0.0150 |
| 3 | 0.05 | 3 | 0.2850 +/- 0.0226 | 0.2925 +/- 0.0227 | +0.0075 |
| 5 | 0.01 | 5 | 0.0050 +/- 0.0035 | 0.0525 +/- 0.0112 | +0.0475 |
| 5 | 0.03 | 5 | 0.2000 +/- 0.0200 | 0.3550 +/- 0.0239 | +0.1550 |
| 5 | 0.05 | 5 | 0.4600 +/- 0.0249 | 0.5700 +/- 0.0248 | +0.1100 |
| 7 | 0.01 | 7 | 0.0050 +/- 0.0035 | 0.0425 +/- 0.0101 | +0.0375 |
| 7 | 0.03 | 7 | 0.1600 +/- 0.0183 | 0.3900 +/- 0.0244 | +0.2300 |
| 7 | 0.05 | 7 | 0.5850 +/- 0.0246 | 0.6700 +/- 0.0235 | +0.0850 |

### Headline Observations (CPU Monte Carlo)

- Below threshold (code-capacity, `p=0.01`): MWPM `p_L(d=3)=0.0020 +/- 0.0014` vs `p_L(d=7)=0.0000 +/- 0.0000`.
- Above threshold (code-capacity, `p=0.14`): MWPM `p_L(d=3)=0.3700 +/- 0.0153` vs `p_L(d=7)=0.4630 +/- 0.0158`.
- Decoder gap (code-capacity, `d=7`, `p=0.05`): MWPM `p_L=0.0310 +/- 0.0055` vs Greedy `p_L=0.1090 +/- 0.0099`.

## 4. Key Takeaways & Limitations

1. **Threshold crossings match finite-size surface-code physics:** under code-capacity noise, MWPM crosses between `p = 0.05` and `p = 0.08`–`0.11` (finite-size crossing slightly below the asymptotic `~10.3%` threshold because of small `d`, unweighted path multiplicities, and independent X/Z union `P(X_L or Z_L)`). Under phenomenological noise (`q = p`, `T = d`), curves cross near `p ≈ 0.03`, consistent with the theoretical `~2.9%` phenomenological threshold.
2. **Global matching significantly outperforms greedy matching:** greedy nearest-neighbor strands defects near opposite boundaries when local pairs lock prematurely (up to `+0.1500` higher logical error rate in code-capacity at `d = 5, p = 0.11`, and `+0.2300` in phenomenological noise at `d = 7, p = 0.03`). The tiny `-0.0075` inversion at `d = 3, p = 0.01` phenomenological (`3 / 400` shots) lies within `1 SE`.
3. **Not included here:** circuit-level gate/hook errors, correlated `Y` (depolarizing) decoding via belief propagation or reweighted matching, degeneracy-entropy edge weights, and hardware readout/reset biases.

## 5. Verification

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_surface_code_qec.py -q
```

Result: `26 passed in 22.10s`.
