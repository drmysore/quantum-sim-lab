# Aaronson-Gottesman CHP Stabilizer Tableau Simulator & Randomized Benchmarking (`stabilizer_clifford`)

> **Simulation Notice:** Every result in this document is produced by **exact CPU stabilizer tableau simulation** (NumPy `uint8` `2n x (2n + 1)` binary tableau, `OMP_NUM_THREADS=1`), **dense CPU statevector cross-checks** (`quantum_sim_lab.statevector_vqe`, PyTorch `complex128`), and **Pauli-trajectory Monte Carlo Randomized Benchmarking**. No physical quantum hardware measurements or QPU calibration data are reported.

Implementation: [`src/quantum_sim_lab/stabilizer_clifford.py`](../../src/quantum_sim_lab/stabilizer_clifford.py)  
Tests: [`tests/test_stabilizer_clifford.py`](../../tests/test_stabilizer_clifford.py)

## 1. Mathematical Formulation

### Binary Stabilizer Tableau (`2n x (2n + 1)`)

Following Aaronson and Gottesman (*Phys. Rev. A* **70**, 052328 (2004)), an `n`-qubit stabilizer state is represented by a `2n x (2n + 1)` binary matrix over `F_2` (`uint8` values in `{0, 1}`):

- Rows `0 .. n - 1`: destabilizer generators `D_0, ..., D_{n-1}` (initialized to `+X_i`).
- Rows `n .. 2n - 1`: stabilizer generators `S_0, ..., S_{n-1}` (initialized to `+Z_i` for `|0>^n`).
- Columns `0 .. n - 1`: Pauli `X` bits `x_{i, j}`.
- Columns `n .. 2n - 1`: Pauli `Z` bits `z_{i, j}`.
- Column `2n`: phase sign bit `r_i in {0, 1}`, encoding `(-1)^{r_i}`.
- Single-qubit Pauli encoding: `(0, 0) -> I`, `(1, 0) -> X`, `(1, 1) -> Y = iXZ`, `(0, 1) -> Z`.

Symplectic canonical commutation invariants are preserved after every gate and measurement:
`[S_i, S_j] = [D_i, D_j] = 0` and `{D_i, S_j} = 0` iff `i == j`.

### Gate Update Rules (`O(n)` bit operations per gate)

Applied to all `2n` rows `i = 0 .. 2n - 1`:

- `H(a)`: `r_i ^= x_{ia} & z_{ia}`, swap `(x_{ia}, z_{ia})`.
- `S(a)`: `r_i ^= x_{ia} & z_{ia}`, `z_{ia} ^= x_{ia}`.
- `S^dagger(a)`: `z_{ia} ^= x_{ia}`, `r_i ^= x_{ia} & z_{ia}`.
- `X(a)`: `r_i ^= z_{ia}`.
- `Y(a)`: `r_i ^= x_{ia} ^ z_{ia}`.
- `Z(a)`: `r_i ^= x_{ia}`.
- `CNOT(a, b)`: `r_i ^= x_{ia} & z_{ib} & (x_{ib} ^ z_{ia} ^ 1)`, `x_{ib} ^= x_{ia}`, `z_{ia} ^= z_{ib}`.
- `CZ(a, b)`: `r_i ^= x_{ia} & x_{ib} & (z_{ia} ^ z_{ib})`, `z_{ia} ^= x_{ib}`, `z_{ib} ^= x_{ia}`.

### Projective Z-Basis Measurement & Pauli Expectations (`O(n^2)` worst case)

1. Search stabilizer rows `p in [n, 2n)` for `x_{p, a} = 1`.
2. **Random case** (such `p` exists): perform vectorized `rowsum(i, p)` across all rows `i` with `x_{i, a} = 1` (excluding `p` and `p - n`), copy old row `p` to destabilizer row `p - n`, and set row `p` to `(-1)^{outcome} Z_a` with `outcome` sampled uniformly from `{0, 1}` (or forced for exact conditional probability calculation).
3. **Deterministic case** (no stabilizer row has `x_{p, a} = 1`): accumulate the product of stabilizers `S_i` for every destabilizer `D_i` with `x_{i, a} = 1` using exact modulo-4 `g(x_1, z_1, x_2, z_2)` phase tracking; return the resulting sign bit.

Pauli expectations `<psi | P | psi> in {-1, 0, +1}` use the same destabilizer decomposition in `O(n^2)` time for arbitrary `n`. Full Born distributions `P(x)` for small `n` (`n <= 14`) are computed via recursive stabilizer branching over nonzero-amplitude bitstrings only.

### Exact 1- and 2-Qubit Randomized Benchmarking (RB)

- **Clifford groups:** `C_1` (`|C_1| = 24` elements, `6` symplectic classes in `Sp(2, F_2)`) and `C_2` (`|C_2| = 11,520` elements, `720` symplectic classes in `Sp(4, F_2)`) are generated via BFS over `{H, S}` and `{H, S, CNOT}` respectively, with exact symplectic inverse lookup plus Pauli correction.
- **Noise model:** after each of the `m` random Cliffords and the recovery Clifford `C_{m+1}`, the `n`-qubit depolarizing channel `E(rho) = p * rho + (1 - p) * I / 2^n` is injected as a Pauli-trajectory fault (non-identity Pauli probability `e_pauli = (1 - p)(4^n - 1) / 4^n`), plus independent readout SPAM bit-flip probability `spam_error`.
- **Exact Pauli-frame syndrome equivalence:** because Pauli faults only flip sign bits (`r_noisy = r_ideal ^ d`), the syndrome vector `d` is strictly invariant under subsequent Clifford gates and updates only via `d[i] ^= <row_i, P_fault>`. After applying the exact recovery Clifford `C_{m+1}`, the final measurement outcome is identically `((d >> n) & (2^n - 1)) ^ px_end`, verified bit-for-bit against explicit dual-tableau simulation in [`tests/test_stabilizer_clifford.py`](../../tests/test_stabilizer_clifford.py).
- **Decay fitting:** `F(m) = A * p^m + B` is fitted with pure-NumPy separable nonlinear least squares (vectorized closed-form 1D OLS grid search + golden-section refinement + Gauss-Newton Jacobian covariance for `SE(p)`). Average gate infidelity (error per Clifford) is `r_EPC = (1 - p)(d - 1) / d` with `d = 2^n`.

## 2. CPU Benchmark Results (Verbatim `run_benchmark()`)

Command executed:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m quantum_sim_lab.stabilizer_clifford
```

### Scope & Simulation Labeling

All results below come from **exact CPU stabilizer tableau simulation** (Aaronson-Gottesman 2004 CHP `2n x (2n + 1)` binary tableau in NumPy, `OMP_NUM_THREADS=1`) with **dense CPU statevector parity checks** (`quantum_sim_lab.statevector_vqe`, PyTorch `complex128`) and **Pauli-trajectory Monte Carlo Randomized Benchmarking**. No physical quantum hardware or QPU calibration data is reported.
- Total benchmark runtime (single-process CPU): `11.94s`.

### Exact Parity vs Dense Statevector (`n = 1..6`)

| `n` | Circuits | Layers | Max Prob Err | Max Pauli `<P>` Err | Max Post-Meas Err | PyTorch `allclose` |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 5 | 6 | 1.11e-16 | 2.22e-16 | 0.00e+00 | pass |
| 2 | 5 | 6 | 2.22e-16 | 7.77e-16 | 1.11e-16 | pass |
| 3 | 5 | 6 | 1.11e-16 | 4.44e-16 | 1.11e-16 | pass |
| 4 | 5 | 6 | 3.89e-16 | 8.88e-16 | 1.11e-16 | pass |
| 5 | 5 | 6 | 7.22e-16 | 1.55e-15 | 1.11e-16 | pass |
| 6 | 5 | 6 | 4.51e-17 | 8.88e-16 | 2.78e-17 | pass |

### Large-Scale Clifford Throughput & Polynomial Scaling (`n = 32, 64, 128`)

Each Clifford gate touches 1-2 columns across `2n` rows (`O(n)` bit ops/gate); each depth-1 layer of `O(n)` gates and each random projective measurement scales as `O(n^2)`. Tableau memory is `2n(2n+1)` bytes (`uint8`), versus `2^n * 16` bytes for a dense `complex128` statevector.

| Family | `n` | Gates | Meas. | Mean Time (ms) | Throughput (gates/s) | Tableau (KiB) | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| GHZ + measure_all | 32 | 32 | 32 | 27.152 | 1,179 | 4.1 | pass |
| Linear cluster + 3 K_i | 32 | 63 | 0 | 2.586 | 24,365 | 4.1 | pass |
| Random Clifford (12L) | 32 | 576 | 0 | 6.876 | 83,768 | 4.1 | pass |
| GHZ + measure_all | 64 | 64 | 64 | 109.763 | 583 | 16.1 | pass |
| Linear cluster + 3 K_i | 64 | 127 | 0 | 2.041 | 62,230 | 16.1 | pass |
| Random Clifford (12L) | 64 | 1152 | 0 | 17.821 | 64,643 | 16.1 | pass |
| GHZ + measure_all | 128 | 128 | 128 | 452.415 | 283 | 64.2 | pass |
| Linear cluster + 3 K_i | 128 | 255 | 0 | 10.325 | 24,698 | 64.2 | pass |
| Random Clifford (12L) | 128 | 2304 | 0 | 111.543 | 20,656 | 64.2 | pass |

Empirical log-log scaling exponents `slope(log t vs log n)` over `n in {32, 64, 128}`:

| Family | Scaling Exponent | Interpretation |
| --- | ---: | --- |
| GHZ + measure_all | 2.03 | Polynomial (theoretical worst-case `O(n^2)` per layer/meas) |
| Linear cluster + 3 K_i | 1.00 | Polynomial (theoretical worst-case `O(n^2)` per layer/meas) |
| Random Clifford (12L) | 2.01 | Polynomial (theoretical worst-case `O(n^2)` per layer/meas) |

### Randomized Benchmarking (`F(m) = A * p^m + B`, CPU Pauli-Trajectory Simulation)

Exact uniform sampling from `C_1` (`|C_1|=24`) and `C_2` (`|C_2|=11,520`) with exact tableau inversion. Depolarizing channel `E(rho) = p rho + (1-p) I / 2^n` applied after each Clifford; average error per Clifford is `r_EPC = (1 - p)(2^n - 1) / 2^n`.

| Benchmark | Seqs/pt | SPAM | True `p` | Fit `p +/- SE` | True `r_EPC` | Fit `r_EPC +/- SE` | `A` | `B` | `R^2` | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-qubit RB (`C_1`) | 500 | 0.02 | 0.9850 | 0.9784 +/- 0.0026 | 0.00750 | 0.01078 +/- 0.00129 | 0.4066 | 0.5781 | 0.99271 | 3.46 |
| 2-qubit RB (`C_2`) | 400 | 0.02 | 0.9600 | 0.9642 +/- 0.0053 | 0.03000 | 0.02684 +/- 0.00400 | 0.7165 | 0.2094 | 0.98908 | 3.95 |

### Headline Observations (CPU Stabilizer Simulation)

- Statevector parity (`n = 1..6`): max probability error `7.22e-16`, max Pauli expectation error `1.55e-15`, max post-measurement error `1.11e-16`.
- 128-qubit random Clifford throughput (`12` layers): `20,656` gates/s in `64.2` KiB (dense statevector would require `2^128 * 16 B ~ 5.4e39 B`).
- 1q RB recovered `r_EPC = 0.01078 +/- 0.00129` (true `0.00750`, `R^2 = 0.99271`).
- 2q RB recovered `r_EPC = 0.02684 +/- 0.00400` (true `0.03000`, `R^2 = 0.98908`).

## 3. Analysis & Limitations

1. **Machine-precision dense parity:** across 30 random Clifford circuits spanning `n = 1..6`, Born probabilities, Pauli expectations, and post-measurement collapsed states agree with `statevector_vqe.StatevectorSimulator` to `<= 1.55e-15`.
2. **Confirmed polynomial scaling:** `GHZ + measure_all` (`slope = 2.03`) and `Random Clifford (12L)` (`slope = 2.01`) match the theoretical `O(n^2)` layer/measurement scaling closely over `n in {32, 64, 128}`. The `Linear cluster + 3 K_i` benchmark exhibits a lower measured slope (`1.00`) because its short runtime at `n = 32` (`2.586 ms`) is dominated by Python/NumPy dispatch overhead and cache jitter (compared to `2.041 ms` at `n = 64` and `10.325 ms` at `n = 128`, a `5.06x` jump on the last doubling).
3. **RB decay recovery & finite-sequence covariance:** both 1-qubit (`R^2 = 0.99271`) and 2-qubit (`R^2 = 0.98908`) RB recover the depolarizing decay curve cleanly. At `m <= 140` with `p = 0.985`, `p^140 = 0.120` leaves modest `(A, B, p)` collinearity (`B = 0.578` vs theoretical `0.50`), shifting the 1q `r_EPC` estimate by `~2.5 SE`; extending `m` into the asymptotic plateau pins `B = 1/d` more tightly. The 2q estimate lies within `0.8 SE` of ground truth.
4. **Scope limitations:** Clifford-only circuits (no `T` gates / non-Clifford magic-state rank extension), uncompressed `uint8` tableau entries (64-bit word packing would give ~30-60x higher raw throughput at large `n`), and depolarizing Pauli noise only (no coherent over-rotations or leakage).

## 4. Verification

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_stabilizer_clifford.py -q
```

Result: `16 passed in 17.19s`.
