# 1D Matrix Product State (MPS) Simulation and Quantum Error Mitigation (ZNE & PEC)

This note documents the mathematical formulation, implementation, verification, and CPU simulation results for [`mps_qem.py`](../../src/quantum_sim_lab/mps_qem.py). All measurements come from **single-threaded CPU simulation** (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `complex128`), **not** physical quantum hardware measurements.

## 1. 1D Matrix Product State (MPS) Simulator

### Tensor Representation and Canonical Form

An $N$-qubit pure state is stored as a chain of rank-3 site tensors `tensors[i]` of shape $(\chi_{i-1}, 2, \chi_i)$ with boundary bond dimensions $\chi_{-1} = \chi_{N-1} = 1$:

$$|\psi\rangle = \sum_{s_0,\dots,s_{N-1} \in \{0,1\}} A^{[0]}_{s_0} A^{[1]}_{s_1} \cdots A^{[N-1]}_{s_{N-1}} |s_0 \dots s_{N-1}\rangle.$$

Using reduced QR sweeps, `MPS.canonicalize(center)` puts the state in mixed-canonical form:
- Sites $i < c$ are left-isometric: $\sum_s (A^{[i]}_s)^\dagger A^{[i]}_s = I$.
- Sites $i > c$ are right-isometric: $\sum_s B^{[i]}_s (B^{[i]}_s)^\dagger = I$.
- The orthogonality center $c$ carries the full Euclidean norm and exact Schmidt decomposition across cut $\{0,\dots,c\} \mid \{c+1,\dots,N-1\}$.

Because the orthogonality center is tracked incrementally (`self._center`), applying a nearest-neighbor gate on $(q, q+1)$ only sweeps between the current center and the active bond. Placing the center on $(q, q+1)$ guarantees that SVD truncation to bond dimension $\chi_{\max}$ is **$L^2$-optimal** for that single step: $|\langle \psi | \tilde{\psi} \rangle|^2 = 1 - \epsilon$, where $\epsilon = \sum_{k > \chi} s_k^2 / \sum_k s_k^2$ is the relative discarded Schmidt weight.

### Entanglement Entropy and Observables

Across bond $b$ (bipartition $\{0,\dots,b\} \mid \{b+1,\dots,N-1\}$), the normalized singular values $s_k$ of the reshaped center tensor yield the von Neumann entanglement entropy:

$$S(b) = -\sum_k p_k \log_2 p_k, \qquad p_k = s_k^2.$$

Expectation values of Pauli strings (`expectation_pauli_string`, `expectation_z`, `expectation_zz`) and overlaps (`overlap`, `fidelity`) are contracted via $O(N \chi^3)$ transfer matrices without ever materializing a $2^N$ statevector. Exact dense contraction (`to_statevector`) is retained (guarded at `max_qubits=16`) solely for parity verification.

## 2. Quantum Error Mitigation (QEM) on Depolarizing Density Matrices

### Exact Depolarizing Channel

The density-matrix simulator uses the white-noise depolarizing parameterization on a $k$-qubit subsystem $S$ ($d = 2^k$):

$$\mathcal{E}_p(\rho) = (1 - p)\rho + \frac{p}{d^2} \sum_{P \in \mathcal{P}_k} P \rho P = (1 - p)\rho + p \frac{I_S}{d} \otimes \mathrm{Tr}_S(\rho).$$

Using the exact partial-trace identity eliminates the $4^k$ Pauli loop while remaining mathematically identical to the Pauli-twirled channel.

### Zero-Noise Extrapolation (ZNE)

- **Global unitary folding** (`fold_circuit_global`): $U \mapsto U (U^\dagger U)^k$ for odd integers $\lambda = 2k+1$, with deterministic suffix folding for fractional $\lambda \ge 1$.
- **Local gate folding** (`fold_circuit_local`): each noisy gate is folded $g \mapsto g (g^\dagger g)^k$. Under depolarizing noise (which commutes with all unitaries), local folding is exactly equivalent to noise scaling $(1-p) \mapsto (1-p)^\lambda$.
- **Extrapolators**:
  - **Linear (OLS)**: $\hat{E}(0) = \sum_i w_i E(\lambda_i)$ with exact variance amplification $\sum_i w_i^2$.
  - **Richardson**: degree-$(m-1)$ Lagrange interpolation at $\lambda = 0$ with $w_i = \prod_{j\neq i} \frac{-\lambda_j}{\lambda_i - \lambda_j}$ and variance amplification $\sum_i w_i^2$.
  - **Exponential**: log-linear fit $a e^{-c\lambda}$ (default, exact for zero-offset depolarizing decay) or optional offset fit $b + a e^{-c\lambda}$ via coarse log-grid search plus golden-section refinement, with first-order delta-method variance amplification.

When comparing against an unmitigated estimate measured with the **same total shot budget $S$** (split evenly across $m$ ZNE scale factors as $S/m$ shots per scale), ZNE's total variance amplification is $m \sum_i w_i^2$.

### Probabilistic Error Cancellation (PEC)

Because $\sum_{Q \neq I} Q P Q = -P$ for every non-identity $k$-qubit Pauli $P$, the inverse depolarizing channel $\mathcal{E}_p^{-1}$ admits the exact quasi-probability decomposition (QPD):

$$\mathcal{E}_p^{-1}(\rho) = \eta_I \rho + \eta_P \sum_{P \neq I} P \rho P, \qquad \eta_I = \frac{d^2 - p}{d^2(1-p)}, \quad \eta_P = -\frac{p}{d^2(1-p)}.$$

Its 1-norm (sampling overhead per gate) is:

$$\gamma = |\eta_I| + (d^2 - 1)|\eta_P| = \frac{1 + (1 - 2/d^2)p}{1 - p}.$$

Across $L_1$ noisy 1-qubit gates and $L_2$ noisy 2-qubit gates, the total overhead is $\Gamma = \gamma_{1q}^{L_1} \gamma_{2q}^{L_2}$. Sampling each Pauli recovery operator with probability $q_P = |\eta_P|/\gamma$ and multiplying the $\pm 1$ Pauli measurement outcome $o_s$ by $\Gamma \cdot \prod_\ell \mathrm{sgn}(\eta_{P_\ell})$ yields an **unbiased** estimator with exact variance:

$$\mathrm{Var}(\hat{O}_{\text{PEC}}) = \frac{\Gamma^2 - \mu^2}{S}.$$

## 3. Reproducible CPU Benchmark Results

Command:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -c "from quantum_sim_lab.mps_qem import run_benchmark; print(run_benchmark())"
```

### MPS Dense-Statevector Parity Verification

| Circuit | N | Bond dim | Fidelity | Max Amp Err | Entropy Err (bits) | `<Z0Z_{N-1}>` Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GHZ | 4 | 2 | 1.000000000000 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| GHZ | 8 | 2 | 1.000000000000 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| GHZ | 10 | 2 | 1.000000000000 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| Brickwork (d=4) | 6 | 8 | 1.000000000000 | 4.90e-16 | 9.99e-16 | 4.16e-17 |
| Brickwork (d=4) | 8 | 16 | 1.000000000000 | 4.34e-16 | 1.33e-15 | 1.19e-15 |
| Brickwork (d=4) | 10 | 16 | 1.000000000000 | 4.60e-16 | 1.11e-15 | 8.44e-17 |

### MPS Scaling Benchmark: GHZ vs Random Brickwork (N=12..24)

| Circuit | N | chi cap | Peak chi | MPS Params | Dense $2^N$ | Compression | Time (ms) | $S_{\text{mid}}$ (bits) | Cum. Disc. Wt | `<Z0Z_{N-1}>` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GHZ | 12 | 2 | 2 | 88 | 4096 | 46.5x | 8.7 | 1.0000 | 0.00e+00 | 1.0000 |
| Brickwork (d=6) | 12 | 16 | 16 | 2728 | 4096 | 1.5x | 42.5 | 2.4755 | 1.49e-03 | -0.0371 |
| Brickwork (d=6) | 12 | 32 | 32 | 6824 | 4096 | 0.6x | 63.1 | 2.4916 | 1.56e-06 | -0.0359 |
| GHZ | 16 | 2 | 2 | 120 | 65536 | 546.1x | 7.2 | 1.0000 | 0.00e+00 | 1.0000 |
| Brickwork (d=6) | 16 | 16 | 16 | 4776 | 65536 | 13.7x | 33.1 | 2.5391 | 9.03e-04 | -0.0226 |
| Brickwork (d=6) | 16 | 32 | 32 | 15016 | 65536 | 4.4x | 51.6 | 2.5465 | 1.01e-06 | -0.0224 |
| GHZ | 20 | 2 | 2 | 152 | 1048576 | 6898.5x | 16.1 | 1.0000 | 0.00e+00 | 1.0000 |
| Brickwork (d=6) | 20 | 16 | 16 | 6824 | 1048576 | 153.7x | 86.6 | 2.8298 | 4.66e-03 | -0.0314 |
| Brickwork (d=6) | 20 | 32 | 32 | 23208 | 1048576 | 45.2x | 103.9 | 2.8471 | 5.58e-06 | -0.0314 |
| GHZ | 24 | 2 | 2 | 184 | 16777216 | 91180.5x | 18.6 | 1.0000 | 0.00e+00 | 1.0000 |
| Brickwork (d=6) | 24 | 16 | 16 | 8872 | 16777216 | 1891.0x | 101.7 | 2.7737 | 1.01e-02 | -0.0104 |
| Brickwork (d=6) | 24 | 32 | 32 | 31400 | 16777216 | 534.3x | 127.1 | 2.7993 | 2.98e-05 | -0.0104 |

### QEM Exact Bias vs Analytical Variance Overhead

Circuit: 2 qubits, 12 noisy 1q gates (`p_1q=0.015`), 3 noisy 2q gates (`p_2q=0.045`), observable `<Z0 Z1>`, ZNE scales `(1.0, 3.0, 5.0)`. PEC overhead: `Gamma = gamma^L = 1.6905`, variance factor `Gamma^2 = 2.8578`.

| Method | Folding | Estimate | Exact Bias | `|Bias|` | Per-Scale Var Amp | Equal-Shot Var Amp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ideal (no noise) | - | 0.651860 | +0.000000 | 0.000000 | 1.0000x | 1.0000x |
| Unmitigated | - | 0.501791 | -0.150069 | 0.150069 | 1.0000x | 1.0000x |
| ZNE Linear | local | 0.569412 | -0.082448 | 0.082448 | 1.4583x | 4.3750x |
| ZNE Richardson | local | 0.635356 | -0.016503 | 0.016503 | 5.2188x | 15.6562x |
| ZNE Exponential | local | 0.652358 | +0.000499 | 0.000499 | 4.9105x | 14.7316x |
| ZNE Richardson | global | 0.635444 | -0.016416 | 0.016416 | 5.2188x | 15.6562x |
| PEC (exact inverse) | - | 0.651860 | +0.000000 | 0.000000 | 2.8578x | 2.8578x |

### Finite-Shot Bias-Variance Trade-off (Monte Carlo)

Equal total shot budget `S = 3000` across `80` independent trials (ZNE splits `S` evenly as `1000` shots per scale).

| Method | Mean Est | Emp. Bias | Emp. Std | RMSE | Emp. Var Ratio vs Unmit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmitigated | 0.50228 | -0.14958 | 0.01643 | 0.15047 | 1.00x |
| ZNE Linear (local) | 0.57744 | -0.07442 | 0.03363 | 0.08158 | 4.19x |
| ZNE Richardson (local) | 0.63945 | -0.01241 | 0.07172 | 0.07234 | 19.06x |
| ZNE Exponential (local) | 0.66830 | +0.01644 | 0.06387 | 0.06556 | 15.11x |
| PEC (Monte Carlo) | 0.65695 | +0.00509 | 0.02814 | 0.02842 | 2.93x |

### PEC Exponential Overhead Scaling Across Circuit Depth

| Entangling Layers | 1q Gates | 2q Gates | `Gamma` ($\gamma^L$) | Variance Factor ($\gamma^{2L}$) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 1 | 1.19 | 1.42 |
| 2 | 8 | 2 | 1.42 | 2.01 |
| 4 | 16 | 4 | 2.01 | 4.06 |
| 6 | 24 | 6 | 2.86 | 8.17 |
| 8 | 32 | 8 | 4.06 | 16.45 |

## 4. Verification

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_mps_qem.py -q
# 28 passed in 15.69s
```

Tests in [`test_mps_qem.py`](../../tests/test_mps_qem.py) cover mixed-canonical isometry errors, GHZ and Haar-brickwork dense parity up to `N=10`, single-step optimal SVD error identity, truncation monotonicity with `chi`, `N=24` GHZ scaling, exact partial-trace depolarizing channel identity, ZNE unitary folding invariance and local depolarizing scaling equivalence, linear/Richardson/exponential extrapolators, exact QPD inversion, unbiased Monte Carlo PEC variance matching $\Gamma^2$, exponential depth scaling, and `run_benchmark()` heading/honesty invariants.

## 5. Limitations

- **Simulation only**: No real QPU hardware was used; noise is i.i.d. Markovian depolarizing noise without coherent over-rotations, crosstalk, readout asymmetry, or drift.
- **Exact noise knowledge in PEC**: On hardware, imperfect noise characterization introduces residual model-mismatch bias in addition to the exponential $\Gamma^2 = \gamma^{2L}$ sampling overhead.
- **Bounded-$\chi$ MPS bias**: Deep volume-law 1D/2D circuits rapidly exceed tractable bond dimensions; cumulative discarded weight is a diagnostic, not a tight global error bound across non-commuting truncations.
