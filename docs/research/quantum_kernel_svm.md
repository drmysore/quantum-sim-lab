# Quantum Kernel SVM — ZZ/IQP Fidelity Kernel, Dual SMO, and Concentration of Measure

## Scope and Honest Labeling

All results in this document come from **exact single-threaded CPU statevector simulations** using PyTorch (`torch.complex128` / `torch.float64`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) and a pure NumPy dual SMO solver with **no `scipy` or `sklearn` dependencies**. They are **not** quantum hardware measurements, finite-shot swap-test / compute-uncompute samples, or noisy QPU evaluations.

Implementation: [`src/quantum_sim_lab/quantum_kernel_svm.py`](../../src/quantum_sim_lab/quantum_kernel_svm.py)  
Tests: [`tests/test_quantum_kernel_svm.py`](../../tests/test_quantum_kernel_svm.py)

## Mathematical Formulation

### ZZ / IQP Quantum Feature Map

Following Havlicek et al. (*Nature* **567**, 209–212, 2019), an input $x \in \mathbb{R}^N$ is embedded into an $N$-qubit pure state via $r$ repetitions of a Hadamard layer and a computational-basis diagonal phase unitary:

$$|\phi(x)\rangle = \left[ D(x)\, H^{\otimes N} \right]^{r} |0\rangle^{\otimes N}, \qquad D(x) = \exp\!\left(i \sum_{j=0}^{N-1} \phi_j(x) Z_j + i \sum_{(j,k) \in E} \phi_{jk}(x) Z_j Z_k\right),$$

with $\phi_j(x) = \alpha x_j$, $\phi_{jk}(x) = \alpha (\pi - x_j)(\pi - x_k)$ (default $\alpha = 1.0$, $r = 2$, and full all-to-all entangling graph $E = \{(j,k): 0 \le j < k < N\}$; `"linear"` and `"circular"` graphs are also supported).

The fast batched encoder evaluates $D(x)$ directly from big-endian $Z$-eigenvalues $s_j = 1 - 2 b_j \in \{+1, -1\}$ and applies $H^{\otimes N}$ via butterfly tensor reshapes. It is cross-validated to $< 10^{-12}$ against an explicit gate-by-gate implementation (`zz_feature_map_statevector_gatelevel`) built on `quantum_sim_lab.statevector_vqe.StatevectorSimulator` using $H$, $R_z(-2\phi_j)$, and $\mathrm{CNOT}(j,k)\,R_z(-2\phi_{jk})_k\,\mathrm{CNOT}(j,k)$.

### Exact Fidelity Kernel and Diagnostics

$$K_{ij} = \left|\langle \phi(x_i) | \phi(x_j) \rangle\right|^2 = \mathrm{Tr}\!\left(\rho(x_i)\,\rho(x_j)\right).$$

Because $K$ is the Gram matrix of pure-state density operators $\rho(x) = |\phi(x)\rangle\langle\phi(x)|$ under the Hilbert-Schmidt inner product, an exact kernel satisfies:

- **Symmetry:** $K_{ij} = K_{ji}$.
- **Positive semidefiniteness (PSD):** $\lambda_{\min}(K) \ge 0$ (verified up to floating-point roundoff $\sim -3 \times 10^{-14}$).
- **Unit diagonal:** $K_{ii} = 1$, with $0 \le K_{ij} \le 1$.

Classical baselines:
- **RBF kernel:** $K_{ij} = \exp(-\gamma \|x_i - x_j\|_2^2)$ with train-scale default $\gamma = \frac{1}{d\,\mathrm{Var}(X_{\text{train}})}$.
- **Linear kernel:** $K_{ij} = x_i^\top x_j$.

### Kernel-Target Alignment (KTA)

For binary labels $y \in \{-1, +1\}^m$ and ideal target kernel $K^* = y y^\top$:

- **Uncentered KTA** (Cristianini et al., *NeurIPS* 2001):
  $$\mathrm{KTA}(K, y) = \frac{\langle K, y y^\top \rangle_F}{\|K\|_F \, \|y y^\top\|_F} = \frac{y^\top K y}{m \, \|K\|_F}.$$
- **Centered KTA** (Cortes, Mohri & Rostamizadeh, *JMLR* 2012): applies the centering projector $H = I - \frac{1}{m}\mathbf{1}\mathbf{1}^\top$ to both $K$ and $y y^\top$ before taking cosine similarity, eliminating trivial bias on imbalanced labels.

### Pure-NumPy Dual Soft-Margin SVM (Two-Threshold SMO)

The dual quadratic program

$$\max_{\alpha \in \mathbb{R}^m}\; \sum_{i=1}^m \alpha_i - \frac{1}{2} \sum_{i,j=1}^m \alpha_i \alpha_j y_i y_j K_{ij} \quad \text{s.t.} \quad 0 \le \alpha_i \le C,\; \sum_{i=1}^m \alpha_i y_i = 0$$

is solved exactly with Keerthi et al. (2001) maximal-violating-pair Sequential Minimal Optimization (SMO) using an $O(m)$ maintained gradient cache $g_i = \sum_j \alpha_j y_j K_{ij}$. Optimality is certified directly via the KKT gap $\max(0, b_{\text{low}} - b_{\text{high}})$ and equality error $|\sum_i \alpha_i y_i|$, and verified against exact primal strong duality on linear kernels.

### Exponential Concentration of Measure

For Haar-random $N$-qubit pure states in Hilbert-space dimension $d = 2^N$, the fidelity $F = |\langle\psi|\phi\rangle|^2$ follows $\mathrm{Beta}(1, d - 1)$ with exact moments:

$$\mathbb{E}[F] = \frac{1}{2^N}, \qquad \mathrm{Var}[F] = \frac{2^N - 1}{2^{2N}(2^N + 1)} \sim 2^{-2N}.$$

As documented by Thanasilp et al. (*Nature Communications* **15**, 5200, 2024), expressive global quantum embeddings induce exponential concentration of off-diagonal kernel values toward $2^{-N}$, requiring exponentially many measurement shots on hardware to distinguish distinct inputs from sampling noise.

## Benchmark Results (Exact CPU Simulation)

Executed with fixed $C = 5.0$ across all kernels and datasets (no test-set tuning). Classical RBF and Linear use train-fitted z-score standardization on all datasets; non-angular classical datasets (`xor_quadrants`, `concentric_circles`) use train-fitted affine scaling into $[0, \pi]$ for the ZZ feature map.

### Quantum vs Classical Kernel SVM Comparison

| Dataset | Kernel | Train Acc | OOS Acc | KTA | cKTA | SVs | KKT Viol. | `lambda_min` | Time (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `quantum_adhoc_2q` | ZZ Quantum (reps=2, full) | 1.000 | 1.000 | +0.254 | +0.412 | 13 | 9.93e-07 | -3.48e-15 | 136.3 |
| `quantum_adhoc_2q` | Classical RBF (gamma=0.500) | 0.767 | 0.600 | +0.078 | +0.120 | 43 | 8.49e-07 | +3.49e-10 | 99.9 |
| `quantum_adhoc_2q` | Classical Linear | 0.650 | 0.425 | +0.057 | +0.057 | 48 | 9.16e-07 | -2.01e-14 | 163.2 |
| `xor_quadrants` | ZZ Quantum (reps=2, full) | 0.875 | 0.867 | +0.170 | +0.371 | 31 | 8.09e-07 | -7.05e-15 | 219.4 |
| `xor_quadrants` | Classical RBF (gamma=0.500) | 1.000 | 1.000 | +0.284 | +0.393 | 10 | 8.59e-07 | +2.93e-13 | 37.8 |
| `xor_quadrants` | Classical Linear | 0.700 | 0.717 | +0.000 | +0.000 | 80 | 9.81e-07 | -2.22e-14 | 85.9 |
| `concentric_circles` | ZZ Quantum (reps=2, full) | 0.950 | 0.950 | +0.164 | +0.278 | 27 | 9.97e-07 | -5.66e-15 | 94.0 |
| `concentric_circles` | Classical RBF (gamma=0.500) | 1.000 | 1.000 | +0.279 | +0.493 | 12 | 9.52e-07 | +3.08e-15 | 68.8 |
| `concentric_circles` | Classical Linear | 0.637 | 0.583 | +0.008 | +0.008 | 75 | 4.86e-07 | -3.08e-14 | 355.4 |

### Concentration-of-Measure Diagnostic (ZZ Feature Map, reps=2, full)

Off-diagonal fidelity statistics over $M = 24$ i.i.d. uniform samples $x \sim \mathrm{Uniform}([0, 2\pi)^N)$ ($276$ unique pairs per $N$). Fitted OLS decay slope of $\log_2(\mathrm{Var}[K_{ij}])$ vs. $N$: **`-1.761`** (Haar-random asymptotic reference: **`-2.000`**).

| `N` | `2^N` | `Mean[K_ij]` | Haar `1/2^N` | `Var[K_ij]` | Haar `Var` | `Var / Haar` | Time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 2.8766e-01 | 2.5000e-01 | 4.7725e-02 | 3.7500e-02 | 1.27x | 0.8 |
| 4 | 16 | 6.8571e-02 | 6.2500e-02 | 4.4083e-03 | 3.4467e-03 | 1.28x | 0.9 |
| 6 | 64 | 1.4883e-02 | 1.5625e-02 | 1.9222e-04 | 2.3663e-04 | 0.81x | 17.4 |
| 8 | 256 | 6.1985e-03 | 3.9062e-03 | 3.6931e-05 | 1.5140e-05 | 2.44x | 18.9 |
| 10 | 1024 | 1.7574e-03 | 9.7656e-04 | 2.6083e-06 | 9.5181e-07 | 2.74x | 63.6 |

## Analysis

- **Inductive bias, not magic speedup:** On `quantum_adhoc_2q`, ZZ Quantum achieves `1.000` OOS accuracy (`KTA = +0.254`, `cKTA = +0.412`, 13 support vectors) vs. Classical RBF `0.600` (`KTA = +0.078`) and Linear `0.425` (`KTA = +0.057`). This margin holds *by construction* because labels were generated from a linear separator in the ZZ Hilbert space ($O = V^\dagger Z^{\otimes 2} V$ with margin gap `0.25`).
- **Classical RBF wins on classical geometry:** On both `xor_quadrants` (RBF `1.000` vs. ZZ `0.867` vs. Linear `0.717`) and radially symmetric `concentric_circles` (RBF `1.000` vs. ZZ `0.950` vs. Linear `0.583`), the classical RBF kernel delivers higher OOS accuracy, higher KTA/cKTA, and fewer support vectors (`10–12` vs. `27–31`). Note that the optimal linear classifier on balanced 4-quadrant XOR has theoretical accuracy `0.75` (capturing 3 of 4 quadrants), matching the observed `0.717`.
- **Exponential concentration constrains scaling:** Off-diagonal variance falls by over four orders of magnitude from `4.7725e-02` at $N=2$ to `2.6083e-06` at $N=10$ (OLS slope `-1.761` in $\log_2$ space, closely tracking the Haar-random `-2.000` scaling). Without bandwidth tuning, projected quantum kernels, or strong problem-specific inductive bias, a finite-shot quantum device requires exponentially many shots to distinguish off-diagonal kernel entries from sampling noise.
- **Exact solver verification:** Every SVM fit across all 9 benchmark runs converged to KKT violation $\le 9.97 \times 10^{-7}$, and every Gram matrix satisfied symmetry and PSD checks to floating-point roundoff ($\lambda_{\min} \ge -3.08 \times 10^{-14}$).

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_quantum_kernel_svm.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m quantum_sim_lab.quantum_kernel_svm
```
