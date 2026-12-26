# Barren Plateaus, Variational Quantum Compiling, and Quantum Circuit Born Machines

## Scope and Honest Labeling

All results in this document come from **exact single-threaded CPU statevector simulation** using PyTorch (`torch.complex128` / `torch.float64`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) and NumPy. No quantum hardware measurements, QPU noise calibration data, or finite-shot sampling estimates are reported here.

Implementation: [`src/quantum_sim_lab/variational_compiling.py`](../../src/quantum_sim_lab/variational_compiling.py)  
Tests: [`tests/test_variational_compiling.py`](../../tests/test_variational_compiling.py)

## Mathematical Formulation

### 1. Barren-Plateau Gradient-Variance Scaling (McClean et al. 2018; Cerezo et al. 2021)

Consider a parameterized brickwork circuit acting on $|0\rangle^{\otimes n}$:

1. Optional fixed initial tilt $R_y(\pi/4)^{\otimes n}$ (following McClean et al., *Nature Communications* **9**, 4812 (2018)) so the initial state does not sit on a coordinate pole of $Z$.
2. For each layer $\ell \in \{0, \dots, L-1\}$, independent random-axis single-qubit rotations $R_{a_{\ell,q}}(\theta_{\ell,q})$ with $a_{\ell,q} \sim \mathrm{Uniform}(\{X, Y, Z\})$ and $\theta_{\ell,q} \sim \mathrm{Uniform}([0, 2\pi))$, followed by alternating nearest-neighbor $\mathrm{CZ}$ entanglers (even pairs for even $\ell$, odd pairs for odd $\ell$).
3. One final random-axis rotation layer $R_{a_{L,q}}(\theta_{L,q})$ so the last entangling layer is observable in the computational basis.

We probe the partial derivative with respect to the first parameter $\theta_0 \equiv \theta_{0,0}$ via exact PyTorch autograd (cross-checked in unit tests against the exact parameter-shift rule $\frac{1}{2}[C(\theta_0 + \tfrac{\pi}{2}) - C(\theta_0 - \tfrac{\pi}{2})]$) for two cost functions:

- **Global cost:**
  $$C_G(\theta) = 1 - |\langle 0^{\otimes n} | U(\theta) | 0^{\otimes n} \rangle|^2, \qquad O_G = I - |0\rangle\langle 0|^{\otimes n}.$$
- **Local cost:**
  $$C_L(\theta) = 1 - \frac{1}{n} \sum_{i=0}^{n-1} \langle Z_i \rangle, \qquad O_L = I - \frac{1}{n} \sum_{i=0}^{n-1} Z_i.$$
  (This equals $2\,C_L^{\mathrm{Cerezo}}$ where $C_L^{\mathrm{Cerezo}} = 1 - \frac{1}{n}\sum_i \langle |0\rangle\langle 0|_i \rangle$, so variances differ only by a constant factor of $4$ and share identical decay slopes/exponents.)

For a circuit where the sub-circuit $U_R$ following the probed gate forms a Haar 2-design on dimension $d = 2^n$, averaging over $a_{0,0} \in \{X, Y, Z\}$ after $R_y(\pi/4)|0\rangle$ yields $\mathbb{E}_P[\mathrm{Tr}(A^2)] = \frac{1}{2}\mathbb{E}_P[1 - \langle P \rangle^2] = \frac{1}{3}$ where $A = \frac{i}{2}[P, \rho_L]$, giving the exact Haar 2-design variances:

$$\mathrm{Var}_{\mathrm{Haar}}\!\left[\frac{\partial C_G}{\partial \theta_0}\right] = \frac{1}{3}\,\frac{1 - d^{-1}}{d^2 - 1} = \Theta\!\left(4^{-n}\right), \qquad \mathrm{Var}_{\mathrm{Haar}}\!\left[\frac{\partial C_L}{\partial \theta_0}\right] = \frac{1}{3}\,\frac{d / n}{d^2 - 1} = \Theta\!\left(\frac{1}{n\,2^n}\right).$$

By contrast, at **shallow constant depth** $L = O(1)$ (Cerezo et al., *Nature Communications* **12**, 1791 (2021)), the forward lightcone of qubit $0$ in $C_L$ has constant width so $\mathrm{Var}[\partial C_L / \partial \theta_0] = O(n^{-2})$, whereas $C_G$ still collapses exponentially in $n$.

### 2. Variational Quantum State & Unitary Compiling (Khatri et al. 2019)

For a normalized pure target state $|\psi_t\rangle$ and a hardware-efficient ansatz state $|\psi(\theta)\rangle$ built from $R_y\text{--}R_z$ layers and linear-chain $\mathrm{CNOT}(q, q+1)$ entanglers:

- **Fidelity:** $F(\theta) = |\langle \psi_t | \psi(\theta) \rangle|^2$.
- **Overlap loss (infidelity):** $L_{\mathrm{ov}}(\theta) = 1 - F(\theta)$.
- **Pure-state squared Hilbert-Schmidt distance:**
  $$D_{\mathrm{HS}}^2(|\psi\rangle\langle\psi|, |\psi_t\rangle\langle\psi_t|) = \mathrm{Tr}\!\left[(|\psi\rangle\langle\psi| - |\psi_t\rangle\langle\psi_t|)^2\right] = 2\bigl(1 - F(\theta)\bigr).$$

For a target unitary $V \in U(2^n)$, the module also implements the Hilbert-Schmidt Test (HST) loss (Khatri et al., *Quantum* **3**, 140 (2019)):

$$C_{\mathrm{HST}}(U, V) = 1 - \frac{|\mathrm{Tr}(V^\dagger U)|^2}{d^2}, \qquad F_{\mathrm{avg}} = \frac{d\,(1 - C_{\mathrm{HST}}) + 1}{d + 1}.$$

Target states benchmarked:
- Bell ($n=2$): $\frac{1}{\sqrt{2}}(|00\rangle + |11\rangle)$.
- GHZ ($n=3, 4$): $\frac{1}{\sqrt{2}}(|0^{\otimes n}\rangle + |1^{\otimes n}\rangle)$.
- W ($n=3, 4$): $\frac{1}{\sqrt{n}} \sum_{q=0}^{n-1} |1_q\rangle$ (big-endian single-excitation superposition).

### 3. Quantum Circuit Born Machine (QCBM) with Multi-Scale MMD Loss (Liu & Wang 2018; Benedetti et al. 2019)

A QCBM encodes a discrete probability distribution $p_\theta(x) = |\langle x | \psi(\theta) \rangle|^2$ over bitstrings $x \in \{0, 1\}^n$. Training minimizes the exact squared Maximum Mean Discrepancy (MMD) against target distribution $q$:

$$\mathrm{MMD}^2(p_\theta, q) = (p_\theta - q)^\top K (p_\theta - q) \ge 0,$$

using a multi-scale Gaussian RBF kernel $K(x, y) = \frac{1}{|S|} \sum_{\sigma \in S} \exp\!\left(-\frac{d(x,y)^2}{2\sigma^2}\right)$:

- **Bimodal 4-qubit target:** normalized mixture of two discrete Gaussians centered at $c \in \{3, 12\}$ ($\sigma = 1.25$) over integers $\{0, \dots, 15\}$, trained with `metric="integer"` and bandwidths $(0.5, 1.0, 2.0, 4.0)$.
- **Bars-and-Stripes (BAS) $2\times 2$ target (4 qubits):** uniform distribution over the $6$ valid $2\times 2$ BAS bitstrings $\{0000, 0011, 0101, 1010, 1100, 1111\}$ (probability $1/6$ each, $0$ on the remaining $10$), trained with `metric="hamming"` (where Hamming distance equals squared Euclidean distance on $\{0, 1\}^n$) and bandwidths $(0.25, 0.5, 1.0, 2.0)$.

Trained models are compared to the uniform baseline $u(x) = 2^{-n}$ via:
- Total variation distance: $\mathrm{TV}(p, q) = \frac{1}{2}\sum_x |p_x - q_x|$.
- Forward KL divergence: $D_{\mathrm{KL}}(q \| p) = \sum_{x: q_x > 0} q_x \ln\!\left(\frac{q_x}{\max(p_x, \varepsilon)}\right)$ with $\varepsilon = 10^{-12}$.

## Benchmark Results (CPU Statevector Simulation)

Verbatim output of `python -m quantum_sim_lab.variational_compiling` (`OMP_NUM_THREADS=1`, single-threaded CPU):

### Simulation Setup (CPU Statevector Simulation)

- **Backend:** Exact single-threaded CPU statevector simulation (`PyTorch complex128/float64`, `NumPy`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`). No quantum hardware measurements or finite-shot noise are simulated.
- **Barren-plateau ansatz:** Random Pauli rotation brickwork (`R_y(pi/4)` tilt + alternating even/odd `CZ` layers + final single-qubit layer, `384` paired instances per `(n, depth)`). Global cost `C_G = 1 - |<0|U|0>|^2`, local cost `C_L = 1 - (1/n) sum_i <Z_i>`.
- **Compiling & QCBM ansatz:** Hardware-efficient `Ry-Rz` layers with `CNOT` entanglers (linear chain for state/unitary compiling, ring for QCBM), optimized with exact autograd `L-BFGS`.

### Barren-Plateau Scaling Summary (`log Var[dC/dtheta_0]` vs `n`)

| Depth | Cost | Exp Slope `d ln(Var)/dn` | Base `e^{slope}` | Exp `R^2` | Log-Log Exp | Poly `R^2` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | global | -0.9495 | 0.3869 | 0.9983 | -4.0100 | 0.9653 |
| 1 | local | -0.4490 | 0.6383 | 0.9609 | -1.9672 | 0.9999 |
| 2 | global | -1.1263 | 0.3242 | 0.9967 | -4.7522 | 0.9619 |
| 2 | local | -0.4496 | 0.6379 | 0.9451 | -1.9751 | 0.9887 |
| 4 | global | -1.1655 | 0.3118 | 0.9970 | -4.8645 | 0.9416 |
| 4 | local | -0.4867 | 0.6147 | 0.9369 | -2.1559 | 0.9966 |
| 12 | global | -1.2647 | 0.2823 | 0.9992 | -5.3180 | 0.9578 |
| 12 | local | -0.5612 | 0.5705 | 0.9529 | -2.4684 | 0.9994 |

### Barren-Plateau Gradient Variance Samples (`n in {2, 4, 6, 8}`)

| Depth | Cost | `n` | `Mean[dC/dtheta_0]` | `Var[dC/dtheta_0] +/- SE` | Time (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | global | 2 | -2.592e-03 | 2.176e-02 +/- 1.95e-03 | 17.1 |
| 1 | global | 4 | -1.946e-03 | 3.371e-03 +/- 5.10e-04 | 24.7 |
| 1 | global | 6 | +1.033e-03 | 4.151e-04 +/- 1.53e-04 | 82.1 |
| 1 | global | 8 | -1.046e-03 | 7.795e-05 +/- 2.50e-05 | 372.2 |
| 1 | local | 2 | -1.361e-04 | 5.322e-02 +/- 4.01e-03 | 10.5 |
| 1 | local | 4 | -1.747e-03 | 1.379e-02 +/- 1.11e-03 | 38.4 |
| 1 | local | 6 | +4.800e-03 | 6.070e-03 +/- 5.33e-04 | 104.6 |
| 1 | local | 8 | -2.545e-04 | 3.507e-03 +/- 2.93e-04 | 467.3 |
| 2 | global | 2 | -3.798e-03 | 2.101e-02 +/- 1.69e-03 | 42.5 |
| 2 | global | 4 | +2.103e-04 | 1.702e-03 +/- 3.36e-04 | 49.4 |
| 2 | global | 6 | +7.509e-04 | 2.637e-04 +/- 9.69e-05 | 161.0 |
| 2 | global | 8 | +2.884e-04 | 2.145e-05 +/- 8.70e-06 | 528.9 |
| 2 | local | 2 | -2.547e-03 | 4.979e-02 +/- 3.97e-03 | 20.1 |
| 2 | local | 4 | -1.089e-03 | 1.060e-02 +/- 8.25e-04 | 36.8 |
| 2 | local | 6 | +1.225e-03 | 6.398e-03 +/- 4.85e-04 | 171.3 |
| 2 | local | 8 | +3.373e-04 | 2.940e-03 +/- 2.01e-04 | 629.6 |
| 4 | global | 2 | -1.648e-03 | 1.687e-02 +/- 1.30e-03 | 25.9 |
| 4 | global | 4 | -8.730e-04 | 1.864e-03 +/- 2.68e-04 | 61.6 |
| 4 | global | 6 | -7.418e-04 | 2.177e-04 +/- 5.04e-05 | 230.1 |
| 4 | global | 8 | -2.600e-04 | 1.458e-05 +/- 4.43e-06 | 918.0 |
| 4 | local | 2 | -8.445e-03 | 5.164e-02 +/- 4.00e-03 | 27.1 |
| 4 | local | 4 | +5.522e-04 | 9.878e-03 +/- 7.19e-04 | 74.3 |
| 4 | local | 6 | -1.507e-03 | 4.583e-03 +/- 3.27e-04 | 137.1 |
| 4 | local | 8 | -3.925e-04 | 2.601e-03 +/- 1.98e-04 | 633.2 |
| 12 | global | 2 | -9.474e-03 | 1.585e-02 +/- 1.12e-03 | 63.8 |
| 12 | global | 4 | -4.054e-05 | 1.463e-03 +/- 2.68e-04 | 197.8 |
| 12 | global | 6 | +2.624e-04 | 9.395e-05 +/- 1.34e-05 | 540.0 |
| 12 | global | 8 | +1.507e-04 | 8.629e-06 +/- 1.52e-06 | 1829.9 |
| 12 | local | 2 | -1.644e-02 | 4.185e-02 +/- 3.32e-03 | 49.3 |
| 12 | local | 4 | +3.497e-03 | 6.996e-03 +/- 6.32e-04 | 144.9 |
| 12 | local | 6 | +2.407e-03 | 2.753e-03 +/- 2.01e-04 | 422.4 |
| 12 | local | 8 | -1.406e-03 | 1.355e-03 +/- 9.99e-05 | 1810.9 |

### Variational Quantum State Compiling (CPU Statevector)

| Target | Depth (Params) | Fidelity `F` | Overlap Loss `1-F` | HS Dist^2 `2(1-F)` | Evals | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bell (2q) | 1 (8) | 1.00000000 | 1.110e-16 | 2.220e-16 | 19 | 6071.0 |
| GHZ (3q) | 1 (12) | 1.00000000 | 2.887e-15 | 5.773e-15 | 17 | 162.7 |
| GHZ (4q) | 1 (16) | 1.00000000 | 4.663e-15 | 9.326e-15 | 24 | 437.9 |
| W (3q) | 2 (18) | 1.00000000 | 1.610e-14 | 3.220e-14 | 37 | 899.0 |
| W (4q) | 2 (24) | 1.00000000 | 9.992e-16 | 1.998e-15 | 60 | 1527.7 |
| W (4q) | 3 (32) | 1.00000000 | 3.586e-14 | 7.172e-14 | 82 | 2545.0 |

- **2-qubit unitary HST compiling (`CNOT`, depth=1, 8 params):** `C_HST = 0.000e+00`, average gate fidelity `F_avg = 1.00000000` (10 evals, 296.5 ms).

### QCBM Multi-Scale Gaussian MMD Training vs Uniform Baseline

| Target | Depth (Params) | Metric | `MMD^2` (Unif) | `TV` (Unif) | `KL(q||p)` (Unif) | Time (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Bimodal 4q (c=3,12) | 3 (32) | integer | 2.995e-15 (5.906e-02) | 0.0000 (0.4092) | 0.0000 (0.4495) | 5824.5 |
| BAS 2x2 (4q, 6/16) | 3 (32) | hamming | 2.567e-09 (4.984e-02) | 0.0001 (0.6250) | 0.0001 (0.9808) | 16144.5 |

### Key Observations (CPU Statevector Simulation)

- **Shallow cost locality separation (Cerezo et al. 2021):** At depth `1`, global cost decays with exponential slope `-0.9495` (`R^2=0.9983`) vs local cost `-0.4490` (log-log `R^2=0.9999`); at `n=8`, local gradient variance is `45.0x` larger than global.
- **Deep circuit (depth 12) vs Haar 2-design limit (McClean et al. 2018):** Global cost reaches `slope=-1.2647` (base `0.2823`, `R^2=0.9992`), matching the rank-1 projector Haar 2-design scaling `O(4^{-n})` (`ln(0.25) = -1.3863`; exact `Var_Haar(n=8) = 5.066e-06` vs observed `8.629e-06`). Local cost steepens from `-0.4490` (depth 1) to `-0.5612` (base `0.5705`, `R^2=0.9529`), progressing toward the Haar 2-design scaling `O(1/(n 2^n))` (`Var_Haar(n=8) = 1.628e-04`, still `8.3x` below observed `1.355e-03` because depth 12 only partially scrambles `n=8` local lightcones).
- **State compiling:** Bell (2q) and GHZ (3q, 4q) compile at depth `1` to near machine precision; 4-qubit W compiles at depth `3` to `F = 1.00000000` (`D_HS^2 = 7.172e-14`).
- **QCBM generative modeling:** Bimodal 4q improves TV from `0.4092` -> `0.0000` and KL from `0.4495` -> `0.0000`; BAS 2x2 improves TV from `0.6250` -> `0.0001` and KL from `0.9808` -> `0.0001`.

## Analysis

- **Empirical confirmation of cost-function-dependent barren plateaus:** At $L = 1$, `local` cost obeys an almost exact $n^{-2}$ power law (log-log exponent `-1.9672`, $R^2 = 0.9999$) because the constant-width lightcone leaves $\partial \langle Z_i \rangle / \partial \theta_0 = 0$ outside qubit $0$'s neighborhood. Over the same circuits, `global` cost already decays exponentially (slope `-0.9495`, $R^2 = 0.9983$).
- **Convergence to Haar 2-design limits:** At $L = 12$, `global` variance closely tracks the exact formula $\frac{1}{3}\frac{1 - d^{-1}}{d^2 - 1}$: at $n=2$ (`1.585e-02` vs `1.667e-02`), $n=4$ (`1.463e-03` vs `1.225e-03`), $n=6$ (`9.395e-05` vs `8.013e-05`), and $n=8$ (`8.629e-06` vs `5.066e-06`). For `local` cost, $n=2$ already matches Haar (`4.185e-02` vs `4.444e-02`), whereas $n=8$ (`1.355e-03` vs `1.628e-04`) remains $8.3\times$ above Haar because 12 layers of alternating single-axis Pauli rotations and 1D $\mathrm{CZ}$ gates only partially scramble across an 8-qubit chain.
- **Note on Bell (2q) wall-clock timing:** The `6071.0 ms` reported for the first `L-BFGS` optimization includes one-time PyTorch autograd/BLAS initialization overhead; subsequent optimizations with the same code path (`GHZ (3q)`, `CNOT (2q)`) finish in `162.7–296.5 ms`.
- **QCBM precision:** With exact statevector probabilities and multi-scale RBF MMD loss, a depth-3 ring-`CNOT` QCBM (32 parameters) matches both smooth bimodal integer distributions (`TV = 0.0000`, `KL = 0.0000`) and sparse combinatorial 2x2 BAS support (`TV = 0.0001`, `KL = 0.0001`).

## References

1. J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, and H. Neven, "Barren plateaus in quantum neural network training landscapes," *Nature Communications* **9**, 4812 (2018).
2. M. Cerezo, A. Sone, T. Volkoff, L. Cincio, and P. J. Coles, "Cost function dependent barren plateaus in shallow parametrized quantum circuits," *Nature Communications* **12**, 1791 (2021).
3. S. Khatri, R. LaRose, A. Poremba, L. Cincio, A. T. Sornborger, and P. J. Coles, "Quantum-assisted quantum compiling," *Quantum* **3**, 140 (2019).
4. J.-G. Liu and L. Wang, "Differentiable learning of quantum circuit Born machines," *Phys. Rev. A* **98**, 062324 (2018).
5. M. Benedetti, D. Garcia-Pintos, O. Perdomo, V. Leyton-Ortega, Y. Nam, and A. Perdomo-Ortiz, "A generative modeling approach for benchmarking and training shallow quantum circuits," *npj Quantum Information* **5**, 45 (2019).

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_variational_compiling.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m quantum_sim_lab.variational_compiling
```
