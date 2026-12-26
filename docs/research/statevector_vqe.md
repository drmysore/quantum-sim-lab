# Statevector & Density-Matrix Simulation with Variational Quantum Eigensolver (VQE)

## Scope and Honest Labeling

All results in this document come from **exact single-threaded CPU simulation** using PyTorch (`torch.complex128` / `torch.float64`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) and NumPy. No quantum hardware measurements, QPU noise calibration data, or finite-shot sampling estimates are reported here.

Implementation: [`src/quantum_sim_lab/statevector_vqe.py`](../../src/quantum_sim_lab/statevector_vqe.py)  
Tests: [`tests/test_statevector_vqe.py`](../../tests/test_statevector_vqe.py)

## Mathematical Formulation

### Qubit Ordering and Statevector Simulation

Basis states use **big-endian** ordering: qubit $0$ is the most significant bit of $|q_0 q_1 \dots q_{N-1}\rangle$, matching the tensor product order $O_0 \otimes O_1 \otimes \dots \otimes O_{N-1}$.

- Supported single-qubit gates: $X, Y, Z, H$, and parameterized rotations $R_x(\theta), R_y(\theta), R_z(\theta)$ built with `torch.stack` so PyTorch autograd differentiates through gate matrices cleanly.
- Supported two-qubit gates: $\mathrm{CNOT}(c, t)$ and $\mathrm{CZ}(c, t)$ for arbitrary distinct $c \neq t$ (both $c < t$ and $c > t$).
- Expectation value of any Pauli string $P = \bigotimes_{q=0}^{N-1} P_q$ is evaluated out-of-place via tensor-axis contractions in $O(w \cdot 2^N)$ time without forming the $2^N \times 2^N$ matrix, where $w$ is the Pauli weight.

### Density-Matrix Simulation and Kraus Channels

For mixed states $\rho \in \mathbb{C}^{2^N \times 2^N}$, single-qubit noise channels are applied as completely positive trace-preserving (CPTP) maps:

$$\mathcal{E}(\rho) = \sum_k K_k \rho K_k^\dagger, \qquad \sum_k K_k^\dagger K_k = I.$$

For CPU autograd efficiency, each channel is compiled into its exact $4 \times 4$ single-qubit Liouville superoperator $S = \sum_k K_k \otimes K_k^*$ and contracted across the corresponding ket/bra tensor axes:

1. **Depolarizing channel** ($0 \le p \le 1$, maximally mixed parameterization $\mathcal{E}_p(\rho) = (1-p)\rho + p\,\frac{I}{2}$, equivalent to Pauli error probability $p_{\mathrm{Pauli}} = 3p/4$ split equally across $X, Y, Z$):
   $$K_0 = \sqrt{1 - \tfrac{3p}{4}}\,I, \quad K_1 = \sqrt{\tfrac{p}{4}}\,X, \quad K_2 = \sqrt{\tfrac{p}{4}}\,Y, \quad K_3 = \sqrt{\tfrac{p}{4}}\,Z.$$
   At $p = 1$, every single-qubit state maps identically to $I/2$.
2. **Amplitude damping** ($0 \le \gamma \le 1$, energy relaxation $|1\rangle \to |0\rangle$):
   $$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1-\gamma} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & \sqrt{\gamma} \\ 0 & 0 \end{pmatrix}.$$
3. **Phase damping** ($0 \le \gamma \le 1$, pure dephasing):
   $$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1-\gamma} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & 0 \\ 0 & \sqrt{\gamma} \end{pmatrix}.$$

Every evolved density matrix is checked for unit trace ($|\mathrm{Tr}(\rho) - 1|$), Hermiticity ($\|\rho - \rho^\dagger\|_F$), and positive semidefiniteness ($\lambda_{\min}(\rho) \ge -\text{atol}$).

## Benchmark Hamiltonians

### 1. 2-Qubit $\mathrm{H}_2$ Molecular Hamiltonian (STO-3G, $R = 0.735\text{ \AA}$)

Electronic energy Hamiltonian in Hartree (nuclear repulsion energy excluded), using the parity-reduced two-qubit STO-3G coefficients published in the Qiskit Algorithms 0.4.0 tutorial (`tutorials/02_vqe_advanced_options.html`), corresponding to the standard two-qubit Bravyi–Kitaev/parity-tapered molecular hydrogen benchmark (see O'Malley et al., *Phys. Rev. X* **6**, 031007 (2016); Kandala et al., *Nature* **549**, 242–246 (2017)):

$$H_{\mathrm{H}_2} = -1.052373245772859\,II + 0.39793742484318045\,IZ - 0.39793742484318045\,ZI - 0.01128010425623538\,ZZ + 0.18093119978423156\,XX.$$

Exact diagonalization (`torch.linalg.eigh`) gives $E_0 = -1.85727503\text{ Ha}$.

### 2. 4-Qubit Transverse-Field Ising Model (TFIM, OBC)

$$H_{\mathrm{TFIM}} = -J \sum_{i=0}^{N-2} Z_i Z_{i+1} - h \sum_{i=0}^{N-1} X_i, \qquad N = 4,\; J = 1.0,\; h = 1.0.$$

At the critical ratio $h/J = 1$ with open boundary conditions, exact diagonalization yields $E_0 = -4.75877048$, matching the analytical Jordan–Wigner free-fermion sum $-2 \sum_{k=1}^{4} \sin\!\left(\frac{\pi(2k-1)}{18}\right) = -4.75877048$.

## Hardware-Efficient VQE Results (CPU Simulation)

Ansatz: alternating layers of single-qubit $R_y(\theta)$ rotations and linear-chain $\mathrm{CNOT}(q, q+1)$ entanglers, optimized deterministically (`seed=7`) with PyTorch `LBFGS` (`strong_wolfe`, exact autograd gradients). In noisy runs, single-qubit depolarizing noise $\mathcal{E}_p$ is applied to the active qubit after every $R_y$ gate and to both qubits after every $\mathrm{CNOT}$.

| Problem | Layers (Params) | Depol. `p` | Exact `E_0` | VQE `E` | `E - E_0` | Purity `Tr(rho^2)` | Ideal `E(theta*)` | Evals | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H2 (2q, STO-3G, R=0.735 A) | 1 (4) | 0.000 | -1.85727503 | -1.85727503 | +7.994e-15 | 1.000000 | -1.85727503 | 17 | 69.1 |
| H2 (2q, STO-3G, R=0.735 A) | 1 (4) | 0.005 | -1.85727503 | -1.84445423 | +1.282e-02 | 0.970122 | -1.85726514 | 33 | 216.2 |
| H2 (2q, STO-3G, R=0.735 A) | 1 (4) | 0.020 | -1.85727503 | -1.80695732 | +5.032e-02 | 0.887470 | -1.85711167 | 27 | 529.8 |
| H2 (2q, STO-3G, R=0.735 A) | 1 (4) | 0.050 | -1.85727503 | -1.73617894 | +1.211e-01 | 0.749673 | -1.85618476 | 27 | 599.9 |
| TFIM (4q, J=1, h=1, OBC) | 3 (16) | 0.000 | -4.75877048 | -4.75877048 | +2.309e-14 | 1.000000 | -4.75877048 | 55 | 1998.0 |
| TFIM (4q, J=1, h=1, OBC) | 3 (16) | 0.005 | -4.75877048 | -4.48473392 | +2.740e-01 | 0.837052 | -4.75708565 | 130 | 11873.9 |
| TFIM (4q, J=1, h=1, OBC) | 3 (16) | 0.020 | -4.75877048 | -3.77592825 | +9.828e-01 | 0.513525 | -4.71953011 | 41 | 3967.8 |
| TFIM (4q, J=1, h=1, OBC) | 3 (16) | 0.050 | -4.75877048 | -2.71953300 | +2.039e+00 | 0.235784 | -4.66683390 | 35 | 2144.1 |

### Density-Matrix Kraus Channel Verification (2-Qubit Bell State)

| Channel | CPTP `||sum K^dag K - I||_F` | `|Tr(rho)-1|` | `||rho-rho^dag||_F` | `lambda_min` | Purity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depolarizing (p=0.05) | 0.00e+00 (pass) | 1.11e-16 | 0.00e+00 | 2.44e-02 | 0.860880 |
| Amplitude damping (gamma=0.10) | 1.11e-16 (pass) | 4.44e-16 | 0.00e+00 | 2.23e-03 | 0.828100 |
| Phase damping (gamma=0.10) | 1.11e-16 (pass) | 3.33e-16 | 0.00e+00 | 0.00e+00 | 0.905000 |

## Analysis

- **Exact noiseless recovery:** On 2-qubit $\mathrm{H}_2$ (1 layer, 4 params) and critical 4-qubit TFIM (3 layers, 16 params), CPU autograd VQE matches `torch.linalg.eigh` to machine precision ($8.0 \times 10^{-15}\text{ Ha}$ and $2.3 \times 10^{-14}$), far below chemical accuracy ($1.6 \times 10^{-3}\text{ Ha}$).
- **Noise resilience of parameters vs. expectation values:** Even at $p = 0.05$ per gate, where the 4-qubit TFIM purity collapses to `0.235784` and the noisy energy rises by `+2.039`, evaluating the *same* optimal parameters $\theta^*$ noiselessly yields `-4.66683390` (within `0.092` of $E_0$). This illustrates the known phenomenon that depolarizing noise primarily contracts expectation values toward $\mathrm{Tr}(H)/2^N$ while largely preserving the location of shallow-circuit variational minima (a foundational motivation for zero-noise extrapolation and other error-mitigation methods).
- **Channel validity:** All three Kraus channels preserve CPTP completeness, unit trace, Hermiticity, and positive semidefiniteness to $\le 4.44 \times 10^{-16}$.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_statevector_vqe.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m quantum_sim_lab.statevector_vqe
```
