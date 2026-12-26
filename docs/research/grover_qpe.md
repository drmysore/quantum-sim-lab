# Grover Amplitude Amplification, Exact QFT/IQFT, and Quantum Phase Estimation (QPE)

## Scope and Honest Labeling

All results in this document come from **exact single-threaded CPU statevector simulation** using PyTorch (`torch.complex128` / `torch.float64`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) and NumPy. No physical quantum hardware measurements or finite-shot sampling estimates are reported here.

Implementation: [`src/quantum_sim_lab/grover_qpe.py`](../../src/quantum_sim_lab/grover_qpe.py)  
Tests: [`tests/test_grover_qpe.py`](../../tests/test_grover_qpe.py)

## Mathematical Formulation

Basis states use **big-endian** ordering: qubit $0$ is the most significant bit of $|q_0 q_1 \dots q_{n-1}\rangle$, matching the tensor product order $O_0 \otimes O_1 \otimes \dots \otimes O_{n-1}$.

### 1. Grover Amplitude Amplification

Given a search space of size $N = 2^n$ and a non-empty marked set $S \subseteq \{0, \dots, N-1\}$ of size $M = |S| \ge 1$, the algorithm starts in $|s\rangle = H^{\otimes n}|0\rangle^{\otimes n}$ and repeatedly applies the Grover iterate $G = D O$, where:

- **Phase-flip oracle:** $O|x\rangle = -|x\rangle$ for $x \in S$ and $+|x\rangle$ otherwise.
- **Diffusion operator:** $D = H^{\otimes n}(2|0\rangle\langle 0| - I)H^{\otimes n} = 2|s\rangle\langle s| - I$, applied via gate-level Hadamard layers around the $|0\rangle^{\otimes n}$ phase reflection.

In the two-dimensional subspace spanned by the unmarked and marked uniform superpositions, each step rotates the state by $2\theta$ where $\theta = \arcsin\!\sqrt{M/N}$. After $k$ iterations, the exact success probability is:

$$P(k) = \sin^2\!\bigl((2k + 1)\theta\bigr), \qquad \theta = \arcsin\!\sqrt{\frac{M}{N}}.$$

The optimal iteration count is $k_{\mathrm{opt}} = \lfloor \tfrac{\pi}{4}\sqrt{N/M} \rfloor$. When $M = N/4$, $\theta = \pi/6$ and $k_{\mathrm{opt}} = 1$ yields $P(1) = 1$ exactly. Iterating past $k_{\mathrm{opt}}$ causes over-rotation, driving the success probability back down toward $0$ and oscillating with period $\pi/\theta$.

### 2. Exact QFT and Inverse QFT (`O(n^2)` Decomposition)

The forward and inverse Quantum Fourier Transforms on $n$ qubits ($N = 2^n$) are:

$$\mathrm{QFT}|x\rangle = \frac{1}{\sqrt{N}} \sum_{k=0}^{N-1} e^{+2\pi i x k / N}|k\rangle, \qquad \mathrm{QFT}^\dagger|k\rangle = \frac{1}{\sqrt{N}} \sum_{x=0}^{N-1} e^{-2\pi i x k / N}|x\rangle.$$

The `O(n^2)` gate decomposition uses:
- $n$ Hadamard gates ($H$),
- $n(n-1)/2$ controlled phase rotations $CP(\pm 2\pi / 2^m)$ for $m = 2, \dots, n - j$,
- $\lfloor n/2 \rfloor$ bit-reversal `SWAP` gates.

The inverse QFT applies the exact reversed sequence with negated controlled-phase angles. Both are verified against the explicit DFT/IDFT matrix ($F_{k,x} = e^{\pm 2\pi i kx/N}/\sqrt{N}$).

### 3. Quantum Phase Estimation (QPE)

For a $2^m \times 2^m$ unitary $U$ and normalized eigenstate $|u\rangle$ satisfying $U|u\rangle = e^{2\pi i \phi}|u\rangle$ with $\phi \in [0, 1)$, QPE uses $t$ counting (phase) qubits and $m$ target qubits:

1. Initialize $|0\rangle^{\otimes t} \otimes |u\rangle$ and apply $H^{\otimes t}$ to the phase register.
2. Apply controlled-$U^{2^{t-1-j}}$ from phase qubit $j \in \{0, \dots, t-1\}$ onto the target register (computed by repeated squaring of $U$).
3. Apply the exact `O(t^2)` inverse QFT circuit to the phase register.

Tracing out the target register gives the exact Dirichlet-kernel distribution over $k \in \{0, \dots, 2^t - 1\}$:

$$P(k) = \frac{1}{2^{2t}} \left|\sum_{x=0}^{2^t - 1} e^{2\pi i x(\phi - k/2^t)}\right|^2 = \frac{\sin^2\!\bigl(\pi 2^t \delta_k\bigr)}{2^{2t}\sin^2(\pi \delta_k)}, \qquad \delta_k = \phi - \frac{k}{2^t}.$$

- For **exact dyadic** phases $\phi = k^*/2^t$, $P(k^*) = 1$ with zero circular error.
- For **non-dyadic / irrational** phases, the nearest grid point $b$ satisfies $|\delta_b| \le 2^{-(t+1)}$, guaranteeing the peak probability lower bound:

$$P(b) \ge \frac{4}{\pi^2} \approx 0.405285.$$

## CPU Statevector Benchmark Results

### Grover Amplitude Amplification (CPU Statevector)

| `n` | `N=2^n` | `M` | `k_opt` | Sim `P(k_opt)` | Exact `P(k_opt)` | Max `|dP|` | Min `P` (over-rot) | Time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 16 | 1 | 3 | 0.961318969727 | 0.961318969727 | 9.10e-15 | 0.020381 | 21.44 |
| 6 | 64 | 1 | 6 | 0.996585680787 | 0.996585680787 | 1.38e-14 | 0.000071 | 54.16 |
| 8 | 256 | 1 | 12 | 0.999947042103 | 0.999947042103 | 3.79e-14 | 0.002301 | 116.02 |
| 10 | 1024 | 1 | 25 | 0.999461244744 | 0.999461244744 | 9.63e-14 | 0.000230 | 365.09 |
| 6 | 64 | 4 | 3 | 0.961318969727 | 0.961318969727 | 1.55e-14 | 0.020381 | 41.24 |
| 6 | 64 | 16 | 1 | 1.000000000000 | 1.000000000000 | 8.44e-15 | 0.250000 | 3.67 |
| 8 | 256 | 5 | 5 | 0.999190766349 | 0.999190766349 | 1.70e-14 | 0.006925 | 118.08 |
| 10 | 1024 | 10 | 7 | 0.992612733670 | 0.992612733670 | 2.96e-14 | 0.005338 | 123.56 |

### Exact QFT & Inverse QFT Parity (`O(n^2)` Circuit vs Explicit DFT)

| `n` | `N` | `H` | `CP` | `SWAP` | Total Gates | `QFT` err | `IQFT` err | Round-trip err | Time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 2 | 1 | 1 | 4 | 5.96e-16 | 5.96e-16 | 4.16e-16 | 2.90 |
| 4 | 16 | 4 | 6 | 2 | 12 | 7.79e-15 | 7.85e-15 | 8.00e-16 | 87.30 |
| 6 | 64 | 6 | 15 | 3 | 24 | 6.48e-14 | 6.49e-14 | 1.13e-15 | 714.37 |
| 8 | 256 | 8 | 28 | 4 | 40 | 5.28e-13 | 5.28e-13 | 1.46e-15 | 6108.75 |
| 10 (vec) | 1024 | 10 | 45 | 5 | 60 | 1.37e-13 | 1.28e-13 | 1.85e-15 | 951.16 |

For `n = 2, 4, 6, 8`, `QFT err` and `IQFT err` are full Frobenius norms $\|U_{\mathrm{circ}} - F\|_F$ across all $2^n$ basis states; for `n = 10`, they are vector norms $\|U_{\mathrm{circ}}|\psi\rangle - F|\psi\rangle\|_2$ on a fixed random normalized state.

### Quantum Phase Estimation (CPU Statevector, Exact Dyadic & Irrational)

| Case | `t` | `m` | True `phi` | Est `phi` | Circ err | Peak `P` | `>= 4/pi^2` | Max `|dP|` | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1q diag dyadic (3/8) | 3 | 1 | 0.37500000 | 0.37500000 | 0.00e+00 | 1.000000 | pass | 8.88e-16 | 1.16 |
| 1q diag dyadic (13/64) | 6 | 1 | 0.20312500 | 0.20312500 | 0.00e+00 | 1.000000 | pass | 4.00e-15 | 2.18 |
| 1q general dyadic (5/16) | 4 | 1 | 0.31250000 | 0.31250000 | 0.00e+00 | 1.000000 | pass | 6.22e-15 | 17.38 |
| 2q general dyadic (11/32) | 5 | 2 | 0.34375000 | 0.34375000 | 0.00e+00 | 1.000000 | pass | 1.17e-14 | 1.70 |
| 1q diag irrational (1/3) | 8 | 1 | 0.33333333 | 0.33203125 | 1.30e-03 | 0.683922 | pass | 5.83e-15 | 19.72 |
| 1q general golden ratio | 8 | 1 | 0.61803399 | 0.61718750 | 8.46e-04 | 0.854749 | pass | 7.59e-14 | 15.71 |
| 1q diag irrational (1/2pi) | 8 | 1 | 0.15915494 | 0.16015625 | 1.00e-03 | 0.801684 | pass | 4.52e-15 | 15.80 |
| 2q general irrational (1/sqrt2) | 8 | 2 | 0.70710678 | 0.70703125 | 7.55e-05 | 0.998771 | pass | 3.14e-14 | 20.12 |
| 2q general irrational (e/4) | 8 | 2 | 0.67957046 | 0.67968750 | 1.17e-04 | 0.997050 | pass | 1.58e-13 | 12.31 |

## Analysis

- **Grover accuracy and over-rotation:** Across single- and multi-target searches up to $n = 10$ ($N = 1024$), simulated success probabilities match $\sin^2((2k+1)\arcsin\sqrt{M/N})$ to `9.63e-14`. When $M = N/4$ ($n = 6, M = 16$), $k_{\mathrm{opt}} = 1$ achieves $P = 1.000000000000$ exactly. Beyond $k_{\mathrm{opt}}$, over-rotation drives the probability sharply down (e.g., to `0.000071` at $n = 6, M = 1$ and `0.000230` at $n = 10, M = 1$).
- **Exact QFT/IQFT parity:** The `O(n^2)` gate decomposition matches the explicit DFT/IDFT matrix to `5.28e-13` (Frobenius norm up to $n = 8$) and `1.37e-13` (vector parity at $n = 10$), with `IQFT(QFT(|psi>))` round-trip error $\le$ `1.85e-15`.
- **QPE exact and irrational phases:** Exact dyadic eigenphases are recovered with probability `1.000000` and `0.00e+00` circular error for both diagonal and general non-diagonal 1- and 2-qubit unitaries. All irrational phases match the exact Dirichlet kernel to `1.58e-13` and remain strictly above $4/\pi^2 = 0.405285$ (minimum observed `0.683922`). The unit test suite also confirms the exact worst-case half-bin offset $\phi = 37.5 / 2^8$ converges to $4/\pi^2$ within `1e-4`.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_grover_qpe.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m quantum_sim_lab.grover_qpe
```
