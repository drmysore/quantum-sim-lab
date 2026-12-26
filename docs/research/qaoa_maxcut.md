# QAOA for MaxCut — Exact CPU Statevector Simulation & Analytical p=1 Verification

## Scope and Honesty Note

All simulations and numbers in this note are exact **CPU statevector simulations** (`torch.complex128`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) implemented in [`src/quantum_sim_lab/qaoa_maxcut.py`](../../src/quantum_sim_lab/qaoa_maxcut.py). They are **not** quantum hardware measurements, shot-sampled runs, or noisy device executions.

## Mathematical Formulation

Given an undirected weighted simple graph $G = (V, E, w)$ on $n = |V|$ vertices, a bipartition $z \in \{0, 1\}^n$ has cut value:

$$C(z) = \sum_{(u, v) \in E} w_{uv} \cdot \mathbf{1}[z_u \neq z_v] = \sum_{(u, v) \in E} \frac{w_{uv}}{2} (1 - s_u s_v), \qquad s_j = 1 - 2 z_j \in \{+1, -1\}.$$

The diagonal cost Hamiltonian and transverse-field mixer are:

$$C = \sum_{(u, v) \in E} \frac{w_{uv}}{2} (I - Z_u Z_v), \qquad B = \sum_{j=0}^{n-1} X_j.$$

The depth-$p$ Farhi et al. (2014) QAOA state is:

$$|\gamma, \beta\rangle = \prod_{k=1}^{p} \left[ e^{-i \beta_k B} e^{-i \gamma_k C} \right] |+\rangle^{\otimes n}.$$

### Simulation Method

1. **Diagonal Cost Operator**: `maxcut_cost_diagonal()` precomputes all $2^n$ eigenvalues of $C$ using vectorized bitwise XOR on CPU (`float64`), enabling exact brute-force verification (`solve_maxcut_exact()`) and $O(2^n)$ phase evolution `state * exp(-i * gamma * cost_diag)`.
2. **Fast RX Mixer Layer**: `apply_rx_layer()` reshapes the statevector as `(2^(n-1-q), 2, 2^q)` (LSB = qubit 0) and applies the single-qubit $R_X(2\beta) = \cos\beta \, I - i \sin\beta \, X$ rotation directly in $O(n 2^n)$ operations without constructing $2^n \times 2^n$ matrices.
3. **Parameter Optimization**: `optimize_qaoa()` maximizes $\langle \gamma, \beta | C | \gamma, \beta \rangle$ via PyTorch autograd + L-BFGS (`strong_wolfe` line search) with no `scipy` dependency. At $p = 1$, it seeds with a fast grid search over the closed-form analytical formula; for $p > 1$, it uses the Zhou et al. (2020) INTERP lift and linear-ramp schedules plus deterministic random restarts.

## Closed-Form p=1 Analytical Formula

For any undirected weighted graph and any edge $(u, v) \in E$, define:

- $a_k = \gamma w_{uk}$, $b_k = \gamma w_{vk}$
- Common neighbors (triangles sharing $(u, v)$): $T_{uv} = N(u) \cap N(v)$
- Exclusive neighbors: $A_{uv} = N(u) \setminus (N(v) \cup \{v\})$, $B_{uv} = N(v) \setminus (N(u) \cup \{u\})$

Following Farhi et al. (2014), Wang, Hadfield, Jiang & Rieffel (2018), and Hadfield (2018):

$$\langle C_{uv} \rangle = \frac{w_{uv}}{2}(1 - \langle Z_u Z_v \rangle)$$

with:

$$\begin{aligned}
\langle Z_u Z_v \rangle &= -\frac{1}{2}\sin(4\beta)\sin(\gamma w_{uv}) \left[ \prod_{k \in N(u)\setminus\{v\}} \cos a_k + \prod_{k \in N(v)\setminus\{u\}} \cos b_k \right] \\
&\quad + \frac{1}{2}\sin^2(2\beta) \left( \prod_{k \in A_{uv}} \cos a_k \right) \left( \prod_{k \in B_{uv}} \cos b_k \right) \left[ \prod_{k \in T_{uv}} \cos(a_k - b_k) - \prod_{k \in T_{uv}} \cos(a_k + b_k) \right].
\end{aligned}$$

Key special cases verified in the test suite:

- **Triangle-free unweighted graphs** ($T_{uv} = \emptyset$, $w_{uv} = 1$): the $\sin^2(2\beta)$ term vanishes identically, yielding
  $$\langle C_{uv} \rangle = \frac{1}{2} + \frac{1}{4}\sin(4\beta)\sin\gamma \left(\cos^{d_u - 1}\gamma + \cos^{d_v - 1}\gamma\right).$$
- **Even rings** ($C_{2k}$): exact optimal QAOA ratio is $\frac{2p+1}{2p+2}$ ($0.7500$ at $p=1$, $0.8333$ at $p=2$, $0.8750$ at $p=3$).
- **3-regular triangle-free graphs** ($d = 3$): optimal $p = 1$ ratio is $\frac{1}{2} + \frac{1}{3\sqrt{3}} \approx 0.69245$ at $\gamma = \arctan(1/\sqrt{2}), \beta = \pi/8$.

## Reproducible Benchmark Output

Executed with:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -c "from quantum_sim_lab.qaoa_maxcut import run_benchmark; print(run_benchmark())"
```

Measured output (51.51s total single-threaded CPU runtime):

### QAOA MaxCut Benchmark (CPU Statevector Simulation)

All results below are exact **CPU statevector simulations** (`torch.complex128`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) — not quantum hardware measurements, shot-sampled runs, or noisy device executions.

### Analytical p=1 Verification (Closed-Form vs Statevector)

| Graph | n | |E| | Triangles | (gamma, beta) | Analytical <C> | Statevector <C> | Abs Error |
|---|---:|---:|:---:|:---:|---:|---:|---:|
| Ring C_10 (n=10, d=2, unweighted) | 10 | 10 | no | (0.61, 0.37) | 7.33807765 | 7.33807765 | 7.11e-15 |
| 3-regular unweighted (n=10, d=3, seed=42) | 10 | 15 | yes | (0.61, 0.37) | 9.92350779 | 9.92350779 | 8.88e-15 |
| 3-regular weighted (n=8, d=3, seed=7) | 8 | 12 | no | (0.61, 0.37) | 9.84273985 | 9.84273985 | 7.11e-15 |
| Erdos-Renyi (n=10, p=0.45, seed=11) | 10 | 21 | yes | (0.61, 0.37) | 12.48415837 | 12.48415837 | 8.88e-15 |
| Complete K_4 (n=4, triangles) | 4 | 6 | yes | (0.61, 0.37) | 3.54838272 | 3.54838272 | 4.44e-16 |

Max absolute error across all 5 graphs (including weighted and triangle-bearing instances): `8.88e-15`.

### Depth Scaling (p=1, 2, 3) vs Random and Greedy Baselines

| Graph | Exact MaxCut | Random (0.500) | Greedy 1-flip | QAOA p=1 | QAOA p=2 | QAOA p=3 | p=3 P(opt) | p=3 Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ring C_10 (n=10, d=2, unweighted) | 10.000 | 0.5000 | 1.0000 | 0.7500 | 0.8333 | 0.8750 | 0.4027 | 6.621 |
| 3-regular unweighted (n=10, d=3, seed=42) | 13.000 | 0.5000 | 1.0000 | 0.7648 | 0.8360 | 0.8841 | 0.3117 | 7.131 |
| 3-regular weighted (n=8, d=3, seed=7) | 14.259 | 0.5000 | 1.0000 | 0.7052 | 0.8235 | 0.9136 | 0.7240 | 6.106 |
| Erdos-Renyi (n=10, p=0.45, seed=11) | 16.000 | 0.5000 | 1.0000 | 0.7973 | 0.8577 | 0.8885 | 0.1240 | 6.291 |
| Complete K_4 (n=4, triangles) | 4.000 | 0.5000 | 1.0000 | 0.9244 | 1.0000 | 1.0000 | 1.0000 | 1.761 |

### Statevector Scaling (3-Regular Unweighted, p=1 CPU Simulation)

| n (qubits) | 2^n states | |E| | Exact MaxCut | QAOA p=1 Ratio | p=1 Time (s) |
|---:|---:|---:|---:|---:|---:|
| 6 | 64 | 9 | 7.0 | 0.8485 | 0.298 |
| 8 | 256 | 12 | 12.0 | 0.6925 | 0.365 |
| 10 | 1024 | 15 | 12.0 | 0.8399 | 0.603 |
| 12 | 4096 | 18 | 15.0 | 0.8101 | 0.800 |

## Observations and Limitations

- **Analytical agreement**: Closed-form $p=1$ expectations agree with full statevector simulation to $\le 8.88 \times 10^{-15}$ (IEEE 754 `float64` machine precision) across unweighted, weighted, triangle-free, and triangle-bearing graphs.
- **Baselines at small $n$**: Multi-start 1-flip greedy local search (32 restarts) finds exact MaxCut optima (`1.0000`) on these small $n \le 10$ graphs; theoretically 1-flip local search guarantees only `0.5` on general positive-weight graphs. Shallow QAOA (`p=1..3`) is compared here as an algorithmic scaling study, not a quantum advantage claim.
- **Statevector ceiling**: Memory and time grow exponentially as $O(n 2^n)$ per circuit evaluation. The module enforces `max_qubits=16` by default in `maxcut_cost_diagonal()` and `solve_maxcut_exact()` to prevent accidental CPU OOM.
- **No noise or shot variance**: Reported values are exact expectation values $\langle C \rangle$ and exact optimal-set probabilities $P(\mathrm{opt})$, with zero readout/gate error and zero finite-shot variance.

## References

- E. Farhi, J. Goldstone, and S. Gutmann, *A Quantum Approximate Optimization Algorithm*, arXiv:1411.4028 (2014).
- Z. Wang, S. Hadfield, Z. Jiang, and E. G. Rieffel, *Quantum approximate optimization algorithm for MaxCut: A fermionic view*, Phys. Rev. A 97, 022304 (2018).
- S. Hadfield, *Quantum Algorithms for Scientific Computing and Approximate Optimization*, PhD thesis (2018).
- L. Zhou, S.-T. Wang, S. Choi, H. Pichler, and M. D. Lukin, *Quantum Approximate Optimization Algorithm: Performance, Mechanism, and Implementation on Near-Term Devices*, Phys. Rev. X 10, 021067 (2020).
