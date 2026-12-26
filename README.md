# Quantum Simulation & Error Correction Lab

CPU-verifiable PyTorch and NumPy reference implementations, **182 passing CPU unit tests**, and reproducible benchmarks spanning variational quantum algorithms, combinatorial optimization, rotated surface-code QEC, 1D MPS tensor networks + ZNE/PEC, quantum kernel SVMs, Grover/QFT/QPE, 128-qubit Gottesman-Knill Clifford tableaux, and barren-plateau/QCBM variational compiling.

> **Scope note:** Every result in this repo is an exact or Monte Carlo **CPU simulation** (`PyTorch 2.16.0+cpu`, `complex128`/`float64`, 1 thread), **not** physical quantum hardware measurement.

## Implemented Modules (8)

| Module | Technique & Scope | Headline Result (`RESULTS.md`) |
|---|---|---|
| [`statevector_vqe.py`](src/quantum_sim_lab/statevector_vqe.py) | Statevector/density-matrix simulator, Kraus channels, VQE vs exact diag | Noiseless 2q H2 VQE error `7.994e-15` Ha (`-1.85727503`); 4q TFIM error `2.309e-14`; CPTP Kraus checks pass |
| [`qaoa_maxcut.py`](src/quantum_sim_lab/qaoa_maxcut.py) | QAOA MaxCut (`p=1,2,3`), exact analytical `p=1` formula, weighted/unweighted | Analytical `p=1` matches statevector to `8.88e-15`; Ring `C_10` scales `0.7500 → 0.8333 → 0.8750`; weighted 3-reg `p=3` hits `0.9136` |
| [`surface_code_qec.py`](src/quantum_sim_lab/surface_code_qec.py) | Rotated `[[d²,1,d]]` surface code (`d=3,5,7`), CSS checks, MWPM vs greedy | Below threshold (`p=0.01`): MWPM `p_L(d=7)=0.0000`; above (`p=0.14`): `0.4630`; `d=7, p=0.05`: MWPM `0.0310` vs greedy `0.1090` |
| [`mps_qem.py`](src/quantum_sim_lab/mps_qem.py) | 1D MPS tensor network (SVD truncation) + ZNE & exact PEC mitigation | `N=24` GHZ compression `91,180.5×`; `N=10` brickwork fidelity `1.000000000000`; exact PEC bias `0.000000` (`Γ²=2.8578×`) |
| [`quantum_kernel_svm.py`](src/quantum_sim_lab/quantum_kernel_svm.py) | ZZ/IQP quantum kernel + KTA + pure-NumPy dual SMO SVM | Ad-hoc `1.000` vs RBF `0.600`; circles RBF `1.000` vs ZZ `0.950`; `log2(Var[K])` concentration slope `-1.761` |
| [`grover_qpe.py`](src/quantum_sim_lab/grover_qpe.py) | Grover search, `O(n²)` QFT/IQFT, and Quantum Phase Estimation | Grover max err `9.63e-14`; QFT vs DFT `5.28e-13`; QPE Dirichlet err `1.58e-13` (min irrational peak `0.683922`) |
| [`stabilizer_clifford.py`](src/quantum_sim_lab/stabilizer_clifford.py) | Aaronson-Gottesman CHP tableau (`n=32..128`) + 1q/2q RB | Parity `7.22e-16`; `128q` random Clifford `49,042` gates/s in `64.2 KiB`; 2q RB `R²=0.98908` |
| [`variational_compiling.py`](src/quantum_sim_lab/variational_compiling.py) | Barren-plateau scaling, state/unitary compiling & QCBM MMD | Depth-12 global slope `-1.2647` (Haar `-1.3863`); local `45.0×` larger at `n=8`; BAS 2×2 TV `0.6250 → 0.0001` |

## Docs & Reproducibility

- [`RESULTS.md`](RESULTS.md) — Generated benchmark tables across all 8 modules.
- Research notes: [`statevector_vqe`](docs/research/statevector_vqe.md) · [`qaoa_maxcut`](docs/research/qaoa_maxcut.md) · [`surface_code_qec`](docs/research/surface_code_qec.md) · [`mps_qem`](docs/research/mps_qem.md) · [`quantum_kernel_svm`](docs/research/quantum_kernel_svm.md) · [`grover_qpe`](docs/research/grover_qpe.md) · [`stabilizer_clifford`](docs/research/stabilizer_clifford.md) · [`variational_compiling`](docs/research/variational_compiling.md).

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all
```
