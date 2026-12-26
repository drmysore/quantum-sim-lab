# Quantum Simulation & Error Correction Lab

CPU-verifiable PyTorch and NumPy reference implementations, **90 passing CPU unit tests**, and reproducible benchmarks spanning variational quantum algorithms, combinatorial optimization, rotated surface-code QEC, and 1D MPS tensor networks + error mitigation.

> **Scope note:** Every result in this repo is an exact or Monte Carlo **CPU simulation** (`PyTorch 2.16.0+cpu`, `complex128`/`float64`, 1 thread), **not** physical quantum hardware measurement.

## Implemented Modules

| Module | Technique & Scope | Headline Result (`RESULTS.md`) |
|---|---|---|
| [`statevector_vqe.py`](src/quantum_sim_lab/statevector_vqe.py) | Statevector/density-matrix simulator, Kraus channels, VQE vs exact diag | Noiseless 2q H2 VQE error `7.994e-15` Ha (`-1.85727503`); 4q TFIM error `2.309e-14`; CPTP Kraus checks pass |
| [`qaoa_maxcut.py`](src/quantum_sim_lab/qaoa_maxcut.py) | QAOA MaxCut (`p=1,2,3`), exact analytical `p=1` formula, weighted/unweighted | Analytical `p=1` matches statevector to `8.88e-15`; Ring `C_10` scales `0.7500 → 0.8333 → 0.8750`; weighted 3-reg `p=3` hits `0.9136` |
| [`surface_code_qec.py`](src/quantum_sim_lab/surface_code_qec.py) | Rotated `[[d²,1,d]]` surface code (`d=3,5,7`), CSS checks, MWPM vs greedy | Below threshold (`p=0.01`): MWPM `p_L(d=7)=0.0000`; above (`p=0.14`): `0.4630`; `d=7, p=0.05`: MWPM `0.0310` vs greedy `0.1090` |
| [`mps_qem.py`](src/quantum_sim_lab/mps_qem.py) | 1D MPS tensor network (SVD truncation) + ZNE & exact PEC mitigation | `N=24` GHZ compression `91,180.5×`; `N=10` brickwork fidelity `1.000000000000`; exact PEC bias `0.000000` (`Γ²=2.8578×`) |

## Docs & Reproducibility

- [`RESULTS.md`](RESULTS.md) — Generated benchmark tables across all 4 modules.
- Research notes: [`statevector_vqe`](docs/research/statevector_vqe.md) · [`qaoa_maxcut`](docs/research/qaoa_maxcut.md) · [`surface_code_qec`](docs/research/surface_code_qec.md) · [`mps_qem`](docs/research/mps_qem.md).

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all
```
