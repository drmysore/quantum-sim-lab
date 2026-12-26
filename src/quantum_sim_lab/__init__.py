"""CPU-verifiable statevector/density-matrix VQE, QAOA MaxCut, rotated surface-code MWPM QEC, 1D MPS + ZNE/PEC, quantum kernels, Grover/QPE, Gottesman-Knill Clifford tableau, and barren-plateau/QCBM compiling."""

from quantum_sim_lab import (
    statevector_vqe,
    qaoa_maxcut,
    surface_code_qec,
    mps_qem,
    quantum_kernel_svm,
    grover_qpe,
    stabilizer_clifford,
    variational_compiling,
)

__all__ = [
    "statevector_vqe",
    "qaoa_maxcut",
    "surface_code_qec",
    "mps_qem",
    "quantum_kernel_svm",
    "grover_qpe",
    "stabilizer_clifford",
    "variational_compiling",
]
