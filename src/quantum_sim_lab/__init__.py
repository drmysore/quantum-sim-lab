"""CPU-verifiable statevector/density-matrix VQE, QAOA MaxCut, rotated surface-code MWPM QEC, and 1D MPS tensor networks + ZNE/PEC error mitigation."""

from quantum_sim_lab import (
    statevector_vqe,
    qaoa_maxcut,
    surface_code_qec,
    mps_qem,
)

__all__ = [
    "statevector_vqe",
    "qaoa_maxcut",
    "surface_code_qec",
    "mps_qem",
]
