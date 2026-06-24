"""Pick the PennyLane quantum device best suited to each workload.

Important: a GPU simulator (lightning.gpu) only wins for FEW, LARGE circuits
(>~20 qubits). Our circuits are tiny (6-8 qubits) but run on HUGE batches
(thousands of per-node / per-sample circuits). For that pattern `default.qubit`
with `backprop` is fastest because it *broadcasts the whole batch into one
tensor op*; lightning.gpu/adjoint instead loops circuit-by-circuit and stalls.

So:
  - trainable VQC (qgat/qcnn): default.qubit + backprop (batched, on CPU).
  - forward-only statevectors (kernels): lightning.qubit (C++ CPU) per call,
    a small speedup over default.qubit, falling back if unavailable.
"""
from __future__ import annotations
import pennylane as qml


def make_device(wires: int):
    """Device for a trainable, batched VQC. Returns (device, diff, torch_dev)."""
    return qml.device("default.qubit", wires=wires), "backprop", "cpu"


def state_device(wires: int):
    """Device for forward-only statevector extraction (kernels)."""
    try:
        return qml.device("lightning.qubit", wires=wires)
    except Exception:  # noqa: BLE001
        return qml.device("default.qubit", wires=wires)
