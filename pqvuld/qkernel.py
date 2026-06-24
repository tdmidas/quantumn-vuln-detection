"""Quantum fidelity kernel + classical kernels.

Fidelity kernel  K(x,y) = |<phi(y)|phi(x)>|^2  with an IQP-style data-encoding
feature map on `n_qubits`, evaluated on PennyLane `default.qubit` (statevector).

Key trick: a non-parametric feature map's statevector phi(x) is extracted ONCE
per sample (N simulations), then the whole Gram matrix is |S S^H|^2 via a single
numpy matmul.  This turns the O(N^2) *circuit* cost into O(N) sims + one matmul,
so the quantum kernel scales to a few thousand samples on a laptop.
"""
from __future__ import annotations
import numpy as np
import pennylane as qml
from tqdm import tqdm
from sklearn.metrics.pairwise import rbf_kernel, linear_kernel

from .qdevice import state_device


class QuantumKernel:
    def __init__(self, n_qubits: int = 8, reps: int = 2) -> None:
        self.n = n_qubits
        self.reps = reps
        self.dev = state_device(n_qubits)         # lightning.gpu if available
        self._state = qml.QNode(self._circuit, self.dev)

    def _feature_map(self, x) -> None:
        for _ in range(self.reps):
            for i in range(self.n):
                qml.Hadamard(wires=i)
                qml.RZ(x[i], wires=i)
            for i in range(self.n - 1):
                qml.CNOT(wires=[i, i + 1])
                qml.RZ((np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
                qml.CNOT(wires=[i, i + 1])

    def _circuit(self, x):
        self._feature_map(x)
        return qml.state()

    def statevectors(self, X: np.ndarray) -> np.ndarray:
        """Return (N, 2^n) complex statevectors for rows of X."""
        it = X if len(X) < 500 else tqdm(X, desc="statevectors",
                                         leave=False, mininterval=5)
        return np.stack([np.asarray(self._state(x)) for x in it])

    def matrix(self, A: np.ndarray, B: np.ndarray | None = None,
               SA: np.ndarray | None = None,
               SB: np.ndarray | None = None) -> np.ndarray:
        """Fidelity Gram matrix. Pass precomputed statevectors to reuse them."""
        SA = self.statevectors(A) if SA is None else SA
        if B is None and SB is None:
            SB = SA
        elif SB is None:
            SB = self.statevectors(B)
        overlap = SA @ SB.conj().T
        return np.abs(overlap) ** 2


def bloch_features(S: np.ndarray, n_qubits: int) -> np.ndarray:
    """Projected-kernel features: per-qubit Bloch vector (<X>,<Y>,<Z>) from
    statevectors S (N, 2^n). Length 3*n. Local observables avoid the
    exponential concentration that cripples the global fidelity kernel
    (Huang et al. 2021 'projected quantum kernel'). RBF on these = PQK.
    """
    N = S.shape[0]
    feats = np.zeros((N, 3 * n_qubits))
    for q in range(n_qubits):
        psi = S.reshape(N, 2 ** q, 2, 2 ** (n_qubits - 1 - q))
        a = psi[:, :, 0, :]
        b = psi[:, :, 1, :]
        z = (np.abs(a) ** 2).sum((1, 2)) - (np.abs(b) ** 2).sum((1, 2))
        ab = (a.conj() * b).sum((1, 2))
        feats[:, 3 * q:3 * q + 3] = np.stack(
            [2 * np.real(ab), 2 * np.imag(ab), z], axis=1)
    return feats


def classical_kernel(A, B=None, kind="rbf", gamma=None):
    B = A if B is None else B
    if kind == "rbf":
        return rbf_kernel(A, B, gamma=gamma)
    if kind == "linear":
        return linear_kernel(A, B)
    raise ValueError(kind)
