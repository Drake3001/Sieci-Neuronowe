"""Binary classification loss reusing lista2's probability functions."""

import numpy as np

from lista2.reg_log import cost, sigmoid


class BCEWithLogits:
    def __init__(self):
        self._gradient = None

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        self._gradient = None
        logits = np.asarray(logits, dtype=float)
        targets = np.asarray(targets, dtype=float)
        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] == 0:
            raise ValueError("logits must have shape (1, sample_count), with samples")
        if targets.shape != logits.shape:
            raise ValueError("targets must match logits shape")
        if not np.isfinite(logits).all() or not np.isin(targets, [0, 1]).all():
            raise ValueError("Require finite logits and binary targets")
        probabilities = sigmoid(logits)
        self._gradient = probabilities - targets
        return float(np.mean(cost(probabilities, targets)))

    def backward(self) -> np.ndarray:
        """Return per-sample derivatives; MLP.backward averages over the batch."""
        if self._gradient is None:
            raise RuntimeError("Call forward before backward")
        return self._gradient.copy()
