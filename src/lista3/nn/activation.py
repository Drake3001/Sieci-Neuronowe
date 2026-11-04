"""Layer activation functions and their backward passes."""

from abc import ABC, abstractmethod
import numpy as np

class BaseActivation(ABC):

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def backward(self, derivative_y: np.ndarray) -> np.ndarray:
        pass

class Relu(BaseActivation):

    def forward(self, x):
        self.positive_mask = x > 0
        return np.maximum(0, x)

    def backward(self, derivative_y):
        return derivative_y * self.positive_mask


class Identity(BaseActivation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return x

    def backward(self, derivative_y: np.ndarray) -> np.ndarray:
        return derivative_y
