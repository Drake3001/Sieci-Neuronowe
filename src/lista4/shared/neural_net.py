from torch import Tensor, nn


class NeuralNetwork(nn.Module):
    """Apply a supplied network, with optional input preprocessing."""

    def __init__(self, net_structure: nn.Sequential, flatten: nn.Module | None = None):
        super().__init__()
        self.flatten = flatten if flatten is not None else nn.Identity()
        self.net = net_structure

    def forward(self, x: Tensor) -> Tensor:
        x = self.flatten(x)
        logits = self.net(x)
        return logits
