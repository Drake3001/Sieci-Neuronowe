from torch import Tensor, nn


class NeuralNetwork(nn.Module):
    """Apply a supplied network to batches of flattened samples."""

    def __init__(self, net_structure: nn.Sequential, flatten: nn.Module):
        super().__init__()
        self.flatten = nn.Flatten()
        self.net = net_structure

    def forward(self, x: Tensor) -> Tensor:
        x = self.flatten(x)
        logits = self.net(x)
        return logits
