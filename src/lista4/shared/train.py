from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def train(
    dataloader: DataLoader,
    model: nn.Module,
    loss_fn: nn.Module,
    optimizer: Optimizer,
    *,
    log_interval: int | None = 100,
) -> float:
    """Train one epoch and return sample-weighted mean batch loss.

    The loss must use reduction='mean'. Place the model on the desired
    device before constructing the optimizer; batches follow that device.
    The returned loss is measured before each batch update.
    """
    if log_interval is not None and log_interval <= 0:
        raise ValueError("log_interval must be positive or None")
    
    device = next(model.parameters()).device
    model.train()
    total_loss = 0.0
    samples_seen = 0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()

        batch_size = X.size(0)
        total_loss += loss.item() * batch_size
        samples_seen += batch_size

        if log_interval is not None and batch % log_interval == 0:
            print(
                f"loss: {loss.item():>7f}  "
                f"[{samples_seen:>5d}/{len(dataloader.dataset):>5d}]"
            )


    if samples_seen == 0:
        raise ValueError("dataloader must contain at least one batch")
    return total_loss / samples_seen
