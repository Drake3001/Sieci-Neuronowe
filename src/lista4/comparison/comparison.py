from pathlib import Path
import torch
import pandas as pd 
from torch import nn
from torch.optim import Optimizer, SGD, Adam
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable


from lista2.utils import DataFrameManager
from .load_data import transform_data_variants, get_data_loaders
from ..shared import NeuralNetwork, evaluate, train_one_epoch

def initialize_normal(model: nn.Module, *, std: float = 0.01,
                      output_std: float = 0.01) -> None:
    layers = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    for index, layer in enumerate(layers):
        nn.init.normal_(layer.weight, mean=0.0,
                        std=output_std if index == len(layers) - 1 else std)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def initialize_he(model: nn.Module) -> None:
    layers = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    for index, layer in enumerate(layers):
        if index == len(layers) - 1:
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
        else:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


@dataclass
class Config():
    name: str = ""
    learning_rate: float = 0.01
    epoch_count: int = 10_000
    metric_interval: int = 10
    log_interval: int | None = 100
    model_seed: int = 0
    loss: nn.Module = field(default_factory=nn.BCEWithLogitsLoss)
    optimizer: type[Optimizer] =SGD 
    batch_size: int | None = None  # None means the entire training set.
    normalized: bool = True
    input_size: int = 25
    hidden_width: int = 25
    hidden_layer_count: int = 1
    initializer: Callable[[nn.Module], None] = initialize_normal

    device: str = "cuda"

    def build_net(self) -> NeuralNetwork:
        if self.hidden_layer_count < 0:
            raise ValueError("Liczba warstw ukrytych nie może być ujemna")
        if self.input_size < 1 or self.hidden_width < 1:
            raise ValueError("Rozmiary warstw muszą być dodatnie")

        torch.manual_seed(self.model_seed)
        layers: list[nn.Module] = []
        previous_width = self.input_size

        for _ in range(self.hidden_layer_count):
            layers.append(nn.Linear(previous_width, self.hidden_width))
            layers.append(nn.ReLU())
            previous_width = self.hidden_width

        layers.append(nn.Linear(previous_width, 1))
        model = nn.Sequential(*layers)
        self.initializer(model)
        net = NeuralNetwork(model)
        return net.to(self.device)


@dataclass
class Group():
    name: str = ""
    runs: list[Config] = field(default_factory=list)

def declare_groups(feature_count: int = 25) -> list[Group]:
    """Controlled comparisons recorded in lista3, rather than a Cartesian grid."""
    baseline = Config(name="mlp_baseline", input_size=feature_count,
                      hidden_width=feature_count)
    logistic = replace(baseline, name="logistic", hidden_layer_count=0)
    depths = (1, 2, 3, 4, 5, 10)

    def optimizer_runs(depth: int) -> list[Config]:
        return [replace(baseline, name=f"{name}_depth_{depth}",
                        hidden_layer_count=depth, optimizer=optimizer)
                for name, optimizer in (("gd", SGD), ("adam", Adam))]

    return [
        Group("width", [
            replace(baseline, name=f"width_{width}", hidden_width=width)
            for width in (max(1, feature_count // 4), feature_count, 4 * feature_count)
        ]),
        Group("normalization", [
            replace(baseline, name="standardized"),
            replace(baseline, name="raw", normalized=False),
        ]),
        Group("depth", [
            replace(baseline, name=f"depth_{depth}", hidden_layer_count=depth)
            for depth in depths
        ]),
        Group("depth_30000", [
            replace(baseline, name=f"depth_{depth}", hidden_layer_count=depth,
                    epoch_count=30_000)
            for depth in depths
        ]),
        Group("models_normalized", [baseline, logistic]),
        Group("models_raw", [
            replace(baseline, normalized=False), replace(logistic, normalized=False),
        ]),
        Group("batching", [
            replace(baseline, name="full_batch"),
            replace(baseline, name="sgd", batch_size=1),
            replace(baseline, name="mini_batch_32", batch_size=32),
        ]),
        Group("initialization", [
            replace(baseline, name="normal_std_0_01"),
            replace(baseline, name="normal_std_1",
                    initializer=partial(initialize_normal, std=1.0)),
            replace(baseline, name="normal_std_10",
                    initializer=partial(initialize_normal, std=10.0)),
            replace(baseline, name="he", initializer=initialize_he),
        ]),
        Group("optimizer", optimizer_runs(1)),
        Group("optimizer_depth_2", optimizer_runs(2)),
        Group("optimizer_depth_3", optimizer_runs(3)),
        Group("initialization_output", [
            replace(baseline, name="normal_std_1_output_0_01",
                    initializer=partial(initialize_normal, std=1.0)),
            replace(baseline, name="normal_std_1_output_1",
                    initializer=partial(initialize_normal, std=1.0, output_std=1.0)),
        ]),
    ]



def main():
    df_manager = DataFrameManager(
        base_dir = Path(__file__).resolve().parent.parent / "results" / "comparison"
    )
    data_variants = transform_data_variants()
    feature_count = data_variants[True][0].tensors[0].shape[1]
    groups: list[Group] = declare_groups(feature_count)
    for group in groups:
        for config in group.runs:
            train_dataset, test_dataset = data_variants[config.normalized]
            if config.metric_interval <= 0:
                raise ValueError("metric_interval must be positive")
            if config.log_interval is not None and config.log_interval <= 0:
                raise ValueError("log_interval must be positive or None")
            train_loader, test_loader = get_data_loaders(
                train_dataset,
                test_dataset,
                config.batch_size,
                seed=config.model_seed,
            )
            net: NeuralNetwork = config.build_net()
            optimizer = config.optimizer(
                net.parameters(),
                lr=config.learning_rate,
            )
            loss_fn = config.loss.to(config.device)
            train_eval_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=len(train_dataset), shuffle=False,
            )
            history = []

            def record_metrics(epoch: int, mean_batch_loss: float | None = None):
                metrics = evaluate(net, test_loader, loss_fn)
                train_metrics = evaluate(net, train_eval_loader, loss_fn)
                history.append({
                    "epoch": epoch,
                    "mean_batch_loss": mean_batch_loss,
                    "train_loss": train_metrics.loss,
                    "test_loss": metrics.loss,
                    "accuracy": metrics.accuracy,
                    "f1": metrics.f1,
                    "precision": metrics.precision,
                    "recall": metrics.recall,
                })

            record_metrics(0)

            for epoch in range(1, config.epoch_count+1):
                loss = train_one_epoch(
                    train_loader, 
                    net, 
                    loss_fn,
                    optimizer,
                )
                if epoch % config.metric_interval == 0 or epoch == config.epoch_count:
                    record_metrics(epoch, loss)
                if config.log_interval is not None and (
                    epoch % config.log_interval == 0 or epoch == config.epoch_count
                ):
                    print(f"{group.name}/{config.name}: epoch {epoch}, mean_batch_loss={loss:.6f}")
            df = pd.DataFrame(history)
            df_manager.save_dataframe(df, f"{group.name}/{config.name}.csv")



if __name__=="__main__": 
    import fire
    fire.Fire(main)
