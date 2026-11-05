from pathlib import Path
import torch
import pandas as pd 
from torch import nn
from torch.optim import Optimizer, SGD
from dataclasses import dataclass, field
from typing import Callable


from lista2.utils import DataFrameManager
from .load_data import transform_data, get_data_loaders
from ..shared import NeuralNetwork, evaluate, train_one_epoch

def initialize_normal(model: nn.Module)->None:
     for layer in model.modules():
          if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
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
    loss = nn.BCEWithLogitsLoss()
    optimizer: type[Optimizer] =SGD 
    batch_size: int = 242
    input_size: int = 25
    hidden_width: int = 6
    hidden_layer_count: int = 1
    initializer: Callable[[nn.Module], None] = initialize_normal

    device: str = "cpu"

    def build_net(self) -> NeuralNetwork:
        if self.hidden_layer_count < 1:
            raise ValueError("Liczba warstw ukrytych musi wynosić co najmniej 1")
        if self.input_size < 1 or self.hidden_width < 1:
            raise ValueError("Rozmiary warstw muszą być dodatnie")

        torch.manual_seed(self.model_seed)
        layers: list[nn.Module] = []
        previous_width = self.input_size

        for _ in range(self.hidden_lenght):
            layers.append(nn.Linear(previous_width, self.hidden_width))
            layers.append(nn.ReLu())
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

def declare_groups()->list[Group]:
    return []



def main():
    df_manager = DataFrameManager(
        base_dir = Path(__file__).resolve().parent.parent / "results" / "comparison"
    )
    train_dataset, test_datatset = transform_data()
    groups: list[Group] = declare_groups()
    for group in groups:
        for config in group.runs:
            if config.metric_interval <= 0:
                raise ValueError("metric_interval must be positive")
            if config.log_interval is not None and config.log_interval <= 0:
                raise ValueError("log_interval must be positive or None")
            train_loader, test_loader = get_data_loaders(
                train_dataset,
                test_datatset,
                config.batch_size
            )
            net: NeuralNetwork = config.build_net()
            optimizer = config.optimizer(
                net.parameters(),
                lr=config.learning_rate,
            )
            history = []

            def record_metrics(epoch: int, mean_batch_loss: float | None = None):
                metrics = evaluate(net, test_loader, config.loss)
                history.append({
                    "epoch": epoch,
                    "mean_batch_loss": mean_batch_loss,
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
                    config.loss, 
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
    main()
