import numpy as np
import pandas as pd

def sigmoid(x: float)->float:
    return 1 / (1+np.exp(-x))


def predict(W: np.array, x: np.array, b: float)->float:
    return sigmoid(np.dot(W, x)+b)
   
def cost(pred: float, real: float):
    pred = np.clip(pred, 1e-15, 1 - 1e-15)
    return -real * np.log(pred) - (1 - real) * np.log(1 - pred)

def get_derrived_w(xi: float, pred: float, real: float):
    return -(real-pred)*xi

def get_derrived_b(pred: float, real:float):
    return -(real - pred)

def run_reg_log(
    feat_df: pd.DataFrame, 
    target_df: pd.DataFrame,
    epoch_count: int,
    alfa: float,
    initial_w: np.array,
    initial_b: float,
    stop_condition: str = "epochs",
    tolerance: float = 1e-6,
):
    features = feat_df.to_numpy(dtype=float)
    targets = target_df.to_numpy(dtype=float).reshape(-1)
    weights = np.array(initial_w, dtype=float, copy=True)
    bias = float(initial_b)

    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("feat_df must contain at least one sample")
    if targets.shape != (features.shape[0],):
        raise ValueError("Provide one target for each feature row")
    if weights.shape != (features.shape[1],):
        raise ValueError("Provide one initial weight for each feature column")
    if not np.isin(targets, [0, 1]).all():
        raise ValueError("Targets must be 0 or 1")
    if epoch_count < 0 or alfa <= 0 or tolerance < 0:
        raise ValueError("Require epoch_count >= 0, alfa > 0, and tolerance >= 0")
    if stop_condition not in {"epochs", "convergence"}:
        raise ValueError("stop_condition must be 'epochs' or 'convergence'")

    predictions = np.array([predict(weights, x, bias) for x in features])
    loss_history = [float(np.mean(cost(predictions, targets)))]

    for _ in range(epoch_count):
        gradient_w = np.mean(
            [get_derrived_w(x, pred, real)
             for x, pred, real in zip(features, predictions, targets)],
            axis=0,
        )
        gradient_b = np.mean(get_derrived_b(predictions, targets))
        weights -= alfa * gradient_w
        bias -= alfa * gradient_b

        predictions = np.array([predict(weights, x, bias) for x in features])
        loss_history.append(float(np.mean(cost(predictions, targets))))
        if (
            stop_condition == "convergence"
            and abs(loss_history[-1] - loss_history[-2]) <= tolerance
        ):
            break

    return weights, bias, loss_history
