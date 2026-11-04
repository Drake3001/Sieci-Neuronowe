import torch
from torch.utils.data import TensorDataset

from lista1 import split_data, get_pipeline


def transform_data()->tuple[TensorDataset, TensorDataset]:
    X_train, X_test, y_train, y_test = split_data()
    sets = [X_train, X_test, y_train, y_test]

    preprocessor = get_pipeline()
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)
    
    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()
    if hasattr(X_test, "toarray"):
        X_test = X_test.toarray()

    mapping = {"Healthy": 0, "Disease": 1}

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train.map(mapping).to_numpy(), dtype=torch.long),
    )
    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test.map(mapping).to_numpy(), dtype=torch.long),
    )
    return train_dataset, test_dataset


if __name__=="__main__":
    transform_data()