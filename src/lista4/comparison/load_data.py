import torch
from torch.utils.data import TensorDataset, DataLoader


from lista1 import split_data, get_pipeline


def transform_data()->tuple[TensorDataset, TensorDataset]:
    X_train, X_test, y_train, y_test = split_data()
    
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
        torch.tensor(
            y_train.map(mapping).to_numpy(),
            dtype=torch.float32,
        ).reshape(-1, 1),
    )
    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(
            y_test.map(mapping).to_numpy(),
            dtype=torch.float32,
        ).reshape(-1, 1),
    )
    return train_dataset, test_dataset

def get_data_loaders(train_dataset: TensorDataset, test_dataset: TensorDataset, batch_size: int)->tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size = batch_size
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle =False
    )
    return train_loader, test_loader

if __name__=="__main__":
    transform_data()