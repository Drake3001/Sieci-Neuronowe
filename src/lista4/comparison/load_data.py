import torch
from torch.utils.data import TensorDataset, DataLoader


from lista1 import split_data, get_pipeline


def _transform_split(split, *, standardize: bool) -> tuple[TensorDataset, TensorDataset]:
    X_train, X_test, y_train, y_test = split

    preprocessor = get_pipeline(standardize=standardize)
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


def transform_data(*, standardize: bool = True) -> tuple[TensorDataset, TensorDataset]:
    return _transform_split(split_data(), standardize=standardize)


def transform_data_variants() -> dict[bool, tuple[TensorDataset, TensorDataset]]:
    """Prepare standardized and raw features from one shared train/test split."""
    split = split_data()
    return {
        standardize: _transform_split(split, standardize=standardize)
        for standardize in (True, False)
    }


def get_data_loaders(train_dataset: TensorDataset, test_dataset: TensorDataset,
                     batch_size: int | None, *, seed: int = 0) -> tuple[DataLoader, DataLoader]:
    effective_batch_size = len(train_dataset) if batch_size is None else batch_size
    train_loader = DataLoader(
        train_dataset,
        shuffle=effective_batch_size < len(train_dataset),
        batch_size=effective_batch_size,
        generator=torch.Generator().manual_seed(seed),
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=max(1, len(test_dataset)),
    )
    return train_loader, test_loader

if __name__=="__main__":
    transform_data()
