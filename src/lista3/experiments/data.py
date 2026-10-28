"""Prepare Heart Disease using the preprocessing from lista1."""

import numpy as np

from lista1 import get_pipeline, split_data


PreparedData = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _prepare_split(split, *, standardize: bool):
    x_train, x_test, y_train, y_test = split
    preprocessor = get_pipeline(standardize=standardize)

    def as_columns(values):
        if hasattr(values, "toarray"):
            values = values.toarray()
        return np.asarray(values, dtype=float).T

    mapping = {"Healthy": 0, "Disease": 1}
    data = (
        as_columns(preprocessor.fit_transform(x_train)),
        as_columns(preprocessor.transform(x_test)),
        y_train.map(mapping).to_numpy(dtype=float).reshape(1, -1),
        y_test.map(mapping).to_numpy(dtype=float).reshape(1, -1),
    )
    return data, preprocessor.get_feature_names_out()


def prepare_data() -> PreparedData:
    """Keep the original single-experiment preprocessing interface."""
    return _prepare_split(split_data(), standardize=True)[0]


def prepare_data_variants() -> dict[bool, PreparedData]:
    """Fit both pipelines on one shared training split, never on test data."""
    split = split_data()
    normalized, normalized_names = _prepare_split(split, standardize=True)
    raw, raw_names = _prepare_split(split, standardize=False)
    if not np.array_equal(normalized_names, raw_names):
        raise ValueError("Preprocessing variants must have identical feature columns")
    return {True: normalized, False: raw}
