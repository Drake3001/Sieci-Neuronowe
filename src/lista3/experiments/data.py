"""Prepare Heart Disease using the preprocessing from lista1."""

import numpy as np

from lista1 import get_pipeline, split_data


def prepare_data():
    x_train, x_test, y_train, y_test = split_data()
    preprocessor = get_pipeline()

    def as_columns(values):
        if hasattr(values, "toarray"):
            values = values.toarray()
        return np.asarray(values, dtype=float).T

    mapping = {"Healthy": 0, "Disease": 1}
    return (
        as_columns(preprocessor.fit_transform(x_train)),
        as_columns(preprocessor.transform(x_test)),
        y_train.map(mapping).to_numpy(dtype=float).reshape(1, -1),
        y_test.map(mapping).to_numpy(dtype=float).reshape(1, -1),
    )
