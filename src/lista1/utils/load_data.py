from ucimlrepo import fetch_ucirepo
import pandas as pd


def get_columns_names() -> tuple[list[str], list[str]]:
    categorical_columns = [
        "sex",
        "cp",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "thal",
    ]

    numerical_columns = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak",
        "ca",
    ]

    return categorical_columns, numerical_columns


def setup() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    heart_disease = fetch_ucirepo(id=45)

    feature_df = heart_disease.data.features
    target_df = heart_disease.data.targets

    categorical_columns, numerical_columns = get_columns_names()
    cat_df = feature_df[categorical_columns]
    num_df = feature_df[numerical_columns]
    return target_df, num_df, cat_df
