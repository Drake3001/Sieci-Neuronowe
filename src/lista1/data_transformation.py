import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

from .utils import get_columns_names


def get_pipeline(*, standardize: bool = True) -> ColumnTransformer:
    categorical_columns, numerical_columns = get_columns_names()
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler() if standardize else 'passthrough')
    ])
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numerical_columns),
            ('cat', cat_pipeline, categorical_columns)
        ],
        remainder='drop'
    )
    return preprocessor


def split_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    heart_disease = fetch_ucirepo(id=45)
    feature_df = heart_disease.data.features
    target_df = heart_disease.data.targets
    target_series = target_df.iloc[:, 0].apply(
        lambda x: "Healthy" if x == 0 else "Disease"
    )
    X_train, X_test, y_train, y_test = train_test_split(
        feature_df,
        target_series,
        test_size=0.2,
        random_state=42,
        stratify=target_series,
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    get_pipeline()
