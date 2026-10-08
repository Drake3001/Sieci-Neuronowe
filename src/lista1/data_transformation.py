import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def main()-> None:
    heart_disease = fetch_ucirepo(id=45) 
    categorical_columns = [
        "sex",
        "cp",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "thal"
    ]
    numerical_columns = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak",
        "ca"
    ]
    feature_df = heart_disease.data.features 
    target_df = heart_disease.data.targets
    X_train, X_test, y_train, y_test = train_test_split(
        feature_df,
        target_df,
        test_size=0.2,
        random_state=42,
        stratify=target_df
    )
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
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
    final_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', GaussianNB())
    ])
    final_pipeline.fit(X_train, y_train)
    y_pred = final_pipeline.predict(X_test)

    report = classification_report(y_test, y_pred)
    print(report)



if __name__ == "__main__":
    main()