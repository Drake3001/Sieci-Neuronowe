from lista1 import get_pipeline, split_data
from sklearn.metrics import classification_report
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline



def classify():
    preprocessor = get_pipeline()
    X_train, X_test, y_train, y_test = split_data()
    final_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', GaussianNB())
    ])
    final_pipeline.fit(X_train, y_train)
    y_pred = final_pipeline.predict(X_test)

    report = classification_report(y_test, y_pred, zero_division=0)
    print(report)


if __name__ == "__main__":
    import fire
    fire.Fire(classify)
