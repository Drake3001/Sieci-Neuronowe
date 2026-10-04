from ucimlrepo import fetch_ucirepo 
import pandas as pd
import seaborn as sns
import matplotlib as plt
try:
    from .plot_managment import PlotManager
except ImportError:
    from plot_managment import PlotManager

def setup()->tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # fetch dataset 
    heart_disease = fetch_ucirepo(id=45) 
    
    # data (as pandas dataframes) 
    feature_df = heart_disease.data.features 
    target_df = heart_disease.data.targets 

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

    cat_df = feature_df[categorical_columns]
    num_df = feature_df[numerical_columns]
    return target_df, num_df, cat_df

def get_target_distribution(target_df: pd.DataFrame, plot_manager)->None:
    ax = sns.histplot(target_df, bins=50)
    plot_manager.save_plot(ax, "target_distribution")

def main():
    plot_manager = PlotManager()
    target, num, cat = setup()
    get_target_distribution(target, plot_manager)

if __name__ == "__main__":
    main()