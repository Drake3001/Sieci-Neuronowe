from ucimlrepo import fetch_ucirepo 
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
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

def get_target_distribution(
    target_series: pd.Series,
    plot_manager: PlotManager,
    filename: str,
    xlabel: str = "Diagnosis",
    order: list | None = None,
)->None:
    total = len(target_series)
    counts = target_series.value_counts()
    if order is not None:
        counts = counts.reindex(order)
    else:
        counts = counts.sort_index()

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        x=counts.index,
        y=counts.values,
        ax=ax,
        hue=counts.index,
        order=order,
        legend=False,
    )
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Number of Patients", fontsize=10)
    ax.set_ylim(0, max(counts.values) * 1.15)

    for p in ax.patches:
        height = p.get_height()
        pct = (height / total) * 100
        ax.annotate(
            f"{int(height)}\n({pct:.1f}%)",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 2),
            textcoords="offset points",
        )

    fig.suptitle(f"Heart Disease Target Distribution (N = {total})", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    plot_manager.save_plot(fig, filename)

def get_num_features_stats(
    num_frame: pd.DataFrame,
    plot_manager: PlotManager,
    filename: str,
)->None:
    stats_df = num_frame.describe().T
    fig, ax = plt.subplots(figsize=(10,4), dpi=150)
    ax.axis("off")
    table = ax.table(
        cellText=stats_df.round(2).values,
        rowLabels=stats_df.index,
        colLabels=stats_df.columns,
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    plt.tight_layout()
    plot_manager.save_plot(fig, filename)

def get_num_features_distribution(
    num_frame: pd.DataFrame, 
    plot_manager: PlotManager,
    filename: str = "numeric_features_distribution", 
)->None:
    num_cols = list(num_frame.columns)
    n_cols = len(num_cols)
    n_rows = (n_cols + 2) // 3

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 4 * n_rows), dpi=150)
    axes = axes.flatten()

    palette = sns.color_palette("Set2", n_cols)

    for i, col in enumerate(num_cols):
        ax = axes[i]
        series = num_frame[col].dropna()
        sns.violinplot(
            y=series,
            ax=ax,
            color=palette[i],
            inner="box",
            cut=0,
        )
        median_val = series.median()
        mean_val = series.mean()
        ax.set_title(f"{col} (median: {median_val:.1f}, mean: {mean_val:.1f})", fontsize=11, fontweight="bold")
        ax.set_ylabel("Value", fontsize=10)
        ax.set_xlabel("")

    # Hide any unused subplots
    for j in range(n_cols, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Distribution of Numerical Features", fontsize=15, fontweight="bold", y=0.99)
    fig.tight_layout()
    plot_manager.save_plot(fig, filename)

get_num_features_distriubution = get_num_features_distribution


def get_cat_features_distribution(
    cat_frame: pd.DataFrame,
    plot_manager: PlotManager,
    filename: str = "cat_plots/plot1",
    columns: list[str] | None = None,
)->None:
    if columns is not None:
        selected_cols = [c for c in columns if c in cat_frame.columns]
    else:
        selected_cols = list(cat_frame.columns)

    if len(selected_cols) == 0:
        raise ValueError("No valid columns provided for categorical feature distribution.")
    if len(selected_cols) > 3:
        raise ValueError(
            f"get_cat_features_distribution accepts up to 3 columns at a time, but got {len(selected_cols)}: {selected_cols}"
        )

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    if not hasattr(axes, "__len__"):
        axes = [axes]
    axes = list(axes)

    for i, col in enumerate(selected_cols):
        ax = axes[i]
        series = cat_frame[col].dropna()
        if series.dtype == "float64" and (series % 1 == 0).all():
            series = series.astype(int)

        counts = series.value_counts().sort_index()
        total = len(series)

        # Preserve the original values on X-axis
        x_values = [str(val) for val in counts.index]
        sns.barplot(
            x=x_values,
            y=counts.values,
            ax=ax,
            palette="Blues_d",
            hue=x_values,
            legend=False,
        )
        ax.set_title(f"{col} (n={total})", fontsize=12, fontweight="bold")
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_ylim(0, max(counts.values) * 1.18 if len(counts) > 0 else 1)

        for p in ax.patches:
            height = p.get_height()
            pct = (height / total) * 100 if total > 0 else 0
            ax.annotate(
                f"{int(height)}\n({pct:.1f}%)",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=9,
                xytext=(0, 2),
                textcoords="offset points",
            )

    # Hide unused axes when fewer than 3 columns are provided
    for j in range(len(selected_cols), 3):
        axes[j].set_visible(False)

    col_names_str = ", ".join(selected_cols)
    title_x = (len(selected_cols) / 6.0) if len(selected_cols) < 3 else 0.5
    fig.suptitle(f"Categorical Features Distribution ({col_names_str})", fontsize=14, fontweight="bold", x=title_x, y=1.02)
    fig.tight_layout()
    plot_manager.save_plot(fig, filename)

def get_missing_features_rep(
    cat_df: pd.DataFrame,
    num_df: pd.DataFrame, 
    plot_manager: PlotManager,
    filename: str,
)-> None:
    missing_values = {}
    for col in num_df:
        null_ct = num_df[col].isna().sum()
        if null_ct > 0:
            missing_values[col] = null_ct
    for col in cat_df:
        null_ct = cat_df[col].isna().sum()
        if null_ct > 0:
            missing_values[col] = null_ct
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        x=missing_values.keys(),
        y=missing_values.values(),
        ax=ax,
        legend=False,
    )
    ax.set_xlabel("Features missing a value", fontsize=10)
    ax.set_ylabel("Number of Patients", fontsize=10)
    ax.set_ylim(0, max(missing_values.values()) * 1.15)

    for p in ax.patches:
        height = p.get_height()
        pct = (height / len(missing_values.keys())) * 100
        ax.annotate(
            f"{int(height)}",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 2),
            textcoords="offset points",
        )

    fig.suptitle(f"Features missing values", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    plot_manager.save_plot(fig, filename)

    

def main():
    plot_manager = PlotManager()
    target, num, cat = setup()
    target_series = target.iloc[:, 0]
    target_series_grouped = target_series.apply(lambda x: "No Disease (0)" if x == 0 else "Disease (1-4)")
    get_target_distribution(
        target_series,
        plot_manager,
        "target_distribution",
        xlabel="Severity Class (0 = None, 1-4 = Disease Severity)",
    )
    get_target_distribution(
        target_series_grouped,
        plot_manager,
        "targets_distribution_grouped",
        xlabel="Severity Class (0 = None, 1-4 = Disease Severity)",
        order=["No Disease (0)", "Disease (1-4)"],
    )
    get_num_features_stats(num, plot_manager, "numeric_statistics")
    get_num_features_distriubution(num, plot_manager, "numeric_features_distribution")

    # Categorical features in batches of up to 3, stored in 'cat_plots' subdirectory
    cat_columns = list(cat.columns)
    for i in range(0, len(cat_columns), 3):
        chunk = cat_columns[i : i + 3]
        plot_idx = (i // 3) + 1
        get_cat_features_distribution(
            cat,
            plot_manager,
            filename=f"cat_plots/plot{plot_idx}",
            columns=chunk,
        )
    get_missing_features_rep(cat, num, plot_manager, "missing_values")

if __name__ == "__main__":
    main()


