"""Compare test cross-entropy and perplexity across DPO variants."""

from lista5.architecture.report import save_figure
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_dpo_histories(histories, country, output):
    output.mkdir(parents=True, exist_ok=True)
    groups = (('all', 'Cały test'), ('country_only', f'Tylko {country}'), ('other', f'Bez {country}'))
    for metric, metric_label in (('cross_entropy', 'Cross-entropy'), ('perplexity', 'Perplexity')):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, layout='constrained')
        for ax, (group, title) in zip(axes, groups, strict=True):
            for probability, history in histories:
                ax.plot([row['epoch'] for row in history],
                        [row[f'test_{group}_{metric}'] for row in history],
                        marker='o', label=f'{probability:.2%}')
            ax.set(title=title, xlabel='Epoka')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis='y', alpha=.25)
        axes[0].set_ylabel(metric_label)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncols=min(5, len(histories)),
                   title=f'Zadany odsetek par z preferencją dla {country}')
        fig.suptitle(f'DPO — {metric_label} na zbiorze testowym')
        save_figure(fig, output / metric)
