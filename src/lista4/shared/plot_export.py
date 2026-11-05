"""Export each subplot as a separate PNG and vector PDF, including its labels."""

from pathlib import Path
from textwrap import fill


def save_individual_panels(fig, directory: Path, name: str) -> None:
    axes = [ax for ax in fig.axes if ax.get_visible()]
    if len(axes) <= 1:
        return  # Already a standalone plot.
    destination = Path(directory) / 'individual'
    destination.mkdir(parents=True, exist_ok=True)
    figure_artists = [*fig.texts, *fig.legends]
    visibility = [(artist, artist.get_visible()) for artist in [*fig.axes, *figure_artists]]
    context = [text.get_text() for text in fig.texts if text.get_visible() and text.get_text()]
    shared_legends = [legend for legend in fig.legends if legend.get_visible()]
    try:
        for artist in figure_artists:
            artist.set_visible(False)
        for index, selected in enumerate(axes, 1):
            for ax in fig.axes:
                ax.set_visible(ax is selected)
            original_title = selected.get_title()
            original_size = selected.title.get_fontsize()
            temporary_legend = None
            try:
                lines = list(dict.fromkeys([*context, original_title]))
                selected.set_title('\n'.join(fill(line, width=65) for line in lines if line),
                                   fontsize=10, pad=12)
                if selected.get_legend() is None and shared_legends:
                    legend = shared_legends[0]
                    temporary_legend = selected.legend(
                        legend.legend_handles, [text.get_text() for text in legend.get_texts()],
                        loc='best', fontsize=8)
                fig.canvas.draw()
                bbox = selected.get_tightbbox(fig.canvas.get_renderer()).transformed(
                    fig.dpi_scale_trans.inverted()).padded(.12)
                # Draw the original artists, not a raster crop: PDF remains vector.
                for extension in ('png', 'pdf'):
                    fig.savefig(destination / f'{name}_panel_{index:02d}.{extension}',
                                dpi=300, bbox_inches=bbox)
            finally:
                if temporary_legend is not None:
                    temporary_legend.remove()
                selected.set_title(original_title, fontsize=original_size)
    finally:
        for artist, visible in visibility:
            artist.set_visible(visible)
