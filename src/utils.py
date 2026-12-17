"""Small helpers: saving tables and plots with one consistent style."""
import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt

from src.config import RESULTS

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.titleweight": "bold", "font.size": 10, "lines.linewidth": 2,
})


def save_table(df, name):
    """Save as CSV (for code) and Markdown (to paste in the report)."""
    df.to_csv(RESULTS / f"{name}.csv", index=False)
    try:
        (RESULTS / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    except ImportError:  # 'tabulate' not installed -> CSV is enough
        pass
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  plot saved -> results/{name}.png")
