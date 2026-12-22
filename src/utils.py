"""Small helpers: experiment log, saving tables, plot style."""
import csv
import json
import warnings
from datetime import datetime

# Newer scikit-learn prints a FutureWarning about SVC(probability=True); harmless here.
warnings.filterwarnings("ignore", category=FutureWarning)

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


def log_experiment(experiment, setting, metrics: dict, note=""):
    """Append one line to results/experiment_log.csv (every run is recorded,
    including the bad ones -> the brief asks for unsuccessful trials too)."""
    path = RESULTS / "experiment_log.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "experiment", "setting", "metrics", "note"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), experiment, setting,
                    json.dumps({k: round(float(v), 4) for k, v in metrics.items()}), note])

def total_cost(y_true, y_pred):
    """Cost of a set of decisions: every missed dropout (FN) costs COST_FN,
    every unnecessary advisor meeting (FP) costs COST_FP."""
    from sklearn.metrics import confusion_matrix
    from src.config import COST_FN, COST_FP
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(fn * COST_FN + fp * COST_FP)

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
