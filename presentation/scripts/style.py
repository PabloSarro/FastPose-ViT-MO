"""Shared look of the presentation figures: neutral (white, greys) with one accent colour for the
adopted option, so they sit in any slide template. Change ACCENT to match the template."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")

ACCENT = "#1f5fbf"  # adopted option / our method
ACCENT_LIGHT = "#9dbbe6"
GREY = "#a6a6a6"  # other options
GREY_DARK = "#555555"  # reference / text
GREY_LIGHT = "#d9d9d9"
BAD = "#c0392b"  # a collapse / failure
GT_COLOR = "#22c55e"  # ground truth in image overlays
PRED_COLOR = "#ff2bd6"  # a prediction
PRED2_COLOR = "#ffb000"  # a second prediction

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GREY_DARK,
    "axes.labelcolor": GREY_DARK,
    "xtick.color": GREY_DARK,
    "ytick.color": GREY_DARK,
    "axes.grid": False,
})


def save(fig, name: str) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(path)
    return path


def image_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
