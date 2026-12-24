"""Slide 18: PnP-only model (no regression head), test AR against the XYZ and mask weights.

XYZ panel: 2-seed means at mask weight 1. Mask panel: 2-seed means at XYZ weight 1.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures",
                   "regen_18_loss_weights_pnp.png")
BLUE, GREY, DARK = "#1f5fbf", "#8c8c8c", "#333333"

# XYZ: 2-seed mean test AR (seed a, seed b), mask weight 1
XYZ = {0.5: 0.718, 1: 0.721, 5: 0.718, 15: 0.718, 30: 0.716}
CHOSEN_XYZ = 1
# Mask weight: to come (2 seeds each)
# Mask weight: 2-seed mean test AR (seed a, seed b), XYZ weight 1
MASK = {0.25: 0.720, 0.5: 0.720, 1: 0.721, 2: 0.719, 5: 0.709}
CHOSEN_VM = 1

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "mathtext.fontset": "cm"})
fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True,
                        gridspec_kw={"width_ratios": [len(XYZ) + 0.3, len(MASK) + 0.3], "wspace": 0.08})

ax = axs[0]
weights = list(XYZ)
ys = [XYZ[w] for w in weights]
ax.plot(range(len(ys)), ys, color=GREY, lw=2, zorder=2)
for x, (w, y) in enumerate(zip(weights, ys)):
    best = w == CHOSEN_XYZ
    ax.plot(x, y, "o", ms=14 if best else 9, mfc=BLUE if best else GREY, mec="white", mew=1.5, zorder=4)
    ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 14), textcoords="offset points", ha="center",
                fontsize=13 if best else 11.5, weight="bold" if best else "normal",
                color=BLUE if best else DARK)
ax.set_title("XYZ map  $L_{XYZ}$", fontsize=15, pad=10)
ax.set_xticks(range(len(weights)), [f"{w:g}" for w in weights])
for tick, w in zip(ax.get_xticklabels(), weights):
    if w == CHOSEN_XYZ:
        tick.set_color(BLUE)
        tick.set_fontweight("bold")
ax.set_xlim(-0.55, len(weights) - 0.45)
ax.set_xlabel("loss weight ($w_{XYZ}$)", color="black", fontsize=15)
ax.set_ylabel("LM-O test AR (2-seed mean)", color=DARK)

ax = axs[1]
ax.set_title("Visible mask  $L_{VM}$", fontsize=15, pad=10)
mw = list(MASK)
my = [MASK[w] for w in mw]
ax.plot(range(len(my)), my, color=GREY, lw=2, zorder=2)
for x, (w, y) in enumerate(zip(mw, my)):
    best = w == CHOSEN_VM
    ax.plot(x, y, "o", ms=14 if best else 9, mfc=BLUE if best else GREY, mec="white", mew=1.5, zorder=4)
    ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 14), textcoords="offset points", ha="center",
                fontsize=13 if best else 11.5, weight="bold" if best else "normal",
                color=BLUE if best else DARK)
ax.set_xticks(range(len(mw)), [f"{w:g}" for w in mw])
for tick, w in zip(ax.get_xticklabels(), mw):
    if w == CHOSEN_VM:
        tick.set_color(BLUE)
        tick.set_fontweight("bold")
ax.set_xlim(-0.55, len(mw) - 0.45)
ax.set_xlabel("loss weight ($w_{VM}$)", color="black", fontsize=15)
ax.spines["left"].set_visible(False)

for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d0d0d0", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=DARK)
axs[0].set_ylim(0.705, 0.726)
fig.subplots_adjust(left=0.09, right=0.99, top=0.89, bottom=0.25)
fig.text(0.5, 0.06, "PnP pose, no regression head; ViT-B, 2x budget. Other weight fixed at 1.",
         ha="center", fontsize=11, color="#666666")
fig.savefig(OUT, dpi=200, transparent=True)
print(OUT)
