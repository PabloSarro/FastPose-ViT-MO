"""Charts of the presentation (no GPU, no data access: every number is written below).

Numbers: LM-O unless stated, 2-seed means, official BOP19 AR on LM-O test with the BOP default
detections ("test") and the noisy-box validation score ("val"), as in RESULTS.md (2026-12-05).
When a running job finishes, update FINAL below (and the [TBD] marks in PRESENTATION.md) and run:
    .venv/bin/python presentation/scripts/make_charts.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from style import ACCENT, ACCENT_LIGHT, BAD, GREY, GREY_DARK, GREY_LIGHT, save


def label_bars(ax, bars, fmt="{:.3f}", dy=0.002, size=11, color=GREY_DARK):
    for b in bars:
        h = b.get_height()
        if np.isnan(h):
            continue
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h).lstrip("0").replace("-0.", "-."),
                ha="center", va="bottom", fontsize=size, color=color)


def fmt3(v):
    s = f"{v:+.3f}" if v < 0 or v > 0 else "±.000"
    return s.replace("0.", ".")


# ---------------------------------------------------------------------------------------------
def thread():
    """Δ MSSD (3D, depth-sensitive) against Δ MSPD (2D) for the changes that mattered."""
    rows = [  # label, ΔMSSD, ΔMSPD
        ("+ depth image (RGB-D correction), final model", 0.080, -0.003),
        ("ViT-H/518 vs ViT-B/384 (regression, x4)", 0.046, 0.013),
        ("Dense heads + PnP vs regression head (same ViT-L)", 0.042, 0.005),
        ("ViT-L/512 vs ViT-B/384 (regression, x4)", 0.033, 0.012),
        ("Translation loss weight 2 vs 1 (regression)", 0.011, 0.002),
        ("Rotation loss weight 2 vs 1 (dense, PnP)", -0.013, -0.003),
        ("Pixel augmentation p 0.8 vs 0.5", -0.023, -0.009),
        ("No box jitter vs 10 %", -0.040, -0.010),
        ("Image around the box instead of black bands", -0.044, -0.006),
        ("No pixel augmentation", -0.045, -0.002),
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(rows))[::-1]
    h = 0.38
    ax.barh(y + h / 2, [r[1] for r in rows], h, color=ACCENT, label="Δ AR-MSSD (3D surface distance: sees depth)")
    ax.barh(y - h / 2, [r[2] for r in rows], h, color=GREY, label="Δ AR-MSPD (2D projection: what the eye sees)")
    for yi, r in zip(y, rows):
        for v, off in ((r[1], h / 2), (r[2], -h / 2)):
            ax.text(v + (0.002 if v >= 0 else -0.002), yi + off, fmt3(v), va="center",
                    ha="left" if v >= 0 else "right", fontsize=10, color=GREY_DARK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(0, color=GREY_DARK, lw=1)
    ax.set_xlim(-0.065, 0.1)
    ax.set_xlabel("Change in LM-O test recall (2-seed means)")
    ax.set_title("Every change that matters moves the 3D error far more than the 2D error", loc="left")
    ax.legend(loc="lower right")
    save(fig, "chart_thread_mssd_vs_mspd.png")


def pose_output():
    names = ["Regression\nViT-B (baseline)", "+ dense heads,\nauxiliary only\nViT-B",
             "Dense + PnP\nViT-B", "Dense net,\nregression head\nViT-L", "Dense + PnP\nViT-L (final)"]
    data = {  # VSD, MSSD, MSPD, AR
        "AR (test)": [0.668, 0.693, 0.721, 0.705, 0.732],
        "AR-VSD": [0.489, 0.518, 0.556, 0.534, 0.568],
        "AR-MSSD": [0.641, 0.674, 0.714, 0.689, 0.731],
        "AR-MSPD": [0.874, 0.887, 0.892, 0.891, 0.896],
    }
    colors = [GREY_LIGHT, GREY, GREY_DARK, ACCENT_LIGHT, ACCENT]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    groups = list(data)
    w = 0.16
    x = np.arange(len(groups))
    for i, (n, c) in enumerate(zip(names, colors)):
        bars = ax.bar(x + (i - 2) * w, [data[g][i] for g in groups], w, color=c, label=n.replace("\n", " "))
        label_bars(ax, bars, size=9)
    ax.set_xticks(x, groups)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("LM-O test recall (x4, 2 seeds)")
    ax.set_title("Dense heads + PnP: the gain is in VSD and MSSD (depth), not in MSPD (2D)", loc="left")
    ax.legend(ncol=3, loc="upper left", fontsize=10)
    save(fig, "chart_c1_pose_output.png")


def waterfall():
    steps = [("Regression\nViT-B/384\n(baseline)", 0.668, True), ("+ mask & XYZ heads\n(auxiliary losses)", 0.025, False),
             ("+ PnP on\nmask & XYZ", 0.028, False), ("+ ViT-L/512,\nsymmetric XYZ\ntargets", 0.011, False),
             ("Final\n(single model)", 0.732, True)]
    fig, ax = plt.subplots(figsize=(10, 5))
    level = 0
    for i, (name, v, total) in enumerate(steps):
        if total:
            ax.bar(i, v - 0.6, 0.6, bottom=0.6, color=ACCENT if i else GREY)
            ax.text(i, v + 0.002, f"{v:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=13, weight="bold")
            level = v
        else:
            ax.bar(i, v, 0.6, bottom=level, color=ACCENT_LIGHT)
            ax.text(i, level + v + 0.002, fmt3(v), ha="center", va="bottom", fontsize=12)
            if i < len(steps) - 1:
                ax.plot([i - 0.3, i + 1.3], [level + v] * 2, color=GREY, lw=1, ls=":")
            level += v
    ax.plot([-0.3, 1.3], [0.668] * 2, color=GREY, lw=1, ls=":")
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=11)
    ax.set_ylim(0.6, 0.75)
    ax.set_ylabel("LM-O test AR (x4)")
    ax.set_title("LM-O, RGB, PBR only: where the +.064 comes from", loc="left")
    save(fig, "chart_lmo_waterfall.png")


def loss_weights():
    panels = [  # title, weights, reference, Δval, Δtest
        ("XYZ weight", [0.2, 1, 5, 10], 5, [-0.016, -0.007, 0, -0.001], [-0.023, -0.014, 0, -0.002]),
        ("Rotation weight", [0.5, 1, 2], 1, [0.000, 0, -0.005], [-0.002, 0, -0.010]),
        ("Mask weight", [0.5, 1, 2, 5], 1, [-0.003, 0, 0.001, 0.000], [-0.003, 0, -0.001, 0.000]),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, (title, w, ref, dv, dt) in zip(axs, panels):
        ax.axhline(0, color=GREY_LIGHT, lw=1)
        ax.plot(w, dv, "o--", color=GREY, label="validation")
        ax.plot(w, dt, "o-", color=ACCENT, label="test")
        ax.set_xscale("log")
        ax.set_xticks(w, [str(v) for v in w])
        ax.minorticks_off()
        ax.axvline(ref, color=ACCENT, alpha=0.15, lw=14)
        ax.set_title(f"{title} (kept: {ref})")
        ax.set_xlabel("loss weight (log scale)")
    axs[0].set_ylabel("Δ AR vs the kept weight")
    axs[0].legend(loc="lower right")
    fig.suptitle("Loss weights (ViT-B dense + PnP, x2, 2 seeds): XYZ matters, the mask does not",
                 x=0.01, ha="left", fontsize=15)
    fig.tight_layout()
    save(fig, "chart_c2_loss_weights.png")


def symmetry():
    configs = ["Plain loss,\nplain targets\nViT-B x2", "Symmetric loss,\nplain targets\nViT-B x2",
               "Symmetric loss,\nsymmetric targets\nViT-B x2", "Symmetric loss,\nplain targets\nViT-L x4",
               "Symmetric loss,\nsymmetric targets\nViT-L x4 (final)"]
    modes = {"PnP": [0.718, 0.717, 0.715, 0.730, 0.732],
             "PnP started from the regressed pose": [0.719, 0.692, 0.716, 0.682, 0.732],
             "Regressed rotation + PnP translation": [0.716, 0.663, 0.710, 0.638, 0.727]}
    fig, ax = plt.subplots(figsize=(12, 5.2))
    x = np.arange(len(configs))
    w = 0.26
    for i, (m, c) in enumerate(zip(modes, [ACCENT, GREY, GREY_DARK])):
        bars = ax.bar(x + (i - 1) * w, modes[m], w, color=c, label=m)
        label_bars(ax, bars, size=9)
    ax.text(1 + w, 0.615, "one\nseed:\n.579", ha="center", fontsize=10, color="white", weight="bold")
    ax.set_xticks(x, configs, fontsize=11)
    ax.set_ylim(0.6, 0.76)
    ax.set_ylabel("LM-O test AR (2 seeds)")
    ax.set_title("Symmetric objects: the loss and the XYZ targets must agree", loc="left")
    ax.legend(loc="upper left", ncol=3, fontsize=10)
    save(fig, "chart_c3_symmetry.png")


def pixel_aug():
    rows = [("No pixel augmentation", 0.842, 0.627), ("Noise only", 0.842, 0.627), ("Blur only", 0.848, 0.629),
            ("domain_gap at p 0.8", 0.855, 0.636), ("Colour + blur + noise", 0.863, 0.642),
            ("Colour jitter only", 0.860, 0.645), ("domain_gap at p 0.5", 0.873, 0.653),
            ("domain_gap p 0.5 + occlusion\nrectangles + T weight 2", 0.882, 0.661)]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(rows))
    colors = [GREY] * 6 + [ACCENT_LIGHT, ACCENT]
    ax.barh(y, [r[2] - 0.6 for r in rows], left=0.6, color=colors, height=0.65)
    for yi, r in zip(y, rows):
        ax.text(r[2] + 0.001, yi, f"{r[2]:.3f}".lstrip("0") + f"   (val {r[1]:.3f})".replace("0.", "."),
                va="center", fontsize=11, color=GREY_DARK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.6, 0.69)
    ax.set_xlabel("LM-O test AR (direct regression, x2, 2 seeds)")
    ax.set_title("Pixel augmentation: the full set at p 0.5 wins", loc="left")
    save(fig, "chart_c4_pixel_aug.png")


def crop_framing():
    configs = {"Square box, black bands (kept)": [0.652, 0.471, 0.617, 0.868],
               "Same square, image instead of bands": [0.622, 0.430, 0.573, 0.862],
               "Context: square of 1.25 × the box": [0.625, 0.436, 0.579, 0.862]}
    metrics = ["AR (test)", "AR-VSD", "AR-MSSD", "AR-MSPD"]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(metrics))
    w = 0.26
    for i, (n, c) in enumerate(zip(configs, [ACCENT, GREY, GREY_LIGHT])):
        bars = ax.bar(x + (i - 1) * w, configs[n], w, color=c, label=n)
        label_bars(ax, bars, size=10)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0.38, 0.92)
    ax.set_ylabel("LM-O test recall (regression, x2, 2 seeds)")
    ax.set_title("Showing more image is worse, and the loss is in depth (MSSD, VSD)", loc="left")
    ax.legend(loc="upper left")
    save(fig, "chart_c5_crop_framing.png")


def jitter():
    j = [0, 5, 10, 15, 20, 30]
    val = [0.751, 0.858, 0.873, 0.871, 0.863, 0.850]
    test = [0.625, 0.650, 0.653, 0.653, 0.650, 0.644]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, v, t, c in ((axs[0], test, "Test (detector boxes)", ACCENT), (axs[1], val, "Validation (GT boxes ± 10 % noise)", GREY)):
        ax.plot(j, v, "o-", color=c)
        for xi, yi in zip(j, v):
            ax.text(xi, yi + (0.0012 if ax is axs[0] else 0.004), f"{yi:.3f}".lstrip("0"), ha="center", fontsize=10)
        ax.axvline(10, color=ACCENT, alpha=0.15, lw=14)
        ax.set_xticks(j, [f"{v} %" for v in j])
        ax.set_title(t)
        ax.set_xlabel("box jitter in training")
    axs[0].set_ylabel("LM-O AR (regression, x2)")
    axs[0].set_ylim(0.62, 0.66)
    fig.suptitle("Box jitter: 0 % fails, 5–20 % are within .003 on test (10 % kept)", x=0.01, ha="left", fontsize=15)
    fig.tight_layout()
    save(fig, "chart_c5_box_jitter.png")


def backbone():
    names = ["ViT-B/16\n384 px", "ViT-B/16\n512 px", "ViT-B/16\n640 px", "ViT-L/16\n512 px", "ViT-H/14\n518 px"]
    dr = [0.668, 0.672, 0.670, 0.691, 0.700]
    dense = [0.721, np.nan, np.nan, 0.732, 0.732]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, dr, w, color=GREY, label="Direct regression")
    b2 = ax.bar(x + w / 2, dense, w, color=[ACCENT_LIGHT, GREY, GREY, ACCENT, ACCENT_LIGHT], label="Dense heads + PnP")
    label_bars(ax, b1, size=11)
    label_bars(ax, b2, size=11)
    for xi in (1, 2):
        ax.text(xi + w / 2, 0.652, "not run", ha="center", fontsize=10, color=GREY, rotation=90)
    ax.text(4 + w / 2, 0.745, "+42 % time", ha="center", fontsize=10, color=GREY_DARK)
    ax.set_xticks(x, names)
    ax.set_ylim(0.65, 0.76)
    ax.set_ylabel("LM-O test AR (x4, 2 seeds)")
    ax.set_title("Capacity helps, resolution alone does not; with PnP the gain stops at ViT-L", loc="left")
    ax.legend(handles=[Patch(color=GREY, label="Direct regression"), Patch(color=ACCENT, label="Dense heads + PnP")],
              loc="upper left")
    save(fig, "chart_c6_backbone.png")


def budget():
    b = ["x2", "x4", "x8"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (t, pnp, dr, ylim) in zip(axs, (("Test", [0.717, 0.721, 0.723], [0.690, 0.693, 0.698], (0.68, 0.73)),
                                            ("Validation", [0.912, 0.913, 0.912], [0.892, 0.892, 0.892], (0.88, 0.92)))):
        ax.plot(b, pnp, "o-", color=ACCENT, label="Dense + PnP")
        ax.plot(b, dr, "o-", color=GREY, label="Regression head")
        ax.set_ylim(*ylim)
        ax.set_title(t)
        for series in (pnp, dr):
            for xi, yi in zip(b, series):
                ax.text(xi, yi + 0.0015, f"{yi:.3f}".lstrip("0"), ha="center", fontsize=10)
    axs[0].legend(loc="lower right")
    axs[0].set_ylabel("LM-O AR (ViT-B dense, 2 seeds)")
    fig.suptitle("Training budget: validation flat, test +.004 then +.002 (x4 kept)", x=0.01, ha="left", fontsize=15)
    fig.tight_layout()
    save(fig, "chart_backup_budget.png")


def per_object():
    objs = ["eggbox", "cat", "can", "ape", "driller", "glue", "duck", "holepuncher"]
    d = [0.041, 0.014, 0.012, 0.011, 0.009, 0.009, 0.003, -0.015]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(objs, d, color=[ACCENT if v > 0 else BAD for v in d])
    for b_, v in zip(bars, d):
        ax.text(b_.get_x() + b_.get_width() / 2, v + (0.001 if v > 0 else -0.004), fmt3(v), ha="center", fontsize=10)
    ax.axhline(0, color=GREY_DARK, lw=1)
    ax.set_ylabel("Δ test score per object")
    ax.set_title("ViT-L/512 vs ViT-B/384, both dense + PnP x4 (own MSSD/MSPD score)", loc="left", fontsize=13)
    save(fig, "chart_c6_per_object.png")


def test_time():
    rows = [("Own refiner, on regression poses", 0.029), ("4 ViT-L models, poses averaged", 0.0013),
            ("2 ViT-L seeds, poses averaged (kept)", 0.0008), ("Own refiner, on PnP poses", 0.001),
            ("ViT-L + ViT-B, poses averaged", -0.006), ("Own detector (LW-DETR) instead of default", -0.014),
            ("CosyPose public refiner, on regression poses", -0.053)]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    y = np.arange(len(rows))[::-1]
    colors = [GREY_DARK, GREY, ACCENT, GREY, GREY, GREY, BAD]
    ax.barh(y, [r[1] for r in rows], color=colors, height=0.6)
    for yi, r in zip(y, rows):
        ax.text(r[1] + (0.001 if r[1] >= 0 else -0.001), yi, fmt3(r[1]), va="center",
                ha="left" if r[1] >= 0 else "right", fontsize=11)
    ax.axvline(0, color=GREY_DARK, lw=1)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(-0.065, 0.04)
    ax.set_xlabel("Δ LM-O test AR vs the poses it starts from")
    ax.set_title("Test-time add-ons: nothing helps the PnP poses by more than .001", loc="left")
    save(fig, "chart_c7_test_time.png")


# Final numbers: update when the running jobs finish (provisional=True draws a hatched bar).
FINAL = {
    "LM-O": {"PBR only": (0.732, False), "PBR + real": (0.753, False), "RGB-D": (0.776, False),
             "start": 0.668, "best_rgb": 0.772},
    "YCB-V": {"PBR only": (0.700, True), "PBR + real": (0.830, False), "RGB-D": (0.874, False),
              "start": 0.702, "best_rgb": 0.877},
    "T-LESS": {"PBR only": (0.843, False), "PBR + real": (0.814, False), "RGB-D": (0.868, False),
               "start": 0.762, "best_rgb": 0.856},
}


def final_results():
    cats = [("PBR only", "RGB, PBR only", ACCENT), ("PBR + real", "RGB, PBR + real", ACCENT_LIGHT),
            ("RGB-D", "RGB-D (+ depth correction)", GREY)]
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    x = np.arange(len(FINAL))
    w = 0.24
    for i, (k, lab, c) in enumerate(cats):
        for xi, (ds, d) in zip(x, FINAL.items()):
            v, prov = d[k]
            b = ax.bar(xi + (i - 1) * w, v, w, color=c, hatch="//" if prov else None,
                       edgecolor="white" if prov else None, label=lab if xi == 0 else None)
            ax.text(xi + (i - 1) * w, v + 0.003, f"{v:.3f}".lstrip("0") + ("*" if prov else ""),
                    ha="center", fontsize=11, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    for xi, d in zip(x, FINAL.values()):
        ax.plot([xi - 1.6 * w, xi + 1.6 * w], [d["start"]] * 2, color=GREY_DARK, ls=":", lw=1.5)
        ax.plot([xi - 1.6 * w, xi + 1.6 * w], [d["best_rgb"]] * 2, color=BAD, ls="--", lw=1.5)
    ax.plot([], [], color=GREY_DARK, ls=":", label="start: original direct regression")
    ax.plot([], [], color=BAD, ls="--", label="best RGB entry on the BOP leaderboard")
    ax.set_xticks(x, list(FINAL))
    ax.set_ylim(0.6, 0.93)
    ax.set_ylabel("Official BOP19 AR (test, default detections)")
    ax.set_title("Final results on the three datasets", loc="left")
    ax.legend(loc="upper left", ncol=2, fontsize=10)
    if any(v[1] for d in FINAL.values() for k, v in d.items() if isinstance(v, tuple)):
        ax.text(1, -0.1, "* provisional (training still running)", transform=ax.transAxes, ha="right",
                fontsize=10, color=GREY_DARK)
    save(fig, "chart_final_results.png")


if __name__ == "__main__":
    thread()
    pose_output()
    waterfall()
    loss_weights()
    symmetry()
    pixel_aug()
    crop_framing()
    jitter()
    backbone()
    budget()
    per_object()
    test_time()
    final_results()
