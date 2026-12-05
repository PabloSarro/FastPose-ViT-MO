"""Image figures of the presentation (data, saved predictions and, for `gpu`, trained models).

Usage (repo root, inside the dev job; `gpu` needs the GPU):
    PYTHONPATH=. .venv/bin/python presentation/scripts/make_images.py cpu
    PYTHONPATH=. .venv/bin/python presentation/scripts/make_images.py gpu
    PYTHONPATH=. .venv/bin/python presentation/scripts/make_images.py copy
Inputs: the BOP tree ($NAS_HOME/datasets/bop), the run folders of the final models
($NAS_HOME/outputs/FastPose-ViT/runs) and SPEED ($DATA_DIR/SPEED_FIXED). Output: presentation/figures.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from bop_toolkit_lib import inout, misc, pose_error
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "vis")]

from style import (ACCENT, ACCENT_LIGHT, BAD, GREY, GREY_DARK, GREY_LIGHT, GT_COLOR, OUT,  # noqa: E402
                   PRED2_COLOR, PRED_COLOR, image_axes, save)

from src.bop_dataset import (BOPDataset, bop_bbox_to_xyxy, crop_image, default_bop_root,  # noqa: E402
                             image_path, load_index, object_extents, rows_for_objects, select_rows)

NAS = os.environ.get("NAS_HOME", "/mnt/cvlab/scratch/cvlab/home/sarro")
DATA = os.environ.get("DATA_DIR", "/mnt/cvlab/scratch/cvlab/home/pvancey/datasets")
RUNS = f"{NAS}/outputs/FastPose-ViT/runs"
ROOT = default_bop_root()
LMO = os.path.join(ROOT, "lmo")
WIN = f"{RUNS}/lmo-m18x4-densesymx5l-001/densesymx5l"
CSV = {
    "win_pnp": f"{WIN}/eval_det_pnp/fastposevitmo_lmo-test.csv",
    "win_dr": f"{WIN}/eval_det_dr/fastposevitmo_lmo-test.csv",
    "plain_drrot": f"{RUNS}/lmo-m18-densex52-001/densex52/eval_det_dr_rot_pnp_t/fastposevitmo_lmo-test.csv",
    "sym_drrot": f"{RUNS}/lmo-m18-densesymx52-001/densesymx52/eval_det_dr_rot_pnp_t/fastposevitmo_lmo-test.csv",
    "ref_r0": f"{RUNS}/lmo-m19-cnxs-001/cnxs/eval_det_r0/fastposevitmo_lmo-test.csv",
    "ref_r1": f"{RUNS}/lmo-m19-cnxs-001/cnxs/eval_det_r1/fastposevitmo_lmo-test.csv",
}
NAMES = {1: "ape", 5: "can", 6: "cat", 8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher"}
EDGES = [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < i ^ b]
INFO = inout.load_json(os.path.join(LMO, "models_eval", "models_info.json"), keys_to_int=True)


# ----------------------------------------------------------------------------- helpers
def rgb(path):
    if not os.path.exists(path):
        alt = os.path.splitext(path)[0] + (".jpg" if path.endswith(".png") else ".png")
        path = alt
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def lmo_test_image(scene, im):
    return rgb(os.path.join(LMO, "test", f"{scene:06d}", "rgb", f"{im:06d}.png"))


def corners(obj, info=INFO):
    m = info[obj]
    lo = np.array([m["min_x"], m["min_y"], m["min_z"]])
    size = np.array([m["size_x"], m["size_y"], m["size_z"]])
    return np.array([lo + size * np.array([i & 1, i >> 1 & 1, i >> 2 & 1]) for i in range(8)])


def project(R, t, K, pts):
    x = K @ (R @ pts.T + np.reshape(t, (3, 1)))
    return (x[:2] / x[2]).T - 0.5


def draw_box(ax, R, t, K, obj, color, lw=2.0, ls="-"):
    uv = project(R, t, K, corners(obj))
    for i, j in EDGES:
        ax.plot(uv[[i, j], 0], uv[[i, j], 1], color=color, lw=lw, ls=ls, solid_capstyle="round")
    return uv


def zoom(ax, uvs, img, margin=0.62):
    uv = np.vstack(uvs)
    c = (uv.min(0) + uv.max(0)) / 2
    s = 1.15 * (uv.max(0) - uv.min(0)).max()
    ax.set_xlim(c[0] - s * margin, c[0] + s * margin)
    ax.set_ylim(c[1] + s * margin, c[1] - s * margin)


def records(key):
    """Per-instance errors of one CSV (symmetry-aware MSSD / diameter, t error, depth error)."""
    from paper_qualitative import score_instances
    cache = os.path.join(os.path.dirname(OUT), ".cache")
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, f"{key}.npy")
    if os.path.exists(path):
        return list(np.load(path, allow_pickle=True))
    recs = score_instances("lmo", CSV[key])
    np.save(path, np.array(recs, dtype=object), allow_pickle=True)
    return recs


def by_instance(recs):
    return {(r["scene_id"], r["im_id"], r["obj_id"], r["gt_id"]): r for r in recs}


def xyz_rgb(xyz, valid):
    """(3, S, S) normalised object coordinates -> RGB image, white where invalid."""
    img = np.clip((np.transpose(xyz, (1, 2, 0)) + 1) / 2, 0, 1)
    img[~valid] = 1.0
    return img


def legend(fig, items, y=1.0, ncol=None):
    handles = [Line2D([], [], color=c, lw=3, ls=ls, label=lab) for lab, c, ls in items]
    fig.legend(handles=handles, loc="upper center", ncol=ncol or len(items), bbox_to_anchor=(0.5, y),
               fontsize=12)


# ----------------------------------------------------------------------------- intro / method
def datasets_figure():
    picks = [("LM-O", LMO, "test", 2, 773, "8 objects, heavy occlusion"),
             ("YCB-V", os.path.join(ROOT, "ycbv"), "test", None, None, "21 textured household objects"),
             ("T-LESS", os.path.join(ROOT, "tless"), "test_primesense", None, None,
              "30 textureless parts, mostly symmetric")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (name, d, split, sc, im, cap) in zip(axs, picks):
        if sc is None:
            tg = json.load(open(os.path.join(d, "test_targets_bop19.json")))
            counts = {}
            for t in tg:
                counts[(t["scene_id"], t["im_id"])] = counts.get((t["scene_id"], t["im_id"]), 0) + t["inst_count"]
            sc, im = max(counts, key=counts.get)
        ax.imshow(rgb(os.path.join(d, split, f"{sc:06d}", "rgb", f"{im:06d}.png")))
        ax.set_title(name, fontsize=16, weight="bold")
        ax.set_xlabel(cap, fontsize=13)
        image_axes(ax)
    fig.tight_layout()
    save(fig, "img_datasets.png")


def pbr_vs_real():
    pbr = rgb(os.path.join(ROOT, "lm", "train_pbr", "000003", "rgb", "000012.jpg"))
    real = lmo_test_image(2, 773)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, img, t in ((axs[0], pbr, "Training: synthetic (PBR) render"), (axs[1], real, "Test: real photo (LM-O)")):
        ax.imshow(img)
        ax.set_title(t, fontsize=15)
        image_axes(ax)
    fig.tight_layout()
    save(fig, "img_pbr_vs_real.png")


def speed_figure():
    boxes = json.load(open(os.path.join(DATA, "SPEED_FIXED", "speed_bbox_annotations.json")))
    for name, b in boxes.items():
        path = glob.glob(os.path.join(DATA, "SPEED_FIXED", "images", "*", name))
        if path:
            break
    img = rgb(path[0])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.imshow(img, cmap="gray")
    ax.plot([b["x1"], b["x2"], b["x2"], b["x1"], b["x1"]], [b["y1"], b["y1"], b["y2"], b["y2"], b["y1"]],
            color=PRED2_COLOR, lw=2.5)
    ax.set_title("FastPose-ViT's task: one spacecraft (SPEED)", fontsize=15)
    image_axes(ax)
    save(fig, "img_speed_spacecraft.png")


def val_vs_test():
    val, test = load_index("lmo", "val_real"), load_index("lmo", "test")
    objs = [1, 8, 9]
    fig, axs = plt.subplots(2, 3, figsize=(10, 7))
    for c, obj in enumerate(objs):
        for r, (idx, lo, hi, lab) in enumerate(((val, 0.97, 1.01, "Validation: LM, not occluded"),
                                                  (test, 0.35, 0.6, "Test: LM-O, occluded"))):
            rows = [i for i in rows_for_objects(idx, [obj]) if lo <= idx["visib_fract"][i] < hi]
            row = rows[len(rows) // 3]
            crop = crop_image(rgb(image_path(idx, row)), bop_bbox_to_xyxy(idx["bbox_visib"][row]), 256)
            axs[r, c].imshow(crop)
            image_axes(axs[r, c])
            axs[r, c].set_xlabel(f"{NAMES[obj]}, {100 * idx['visib_fract'][row]:.0f} % visible", fontsize=12)
            if c == 0:
                axs[r, c].set_ylabel(lab, fontsize=13)
    fig.tight_layout()
    save(fig, "img_val_vs_test.png")


def metric_depth():
    """A pose 5 % too far along the line of sight: 2D almost identical, 3D clearly wrong."""
    gt = inout.load_json(os.path.join(LMO, "test", "000002", "scene_gt.json"), keys_to_int=True)[773]
    cam = inout.load_json(os.path.join(LMO, "test", "000002", "scene_camera.json"), keys_to_int=True)[773]
    K = np.array(cam["cam_K"]).reshape(3, 3)
    g = next(x for x in gt if x["obj_id"] == 8)
    R = np.array(g["cam_R_m2c"]).reshape(3, 3)
    t = np.array(g["cam_t_m2c"]).reshape(3, 1)
    t2 = t * 1.05
    pts = inout.load_ply(os.path.join(LMO, "models_eval", "obj_000008.ply"))["pts"]
    syms = misc.get_symmetry_transformations(INFO[8], max_sym_disc_step=0.01)
    mspd = pose_error.mspd(R, t2, R, t, K, pts, syms)
    mssd = pose_error.mssd(R, t2, R, t, pts, syms)
    img = lmo_test_image(2, 773)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    uv1 = draw_box(axs[0], R, t, K, 8, GT_COLOR, 2.8)
    uv2 = draw_box(axs[0], R, t2, K, 8, PRED_COLOR, 2.0, (0, (3, 2)))
    axs[0].imshow(img)
    zoom(axs[0], [uv1, uv2], img)
    image_axes(axs[0])
    axs[0].set_title(f"In the image: {mspd:.0f} px apart (MSPD)", fontsize=15)
    ax = axs[1]
    z0 = float(t[2, 0])
    d = INFO[8]["diameter"]
    for z, c, lab, ls in ((z0, GT_COLOR, "true position", "-"), (z0 * 1.05, PRED_COLOR, "prediction", "--")):
        ax.add_patch(plt.Rectangle((-d / 2, z - d / 6), d, d / 3, fill=False, ec=c, lw=2.5, ls=ls))
        ax.plot([0], [z], "o", color=c, ms=7)
        ax.text(d / 2 + 15, z, lab, va="center", fontsize=12, color=c)
    ax.annotate("", xy=(-d / 2 - 25, z0 * 1.05), xytext=(-d / 2 - 25, z0),
                arrowprops=dict(arrowstyle="<->", color=GREY_DARK, lw=1.8))
    ax.text(-d / 2 - 40, z0 * 1.025, f"{0.05 * z0:.0f} mm", ha="right", va="center", fontsize=14)
    ax.plot([0, 0], [z0 - 250, z0 + 250], color=GREY_LIGHT, ls="--", lw=1)
    ax.text(0, z0 - 235, "line of sight (camera is %.1f m below)" % (z0 / 1000), ha="center", fontsize=11,
            color=GREY_DARK)
    ax.set_xlim(-d * 1.3, d * 1.6)
    ax.set_ylim(z0 - 250, z0 + 250)
    ax.set_title(f"Seen from above: {mssd:.0f} mm apart (MSSD)", fontsize=15)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("distance from the camera [mm]")
    legend(fig, [("ground truth", GT_COLOR, "-"), ("same pose, 5 % farther along the line of sight", PRED_COLOR, "--")],
           y=1.07)
    fig.tight_layout()
    save(fig, "img_metric_depth_ambiguity.png")


def crop_framings():
    idx = load_index("lmo", "test")
    rows = [i for i in rows_for_objects(idx, [9]) if 0.6 < idx["visib_fract"][i] < 0.8]
    row = rows[len(rows) // 2]
    img = rgb(image_path(idx, row))
    box = bop_bbox_to_xyxy(idx["bbox_visib"][row])
    variants = [("Black bands (kept)", False, 1.0), ("Image instead of bands", True, 1.0),
                ("Context 1.25 × box", True, 1.25), ("Context 1.5 × box", True, 1.5)]
    fig, axs = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (t, ctx, s) in zip(axs, variants):
        ax.imshow(crop_image(img, box, 256, context=ctx, scale=s))
        ax.set_title(t, fontsize=14, color=ACCENT if not ctx else GREY_DARK)
        image_axes(ax)
    fig.tight_layout()
    save(fig, "img_crop_framings.png")


def detector_boxes():
    from src.bop_evaluate import assign_detections
    idx = load_index("lmo", "test")
    det_path = glob.glob(f"{NAS}/datasets/bop_detections/default_task1/bop23_default_detections_for_task1/"
                         "gdrnppdet-pbr/gdrnppdet-pbr_lmo-test_*.json")[0]
    det = assign_detections(idx, det_path)
    ok = ~np.isnan(det["score"])
    ious, offs = [], []
    for i in np.flatnonzero(ok):
        a = bop_bbox_to_xyxy(det["bbox"][i])
        b = bop_bbox_to_xyxy(idx["bbox_visib"][i])
        w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = w * h
        ious.append(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))
        bw, bh = b[2] - b[0], b[3] - b[1]
        offs += [(a[0] - b[0]) / bw, (a[2] - b[2]) / bw, (a[1] - b[1]) / bh, (a[3] - b[3]) / bh]
    ious, offs = np.array(ious), np.clip(np.array(offs), -0.5, 0.5)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    axs[0].hist(ious, bins=40, range=(0, 1), color=GREY)
    axs[0].axvline(np.mean(ious), color=ACCENT, lw=2)
    axs[0].text(np.mean(ious) - 0.02, axs[0].get_ylim()[1] * 0.9, f"mean IoU {np.mean(ious):.2f}", ha="right",
                color=ACCENT, fontsize=13)
    axs[0].set_xlabel("IoU of the detector box with the true visible box")
    axs[0].set_ylabel("instances (LM-O test)")
    axs[0].set_title("Detector boxes are not ground-truth boxes")
    axs[1].hist(offs, bins=50, color=GREY)
    axs[1].axvspan(-0.1, 0.1, color=ACCENT, alpha=0.15)
    inside = np.mean(np.abs(offs) <= 0.1)
    axs[1].text(0.12, axs[1].get_ylim()[1] * 0.85, f"±10 % training jitter\ncovers {100 * inside:.0f} % of the edges",
                color=ACCENT, fontsize=12)
    axs[1].set_xlabel("edge offset, detector − truth (fraction of the box size)")
    axs[1].set_title("Where each box edge lands")
    fig.tight_layout()
    save(fig, "img_detector_boxes.png")
    print(f"detected {ok.sum()} / {len(ok)}; mean IoU {ious.mean():.3f}; edges within 10 %: {inside:.3f}")


def symmetric_targets():
    """Same crop, two equally correct XYZ labels: the annotated pose and its symmetric twin."""
    idx = load_index("lmo", "train")
    ds = BOPDataset(dataset="lmo", split="train", index=idx, img_size=256, dense_size=64, augment=False)
    centre, half = ds.xyz_centre, ds.xyz_half
    fig, axs = plt.subplots(2, 3, figsize=(10, 7))
    for r, obj in enumerate((10, 11)):
        rows = [i for i in rows_for_objects(idx, [obj]) if idx["visib_fract"][i] > 0.95
                and idx["px_count_visib"][i] > 6000]
        row = rows[7]
        box = bop_bbox_to_xyxy(idx["bbox_visib"][row])
        crop = crop_image(ds.load_image(row), box, 256)
        _, xyz, valid = ds.dense_targets(row, box)
        o = int(idx["obj_idx"][row])
        syms = misc.get_symmetry_transformations(INFO[obj], max_sym_disc_step=0.01)
        S = next(s for s in syms if not np.allclose(s["R"], np.eye(3)))
        X = np.transpose(xyz, (1, 2, 0)) * half[o] + centre[o]
        X2 = (X - S["t"].reshape(1, 1, 3)) @ S["R"]  # rows: Sᵀ(X - s)
        xyz2 = np.transpose((X2 - centre[o]) / half[o], (2, 0, 1))
        for c, (im, t) in enumerate(((crop, f"{NAMES[obj]} crop"), (xyz_rgb(xyz, valid), "XYZ label of the annotated pose"),
                                     (xyz_rgb(xyz2, valid), "XYZ label of the symmetric pose"))):
            axs[r, c].imshow(im, interpolation="nearest")
            axs[r, c].set_title(t, fontsize=12)
            image_axes(axs[r, c])
    fig.suptitle("Symmetric object: one image, two correct labels (colour = 3D point on the object)",
                 fontsize=14, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "img_symmetric_targets.png")


def instance_panels(name, title, keys_colors, pick, n=3, sub=None):
    """Crops of n instances with the ground truth and several predictions (3D boxes)."""
    recs = {k: by_instance(records(k)) for k, _, _ in keys_colors}
    chosen = pick(recs)[:n]
    fig, axs = plt.subplots(1, len(chosen), figsize=(4.6 * len(chosen), 5.2), squeeze=False)
    for ax, key in zip(axs[0], chosen):
        r0 = recs[keys_colors[0][0]][key]
        img = lmo_test_image(key[0], key[1])
        ax.imshow(img)
        uvs = [draw_box(ax, r0["R_g"], r0["t_g"], r0["K"], key[2], GT_COLOR, 3.0)]
        lines = []
        for k, lab, col in keys_colors:
            r = recs[k][key]
            uvs.append(draw_box(ax, r["R_e"], r["t_e"], r["K"], key[2], col, 2.0, (0, (3, 2))))
            lines.append(f"{lab}: {r['t_err'] / 10:.1f} cm" + (f" ({abs(r['dz']) / 10:.1f} along the view)"
                                                                if sub == "dz" else f", {r['r_err']:.0f}°"))
        zoom(ax, uvs, img)
        image_axes(ax)
        ax.set_title(f"{NAMES[key[2]]}, {100 * r0['visib']:.0f} % visible", fontsize=14)
        ax.set_xlabel("\n".join(lines), fontsize=11.5)
    legend(fig, [("ground truth", GT_COLOR, "-")] + [(lab, col, "--") for _, lab, col in keys_colors], y=1.06)
    fig.suptitle(title, fontsize=15, y=1.13)
    fig.tight_layout()
    save(fig, name)


def regression_vs_pnp():
    def pick(recs):
        dr, pnp = recs["win_dr"], recs["win_pnp"]
        cand = []
        for k, a in dr.items():
            b = pnp.get(k)
            if not (a["found"] and b and b["found"]) or a["visib"] < 0.6:
                continue
            x, y, w, h = a["bbox"]
            if x < 20 or y < 20 or x + w > 620 or y + h > 460:  # keep the box inside the image
                continue
            if a["mssd_rel"] > 0.12 and b["mssd_rel"] < 0.05 and abs(a["dz"]) > 0.8 * a["t_err"]:
                cand.append((a["mssd_rel"] - b["mssd_rel"], k))
        out, seen = [], set()
        for _, k in sorted(cand, reverse=True):
            if k[2] not in seen:
                out.append(k)
                seen.add(k[2])
        return out
    instance_panels("img_regression_vs_pnp.png",
                    "Same ViT-L network: the regression head misjudges the distance, PnP gets it right",
                    [("win_dr", "regression head", PRED2_COLOR), ("win_pnp", "PnP on mask + XYZ", PRED_COLOR)],
                    pick, sub="dz")


def symmetry_failure():
    def pick(recs):
        a, b = recs["plain_drrot"], recs["sym_drrot"]
        cand = [(r["mssd_rel"] - b[k]["mssd_rel"], k) for k, r in a.items()
                if k[2] in (10, 11) and r["found"] and k in b and b[k]["found"] and r["visib"] > 0.5
                and b[k]["mssd_rel"] < 0.08 and r["mssd_rel"] > 0.2]
        cand.sort(reverse=True)
        out = []
        for obj in (10, 11):
            out += [k for _, k in cand if k[2] == obj][:1]
        return out + [k for _, k in cand if k not in out][:1]
    instance_panels("img_symmetry_failure.png",
                    "Regressed rotation + PnP translation (ViT-B, seed b): plain vs symmetric XYZ targets",
                    [("plain_drrot", "plain targets", PRED2_COLOR), ("sym_drrot", "symmetric targets", PRED_COLOR)],
                    pick)


def refiner():
    def pick(recs):
        a, b = recs["ref_r0"], recs["ref_r1"]
        cand = [(r["mssd_rel"] - b[k]["mssd_rel"], k) for k, r in a.items()
                if r["found"] and k in b and b[k]["found"] and r["visib"] > 0.6 and r["mssd_rel"] > 0.12
                and b[k]["mssd_rel"] < 0.05]
        out, seen = [], set()
        for _, k in sorted(cand, reverse=True):
            if k[2] not in seen:
                out.append(k)
                seen.add(k[2])
        return out
    instance_panels("img_refiner_on_regression.png",
                    "Own render-and-compare refiner on direct-regression poses (1 iteration)",
                    [("ref_r0", "before", PRED2_COLOR), ("ref_r1", "after", PRED_COLOR)], pick)


# ----------------------------------------------------------------------------- GPU: dense outputs
def gpu_figures():
    import albumentations as A
    import torch
    from torch.amp import autocast

    from src.bop_evaluate import build_model
    from src.engine import forward_dense

    device = torch.device("cuda")
    idx = load_index("lmo", "test")

    def run(weights, vit, size, rows, index, transform=None, split="test"):
        args = argparse.Namespace(dataset="lmo", vit_model=vit, object_conditioning="token",
                                  model_weights=weights, dense_heads=True, dense_size=64)
        model = build_model(args, device)
        ds = BOPDataset(dataset="lmo", split=split, index=select_rows(index, rows), img_size=size,
                        dense_size=64, augment=False)
        batch = [ds[i] for i in range(len(ds))]
        images = torch.stack([b["images"] for b in batch])
        mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
        shown, erased = [], []
        for i in range(len(images)):
            img = images[i].permute(1, 2, 0).numpy() * std + mean
            if transform is not None:
                res = transform(image=img.astype(np.float32), mask=np.zeros(img.shape[:2], np.uint8))
                img = res["image"]
                images[i] = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)).float()
                erased.append(res["mask"] > 0)
            shown.append(np.clip(img, 0, 1))
        with torch.no_grad(), autocast("cuda"):
            _, _, dense = forward_dense(model, images.to(device),
                                        torch.tensor([b["obj_idx"] for b in batch]).to(device), merge_outputs=True)
        dense = dense.float().cpu().numpy()
        del model
        torch.cuda.empty_cache()
        return batch, shown, dense, erased

    # 1. predicted mask and XYZ of the final model (ViT-L/512) on LM-O test, ground-truth boxes
    rows = [i for i in np.flatnonzero((idx["scene_id"] == 2) & (idx["im_id"] == 773))
            if idx["obj_id"][i] in (1, 8, 9, 6)]
    batch, shown, dense, _ = run(f"{WIN}/model.pth", "vit_l_16_512", 512, rows, idx)
    titles = ["Input crop", "True visible mask", "Predicted mask", "True XYZ", "Predicted XYZ"]
    fig, axs = plt.subplots(len(batch), 5, figsize=(12.5, 2.65 * len(batch)))
    for r, (b, img, d) in enumerate(zip(batch, shown, dense)):
        m_true = b["mask"][0].numpy() > 0
        m_pred = d[0] > 0
        ims = [img, m_true, m_pred, xyz_rgb(b["xyz"].numpy(), b["xyz_valid"][0].numpy() > 0),
               xyz_rgb(d[1:4], m_pred)]
        for c, im in enumerate(ims):
            axs[r, c].imshow(im, cmap="gray_r" if im.ndim == 2 else None, interpolation="nearest")
            image_axes(axs[r, c])
            if r == 0:
                axs[r, c].set_title(titles[c], fontsize=13)
        axs[r, 0].set_ylabel(NAMES[b["obj_id"]], fontsize=13)
    fig.tight_layout()
    save(fig, "img_dense_predictions.png")
    np.savez(os.path.join(os.path.dirname(OUT), ".cache", "dense_example.npz"), crop=shown[1],
             mask=dense[1][0] > 0, xyz=xyz_rgb(dense[1][1:4], dense[1][0] > 0))

    # 2. occlusion rectangles on LM real validation crops (ViT-B dense, seed a)
    val = load_index("lmo", "val_real")
    vrows = [rows_for_objects(val, [o])[40] for o in (8, 5, 6)]
    rect = A.Compose([A.CoarseDropout(num_holes_range=(2, 4), hole_height_range=(0.15, 0.3),
                                      hole_width_range=(0.15, 0.3), fill="random_uniform", fill_mask=1, p=1.0)],
                     seed=3)
    batch, shown, dense, erased = run(f"{RUNS}/lmo-m18-densex5-001/densex5/model.pth", "vit_b_16_384", 384,
                                      vrows, val, transform=rect, split="val_real")
    titles = ["Crop + occlusion rectangles", "True visible mask (clean)", "Predicted mask", "Predicted XYZ"]
    fig, axs = plt.subplots(len(batch), 4, figsize=(11, 2.8 * len(batch)))
    for r, (b, img, d) in enumerate(zip(batch, shown, dense)):
        ims = [img, b["mask"][0].numpy() > 0, d[0] > 0, xyz_rgb(d[1:4], d[0] > 0)]
        for c, im in enumerate(ims):
            axs[r, c].imshow(im, cmap="gray_r" if im.ndim == 2 else None, interpolation="nearest")
            image_axes(axs[r, c])
            if r == 0:
                axs[r, c].set_title(titles[c], fontsize=12)
        axs[r, 0].set_ylabel(NAMES[b["obj_id"]], fontsize=13)
    fig.suptitle("The model fills in the object under the rectangles (96 % of hidden pixels called visible)",
                 fontsize=13, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "img_occlusion_rectangles.png")


# ----------------------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, fc, ec=None, fs=12, color="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc,
                                ec=ec or fc, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, color=GREY_DARK, lw=1.6))


def inset(ax, img, x, y, s, title=None):
    ax.imshow(img, extent=(x, x + s, y, y + s), interpolation="nearest", zorder=3)
    if title:
        ax.text(x + s / 2, y + s + 0.12, title, ha="center", va="bottom", fontsize=11)


def diagrams():
    ex = np.load(os.path.join(os.path.dirname(OUT), ".cache", "dense_example.npz"))
    mask = np.where(ex["mask"][..., None], np.array([0.15, 0.15, 0.15]), 1.0)

    # dense head (slide C1)
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    inset(ax, ex["crop"], 0.1, 1.3, 1.8, "crop (512 px)")
    arrow(ax, 2.0, 2.2, 2.6, 2.2)
    box(ax, 2.6, 1.2, 2.4, 2.0, "ViT-L/16\n+ object class token", ACCENT, fs=13, color="white")
    arrow(ax, 5.0, 2.9, 5.7, 3.5)
    box(ax, 5.7, 3.1, 2.6, 0.9, "regression head:\n9 numbers (U, R′)", GREY_LIGHT, fs=11)
    arrow(ax, 5.0, 1.5, 5.7, 1.2)
    box(ax, 5.7, 0.6, 2.6, 1.2, "upsampling decoder\non the patch tokens", ACCENT_LIGHT, fs=11)
    arrow(ax, 8.3, 1.2, 8.8, 1.2)
    inset(ax, mask, 8.8, 0.35, 1.5, "visible mask 64²")
    inset(ax, ex["xyz"], 10.45, 0.35, 1.5, "XYZ map 64²")
    arrow(ax, 12.0, 1.1, 12.4, 1.1)
    box(ax, 12.4, 0.5, 1.5, 1.2, "PnP-RANSAC\n+ LM", GREY_DARK, fs=11, color="white")
    ax.text(12.4 + 0.75, 1.95, "6D pose", ha="center", fontsize=12, weight="bold")
    ax.text(8.3 + 2.0, 3.55, "used for training (auxiliary loss)\nand as a fall-back pose", fontsize=10.5,
            color=GREY_DARK, va="center")
    ax.text(0.1, 4.35, "Loss = 2·L_T + 1·L_R (symmetric) + 1·BCE(mask) + 5·L1(XYZ)", fontsize=12, color=GREY_DARK)
    save(fig, "img_dense_head_diagram.png")

    # final pipeline (slide 13)
    img = lmo_test_image(2, 773)
    fig, ax = plt.subplots(figsize=(16, 5.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.imshow(img, extent=(0.1, 2.9, 2.0, 4.1), zorder=3)
    ax.text(1.5, 4.2, "RGB image", ha="center", fontsize=12)
    arrow(ax, 3.0, 3.05, 3.5, 3.05)
    box(ax, 3.5, 2.5, 1.7, 1.1, "BOP default\ndetector", GREY_LIGHT, fs=11)
    arrow(ax, 5.2, 3.05, 5.6, 3.05)
    inset(ax, ex["crop"], 5.6, 2.3, 1.5, "square crop,\nblack bands")
    arrow(ax, 7.2, 3.05, 7.6, 3.05)
    box(ax, 7.6, 2.3, 2.1, 1.5, "ViT-L/16, 512 px\nSWAG-pretrained\n+ class token", ACCENT, fs=11, color="white")
    arrow(ax, 9.7, 3.05, 10.1, 3.05)
    inset(ax, mask, 10.1, 2.45, 1.2, "mask")
    inset(ax, ex["xyz"], 11.4, 2.45, 1.2, "XYZ")
    arrow(ax, 12.7, 3.05, 13.1, 3.05)
    box(ax, 13.1, 2.5, 1.3, 1.1, "PnP-RANSAC\n+ LM", GREY_DARK, fs=11, color="white")
    arrow(ax, 14.4, 3.05, 14.7, 3.05)
    box(ax, 14.7, 2.5, 1.2, 1.1, "average\n2 seeds", ACCENT_LIGHT, fs=11)
    box(ax, 13.1, 4.3, 2.8, 0.8, "optional: + depth image\n(distance correction, RGB-D)", "white", ec=GREY, fs=10.5,
        color=GREY_DARK)
    ax.text(0.1, 1.3, "Training: PBR images only · domain_gap pixel augmentation (p 0.5) · occlusion rectangles · "
            "10 % box jitter · symmetric rotation loss and XYZ targets", fontsize=12, color=GREY_DARK)
    ax.text(0.1, 0.75, "Loss 2·L_T + 1·L_R + 1·BCE(mask) + 5·L1(XYZ) · x4 budget (169k samples / epoch), 150 epochs",
            fontsize=12, color=GREY_DARK)
    save(fig, "img_final_pipeline.png")


# ----------------------------------------------------------------------------- copies
def copies():
    src = {
        "img_pose_example_lmo.png": f"{NAS}/results/figures/pose_example_lmo_im773.png",
        "img_baseline_diagram.png": f"{REPO}/paper/figures/teaser_diagram.png",
        "img_augmentations.png": f"{REPO}/vis/figures/04_augmentations.png",
        "img_depth_bias.png": f"{REPO}/paper/figures/depth_bias.png",
    }
    for name, path in src.items():
        shutil.copy(path, os.path.join(OUT, name))
        print(os.path.join(OUT, name))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if which == "copy":
        copies()
    elif which == "cpu":
        for f in (datasets_figure, pbr_vs_real, speed_figure, val_vs_test, metric_depth, crop_framings,
                  detector_boxes, symmetric_targets, regression_vs_pnp, symmetry_failure, refiner):
            try:
                f()
            except Exception as e:  # keep going, report at the end
                import traceback
                traceback.print_exc()
                print("FAILED", f.__name__, e)
    elif which == "gpu":
        gpu_figures()
        diagrams()
    elif which == "diagrams":
        diagrams()
