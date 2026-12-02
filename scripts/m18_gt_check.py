"""Check the dense targets of a dataset (M18): do the ground-truth mask + XYZ give back the pose?

For random instances of a split, the targets of BOPDataset (the ones the network is trained on) are
fed to the PnP of src/pnp.py as if they were a perfect prediction, and the recovered pose is
compared with the pose they should encode:
  - "gt": the targets as they are -> the GT pose.
  - "sym": the targets moved to a random symmetry S of the object (the code of
    --dense_symmetric_xyz) -> the equivalent pose (R·S, t + R·s). Symmetric objects only.
Errors are rotation (degrees) and translation (mm) to that pose. Read only.

Usage (repo root): PYTHONPATH=. .venv/bin/python scripts/m18_gt_check.py ycbv [--n 600] [--size 64]
"""
import argparse
import json

import numpy as np
import torch

from src.bop_dataset import SPLITS, BOPDataset, default_bop_root, symmetry_table
from src.losses import SymmetricRotation6DLoss
from src.pnp import dense_correspondences, pose_from_pnp


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset", choices=sorted(SPLITS))
    parser.add_argument("--split", default="val_pbr")
    parser.add_argument("--n", type=int, default=600, help="instances, spread over the objects")
    parser.add_argument("--size", type=int, default=64, help="--dense_size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--real_only", action="store_true", help="only the real-image rows of a train_mix split (source > 0)")
    args = parser.parse_args()

    data = BOPDataset(args.dataset, args.split, img_size=384, augment=False, dense_size=args.size)
    obj_ids = SPLITS[args.dataset]["obj_ids"]
    R_sym, t_sym = symmetry_table(default_bop_root(), SPLITS[args.dataset]["models_dataset"], obj_ids)
    criterion = SymmetricRotation6DLoss(torch.from_numpy(R_sym), torch.from_numpy(t_sym))
    centre, half = np.asarray(data.xyz_centre), np.asarray(data.xyz_half)
    n_sym = np.array([1 + sum(not (np.allclose(R_sym[o, k], np.eye(3)) and np.allclose(t_sym[o, k], 0))
                              for k in range(1, R_sym.shape[1])) for o in range(len(obj_ids))])
    rng = np.random.default_rng(args.seed)
    obj = np.asarray(data.index["obj_idx"])
    keep = np.asarray(data.index["source"]) > 0 if args.real_only else np.ones(len(obj), dtype=bool)
    per_object = max(1, args.n // len(obj_ids))
    rows = np.concatenate([rng.choice(np.flatnonzero((obj == o) & keep), min(per_object, int(((obj == o) & keep).sum())),
                                      replace=False) for o in range(len(obj_ids)) if ((obj == o) & keep).any()])
    results = {"gt": [], "sym": []}
    for row in rows:
        sample = data[int(row)]
        o = int(sample["obj_idx"])
        R, t = sample["R_m2c"].numpy().astype(np.float64), sample["t_m2c"].numpy().astype(np.float64)
        U, _, Vt = np.linalg.svd(R)  # as the dataset: the nearest rotation
        R = U @ Vt
        cases = [("gt", sample["xyz"].numpy(), R, t)]
        if n_sym[o] > 1:
            k = int(rng.integers(1, n_sym[o]))
            moved = criterion.symmetric_xyz(
                sample["xyz"][None], torch.tensor([k]), torch.tensor([o]),
                torch.from_numpy(centre).float(), torch.from_numpy(half).float())[0].numpy()
            cases.append(("sym", moved, R @ R_sym[o, k], t + R @ t_sym[o, k]))
        valid = np.asarray(sample["xyz_valid"]).reshape(args.size, args.size) > 0
        for name, xyz, R_ref, t_ref in cases:
            dense = np.concatenate([np.where(valid, 10.0, -10.0)[None], xyz])
            corr = dense_correspondences(dense, sample["bboxes"].numpy(), centre[o], half[o])
            pose = pose_from_pnp(corr, sample["K"].numpy().astype(np.float64))
            if pose is None:
                results[name].append((o, np.inf, np.inf, len(corr)))
                continue
            results[name].append((o, angle_deg(pose[0], R_ref), float(np.linalg.norm(pose[1] - t_ref)), len(corr)))
    out = {"dataset": args.dataset, "split": args.split, "real_only": args.real_only, "rows_checked": int(len(rows)), "size": args.size,
           "objects": len(obj_ids), "symmetric_objects": int((n_sym > 1).sum())}
    for name, values in results.items():
        if not values:
            continue
        v = np.array(values, dtype=np.float64)
        ok = np.isfinite(v[:, 1])
        out[name] = {"instances": len(v), "pnp_failed": int((~ok).sum()),
                     "rot_deg_median": round(float(np.median(v[ok, 1])), 3),
                     "rot_deg_p90": round(float(np.percentile(v[ok, 1], 90)), 3),
                     "trans_mm_median": round(float(np.median(v[ok, 2])), 3),
                     "trans_mm_p90": round(float(np.percentile(v[ok, 2], 90)), 3),
                     "within_5deg_5mm_percent": round(100 * float(np.mean((v[:, 1] < 5) & (v[:, 2] < 5))), 1),
                     "correspondences_median": int(np.median(v[:, 3]))}
        worst = {}
        for o in np.unique(v[ok, 0]).astype(int):
            worst[obj_ids[o]] = float(np.median(v[ok & (v[:, 0] == o), 1]))
        out[name]["worst_objects_rot_deg_median"] = {
            int(k): round(x, 2) for k, x in sorted(worst.items(), key=lambda kv: -kv[1])[:3]}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
