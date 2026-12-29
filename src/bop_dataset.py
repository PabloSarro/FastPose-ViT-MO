# This file contains the BOP dataset: an index with one row per object instance, and BOPDataset,
# which turns a row into a square crop with pose labels
#
# The index is built from the standard BOP tree (scripts/make_bop_tree.sh) and cached as a single
# .npz of numpy arrays, so DataLoader workers share it without per-sample JSON parsing.

import argparse
import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass

import albumentations as A
import cv2
import numpy as np
import torch
from albucore import add_weighted, maybe_process_in_chunks, preserve_channel_dim, uint8_io
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, Sampler

from src.camera import Camera
from src.datasets import random_bbox_augmentation
from src.distributed import shard
from src.utils import (
    DEPTH_MODES,
    get_apparent_orientation,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    translation_to_bbox_relative_translation,
)

# Fix OpenCV threading conflicts with PyTorch DataLoader workers (as src/datasets.py)
cv2.setNumThreads(0)

# 2: img_wh read from each scene's images (T-LESS images are 720 x 540 and train_primesense
# 400 x 400, not the 1280 x 1024 of camera_primesense.json); Source.exclude_targets (M17)
INDEX_VERSION = 2

# Objects of LM-O (the 8 LM objects that appear in the LM-O test scene)
LMO_OBJ_IDS = (1, 5, 6, 8, 9, 10, 11, 12)
# Objects of YCB-V (all 21; 13 and 18 have a continuous symmetry)
YCBV_OBJ_IDS = tuple(range(1, 22))
# Objects of T-LESS (all 30; 27 symmetric, 11 of them with a continuous symmetry)
TLESS_OBJ_IDS = tuple(range(1, 31))
# YCB-V train_real: scenes 0-47 (uw camera, like the test images) and 60-91 (cmu camera).
YCBV_REAL_VAL_SCENES = (7, 21, 33, 45)
YCBV_REAL_TRAIN_SCENES = tuple(
    s for s in (*range(0, 48), *range(60, 92)) if s not in YCBV_REAL_VAL_SCENES
)
# T-LESS train_primesense (M17): one object per scene on a turntable, images in rings of 72 views
# (5 deg azimuth steps), elevation +85 deg down to -85 deg (scenes 19 and 20: the upper 9 rings).
# The real validation = rings 1, 4, 7 (elevations ~74, 42, 10 deg): 216 images per object.
TLESS_REAL_VAL_IMAGES = tuple(72 * ring + j for ring in (1, 4, 7) for j in range(72))


@dataclass(frozen=True)
class Source:
    """One BOP split folder (or part of it) that contributes rows to an index.

    Attributes:
        dataset: BOP dataset folder, e.g. "lm".
        split: Split folder inside it, e.g. "train_pbr" or "test".
        scenes: Scene ids to use, or None for all scenes in the folder.
        targets: If True, keep only the instances listed in the dataset's test_targets_bop19.json
            (the official evaluation targets), without the visibility filter.
        exclude_targets: If True, leave out every image listed in the dataset's
            test_targets_bop19.json (M17: LM real training images without the LM BOP19 images,
            which are the LM-O validation set `val_real`).
        images: If given, keep only these image ids (in every scene); skip_images: leave these
            image ids out (M17: T-LESS real validation rings).
    """

    dataset: str
    split: str
    scenes: tuple | None = None
    targets: bool = False
    exclude_targets: bool = False
    images: tuple | None = None
    skip_images: tuple = ()


# Splits per target dataset (see TASKS.md §5). LM-O has no training images of its own: the BOP
# practice is to train on LM's PBR images. LM test scene 2 is the LM-O test sequence, so it is
# left out of val.
SPLITS = {
    "lmo": {
        "obj_ids": LMO_OBJ_IDS,
        "models_dataset": "lmo",
        "train": (Source("lm", "train_pbr", tuple(range(0, 48))),),
        "val_pbr": (Source("lm", "train_pbr", (48, 49)),),
        "val_real": (Source("lm", "test", LMO_OBJ_IDS, targets=True),),
        "val": (
            Source("lm", "train_pbr", (48, 49)),
            Source("lm", "test", LMO_OBJ_IDS, targets=True),
        ),
        "test": (Source("lmo", "test", targets=True),),
        # M17 (supervisor 2026-11-18): PBR + the real LM images of the 8 objects. LM test scene 2
        # is the LM-O test sequence and is never used; the 200 BOP19 images per object (val_real)
        # are left out, so validation stays the same as for the PBR-only models (their nearest
        # training views are ~5 deg away: the real validation favours the real-trained models a
        # little; the LM-O test does not).
        "train_mix": (
            Source("lm", "train_pbr", tuple(range(0, 48))),
            Source("lm", "test_all", LMO_OBJ_IDS, exclude_targets=True),
        ),
    },
    # YCB-V (M8): PBR only, as train_real is incomplete in our copy (TASKS.md §5). There is no
    # usable real val: test_all holds more frames of the same 12 test videos (a leak), so val is
    # the held-out PBR scenes 48-49 only. Two real cameras (uw, cmu): K is per image anyway.
    "ycbv": {
        "obj_ids": YCBV_OBJ_IDS,
        "models_dataset": "ycbv",
        "train": (Source("ycbv", "train_pbr", tuple(range(0, 48))),),
        "val_pbr": (Source("ycbv", "train_pbr", (48, 49)),),
        "val": (Source("ycbv", "train_pbr", (48, 49)),),
        "test": (Source("ycbv", "test", targets=True),),
        # M11 B3 (user, 2026-11-17): real training images. `train_real_full` is the complete
        # train_real (80 scenes, 000000-000091; the cluster copy has 3), extracted by hand into
        # $NAS_HOME/datasets/ycbv_train_real and linked into the tree (TASKS.md D8). The test
        # scenes (48-59) are not in it. Four whole uw-camera videos are held out as real val.
        "train_mix": (
            Source("ycbv", "train_pbr", tuple(range(0, 48))),
            Source("ycbv", "train_real_full", YCBV_REAL_TRAIN_SCENES),
        ),
        "val_real": (Source("ycbv", "train_real_full", YCBV_REAL_VAL_SCENES),),
    },
    # T-LESS (M10, user 2026-11-08): PBR only, as LM-O / YCB-V. Real test images from the
    # Primesense sensor (BOP split "test", folder test_primesense); up to 7 instances of the same
    # object per image (D6): each instance is one row, as everywhere. Val = held-out PBR scenes.
    "tless": {
        "obj_ids": TLESS_OBJ_IDS,
        "models_dataset": "tless",
        "train": (Source("tless", "train_pbr", tuple(range(0, 48))),),
        "val_pbr": (Source("tless", "train_pbr", (48, 49)),),
        "val": (Source("tless", "train_pbr", (48, 49)),),
        "test": (Source("tless", "test_primesense", targets=True),),
        # M17: PBR + the real train_primesense images (black background: train with
        # --bop_real_background), without the validation rings
        "train_mix": (
            Source("tless", "train_pbr", tuple(range(0, 48))),
            Source("tless", "train_primesense", skip_images=TLESS_REAL_VAL_IMAGES),
        ),
        "val_real": (Source("tless", "train_primesense", images=TLESS_REAL_VAL_IMAGES),),
    },
}

INT_COLUMNS = ("source", "scene_id", "im_id", "gt_id", "obj_id", "obj_idx")
# Per-source and per-object tables (not per row)
TABLE_KEYS = ("source_dirs", "source_exts", "obj_ids", "diameters", "symmetric")


def select_rows(index: dict, rows) -> dict:
    """Index restricted to the given rows (per-object and per-source tables are kept)."""
    rows = np.asarray(rows)
    n = len(index["source"])
    return {
        k: (v[rows] if v.ndim and len(v) == n and k not in TABLE_KEYS else v)
        for k, v in index.items()
    }


def rows_for_objects(index: dict, obj_ids) -> np.ndarray:
    """Rows of the given BOP object ids."""
    return np.flatnonzero(np.isin(index["obj_id"], np.asarray(obj_ids)))


class ObjectBalancedSampler(Sampler):
    """Virtual epochs with the same number of samples of every object.

    Each epoch draws samples_per_epoch // n_objects instances of every object, then shuffles them
    all. Every object walks through its own random permutations, so an instance comes back only
    after all instances of its object were seen. The order depends only on (seed, epoch): call
    set_epoch before each epoch, and a resumed run continues with the same samples.

    With DDP (world_size > 1), every rank builds the same epoch order and takes its own shard
    (src.distributed.shard), so the ranks see disjoint samples and together the whole epoch.
    """

    def __init__(
        self,
        obj_idx,
        samples_per_epoch: int,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        source=None,
        real_fraction: float | None = None,
    ):
        """real_fraction (M17, with `source`): each object's samples are this fraction from its rows
        of the later sources (the real images of a train_mix split, source > 0) and the rest from
        source 0 (PBR); an object without real rows takes all from PBR. None: draw from all rows
        alike (the row ratio decides), as before."""
        obj_idx = np.asarray(obj_idx)
        objects = np.unique(obj_idx)
        self.per_object = samples_per_epoch // len(objects)
        if self.per_object < 1:
            raise ValueError(f"samples_per_epoch {samples_per_epoch} < {len(objects)} objects")
        if real_fraction is None:
            self.groups = [np.flatnonzero(obj_idx == o) for o in objects]
            self.counts = [self.per_object] * len(objects)
        else:
            if source is None or not 0.0 <= real_fraction <= 1.0:
                raise ValueError("real_fraction needs `source` and a value in [0, 1]")
            source = np.asarray(source)
            self.groups, self.counts = [], []
            for o in objects:
                pbr = np.flatnonzero((obj_idx == o) & (source == 0))
                real = np.flatnonzero((obj_idx == o) & (source > 0))
                n_real = int(round(self.per_object * real_fraction)) if len(real) else 0
                if len(pbr) == 0:
                    n_real = self.per_object
                for rows, n in ((pbr, self.per_object - n_real), (real, n_real)):
                    if n:
                        self.groups.append(rows)
                        self.counts.append(n)
        self.n_objects = len(objects)
        self.seed = seed
        self.epoch = 0
        self.skip = 0
        self.rank, self.world_size = rank, world_size

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        """Choose the epoch; skip = samples of this rank already seen (resume inside an epoch).

        len() stays the length of the whole epoch, so schedules that count batches are unchanged.
        """
        self.epoch = epoch
        self.skip = skip

    def __len__(self) -> int:
        """Samples of this rank per epoch (all of them with world size 1)."""
        return sum(self.counts) // self.world_size

    def _draw(self, g: int, rows: np.ndarray) -> np.ndarray:
        """This epoch's slice of group g's endless sequence of permutations."""
        count = self.counts[g]
        n, pos, parts = len(rows), self.epoch * count, []
        end = pos + count
        while pos < end:
            p, off = divmod(pos, n)
            take = min(n - off, end - pos)
            perm = np.random.default_rng((self.seed, 1 + g, p)).permutation(n)
            parts.append(rows[perm[off : off + take]])
            pos += take
        return np.concatenate(parts)

    def __iter__(self):
        idx = np.concatenate([self._draw(g, rows) for g, rows in enumerate(self.groups)])
        np.random.default_rng((self.seed, 0, self.epoch)).shuffle(idx)
        return iter(shard(idx.tolist(), self.rank, self.world_size)[self.skip :])


def default_bop_root() -> str:
    """BOP tree root: $BOP_PATH, else $NAS_HOME/datasets/bop."""
    if os.environ.get("BOP_PATH"):
        return os.environ["BOP_PATH"]
    return os.path.join(os.environ.get("NAS_HOME", "."), "datasets", "bop")


def default_cache_dir() -> str:
    """Index cache folder: $NAS_HOME/cache/bop_index."""
    return os.path.join(os.environ.get("NAS_HOME", "."), "cache", "bop_index")


def _load_json(path: str):
    with open(path) as f:
        return json.load(f)


def _image_size(dataset_dir: str) -> tuple[int, int]:
    """(width, height) from camera.json, or from camera_*.json when a dataset has several cameras
    (YCB-V: camera_uw.json, camera_cmu.json), which must then share one image size."""
    path = os.path.join(dataset_dir, "camera.json")
    if os.path.exists(path):
        cam = _load_json(path)
        return cam["width"], cam["height"]
    sizes = {
        (cam["width"], cam["height"])
        for name in sorted(os.listdir(dataset_dir))
        if name.startswith("camera_") and name.endswith(".json")
        for cam in [_load_json(os.path.join(dataset_dir, name))]
    }
    if len(sizes) != 1:
        raise ValueError(f"Expected one image size in {dataset_dir}/camera*.json, found {sizes}")
    return sizes.pop()


def _scene_image_size(scene_dir: str) -> tuple[int, int]:
    """(width, height) of a scene's images, from its first RGB image (header only)."""
    from PIL import Image

    for name in sorted(os.listdir(os.path.join(scene_dir, "rgb"))):
        with Image.open(os.path.join(scene_dir, "rgb", name)) as im:
            return im.size
    raise FileNotFoundError(f"No images in {scene_dir}/rgb")


def _rgb_extension(scene_dir: str) -> str:
    """Image extension of a scene ("jpg" for PBR, "png" for real test images)."""
    for name in sorted(os.listdir(os.path.join(scene_dir, "rgb"))):
        return name.rsplit(".", 1)[1]
    raise FileNotFoundError(f"No images in {scene_dir}/rgb")


def _valid_bbox(bbox) -> bool:
    return bbox[2] > 0 and bbox[3] > 0


def load_models_info(bop_root: str, dataset: str, obj_ids) -> dict:
    """Diameters (mm) and symmetry flags of the given objects, from models_eval/models_info.json."""
    info = _load_json(os.path.join(bop_root, dataset, "models_eval", "models_info.json"))
    return {
        "diameter": np.array([info[str(o)]["diameter"] for o in obj_ids], dtype=np.float64),
        "symmetric": np.array(
            [
                "symmetries_discrete" in info[str(o)] or "symmetries_continuous" in info[str(o)]
                for o in obj_ids
            ]
        ),
    }


def object_extents(bop_root: str, dataset: str, obj_ids) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half-extent (mm, per axis) of every object's model bounding box: (n, 3) each.

    From models_eval/models_info.json (min_x, size_x, ...), in the model frame the poses refer to
    (M18). The dense XYZ target is (X - centre) / half_extent, so it lies in [-1, 1] on the model;
    the PnP step undoes it with this same table.
    """
    info = _load_json(os.path.join(bop_root, dataset, "models_eval", "models_info.json"))
    centre, half = [], []
    for o in obj_ids:
        i = info[str(o)]
        lo = np.array([i["min_x"], i["min_y"], i["min_z"]], dtype=np.float64)
        size = np.array([i["size_x"], i["size_y"], i["size_z"]], dtype=np.float64)
        centre.append(lo + 0.5 * size)
        half.append(0.5 * size)
    return np.array(centre), np.array(half)


def symmetry_table(
    bop_root: str, dataset: str, obj_ids, max_sym_disc_step: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """Every object's symmetry set, padded with the identity: R (n_obj, K, 3, 3), t (n_obj, K, 3).

    From models_eval/models_info.json via bop_toolkit (the BOP19 set: identity first, continuous
    symmetries discretised at max_sym_disc_step of the diameter). A symmetry maps the model onto
    itself as x -> R·x + t (t in mm): the GT pose (R_gt, t_gt) is equivalent to
    (R_gt·R, R_gt·t + t_gt). The offsets t are < 1 mm on LM-O but ~19 mm for the YCB-V clamps
    (objects 19, 20). An asymmetric object has the identity only. A repeated identity does not
    change a min over the set, so no mask is needed.
    """
    from bop_toolkit_lib import misc  # only needed for symmetric training

    info = _load_json(os.path.join(bop_root, dataset, "models_eval", "models_info.json"))
    sets = [misc.get_symmetry_transformations(info[str(o)], max_sym_disc_step) for o in obj_ids]
    n_sym = max(len(s) for s in sets)
    R = np.tile(np.eye(3), (len(sets), n_sym, 1, 1))
    t = np.zeros((len(sets), n_sym, 3))
    for i, syms in enumerate(sets):
        R[i, : len(syms)] = [x["R"] for x in syms]
        t[i, : len(syms)] = [x["t"][:, 0] for x in syms]
    return R, t


def build_index(
    bop_root: str, sources, obj_ids, models_dataset: str, min_visib_fract: float = 0.1
) -> dict:
    """Read the BOP annotations and return the index as a dict of numpy arrays.

    A row is one object instance (a ground-truth pose in one image):
    - Sources without targets keep the instances of the given objects with
      visib_fract >= min_visib_fract and a valid (non-empty) bbox_visib.
    - Sources with targets keep exactly the instances of the (scene, image, object) triples in
      test_targets_bop19.json, so the test index matches what the BOP evaluation scores.

    Args:
        bop_root: Root of the standard BOP tree.
        sources: Iterable of Source.
        obj_ids: BOP object ids to keep; obj_idx is the position in this list (the output head).
        models_dataset: Dataset whose models_info.json gives the diameters.
        min_visib_fract: Visibility threshold for sources without targets.

    Returns:
        Dict of arrays, one entry per row (see the keys below), plus per-source and per-object
        tables (source_dirs, source_exts, obj_ids, diameters, symmetric).
    """
    obj_ids = tuple(int(o) for o in obj_ids)
    obj_to_idx = {o: i for i, o in enumerate(obj_ids)}
    cols = {k: [] for k in INT_COLUMNS}
    cols.update(
        R=[], t=[], K=[], img_wh=[], bbox_obj=[], bbox_visib=[], visib_fract=[], px_count_visib=[]
    )
    source_dirs, source_exts = [], []

    for s_idx, src in enumerate(sources):
        split_dir = os.path.join(bop_root, src.dataset, src.split)
        scenes = src.scenes
        if scenes is None:
            scenes = tuple(int(d) for d in sorted(os.listdir(split_dir)) if d.isdigit())
        targets = None
        if src.targets:
            targets = {}
            for tgt in _load_json(os.path.join(bop_root, src.dataset, "test_targets_bop19.json")):
                if tgt["obj_id"] in obj_to_idx and tgt["scene_id"] in scenes:
                    key = (tgt["scene_id"], tgt["im_id"], tgt["obj_id"])
                    targets[key] = targets.get(key, 0) + tgt["inst_count"]
            scenes = tuple(sc for sc in scenes if any(k[0] == sc for k in targets))
        excluded = set()
        if src.exclude_targets:
            excluded = {
                (tgt["scene_id"], tgt["im_id"])
                for tgt in _load_json(os.path.join(bop_root, src.dataset, "test_targets_bop19.json"))
            }
        skip = set(src.skip_images)
        keep_images = None if src.images is None else set(src.images)
        source_dirs.append(os.path.abspath(split_dir))
        source_exts.append(_rgb_extension(os.path.join(split_dir, f"{scenes[0]:06d}")))

        for scene_id in scenes:
            scene_dir = os.path.join(split_dir, f"{scene_id:06d}")
            scene_gt = _load_json(os.path.join(scene_dir, "scene_gt.json"))
            scene_gt_info = _load_json(os.path.join(scene_dir, "scene_gt_info.json"))
            scene_camera = _load_json(os.path.join(scene_dir, "scene_camera.json"))
            # The real size of this scene's images (camera*.json can describe another resolution:
            # T-LESS camera_primesense.json says 1280 x 1024, the BOP images are 720 x 540)
            img_wh = _scene_image_size(scene_dir)
            for im_key in sorted(scene_gt, key=int):
                im_id = int(im_key)
                if (scene_id, im_id) in excluded or im_id in skip:
                    continue
                if keep_images is not None and im_id not in keep_images:
                    continue
                keep = None
                if targets is not None:
                    # A target lists inst_count instances of an object; T-LESS images can hold
                    # more (e.g. a second one at visib_fract 0.114 that BOP's own visibility does
                    # not count): keep the inst_count most visible ones. On LM-O and YCB-V the
                    # counts always match, so all instances are kept, as before.
                    cand: dict[int, list] = {}
                    for gi, (gt, info) in enumerate(zip(scene_gt[im_key], scene_gt_info[im_key])):
                        if (scene_id, im_id, gt["obj_id"]) in targets:
                            cand.setdefault(gt["obj_id"], []).append((info["visib_fract"], gi))
                    keep = set()
                    for ob, lst in cand.items():
                        n = targets[(scene_id, im_id, ob)]
                        keep.update(gi for _, gi in sorted(lst, key=lambda c: -c[0])[:n])
                for gt_id, (gt, info) in enumerate(zip(scene_gt[im_key], scene_gt_info[im_key])):
                    obj_id = gt["obj_id"]
                    if obj_id not in obj_to_idx:
                        continue
                    if targets is not None:
                        if gt_id not in keep:
                            continue
                    elif info["visib_fract"] < min_visib_fract or not _valid_bbox(
                        info["bbox_visib"]
                    ):
                        continue
                    cols["source"].append(s_idx)
                    cols["scene_id"].append(scene_id)
                    cols["im_id"].append(im_id)
                    cols["gt_id"].append(gt_id)
                    cols["obj_id"].append(obj_id)
                    cols["obj_idx"].append(obj_to_idx[obj_id])
                    cols["R"].append(gt["cam_R_m2c"])
                    cols["t"].append(gt["cam_t_m2c"])
                    cols["K"].append(scene_camera[im_key]["cam_K"])
                    cols["img_wh"].append(img_wh)
                    cols["bbox_obj"].append(info["bbox_obj"])
                    cols["bbox_visib"].append(info["bbox_visib"])
                    cols["visib_fract"].append(info["visib_fract"])
                    cols["px_count_visib"].append(info["px_count_visib"])

        if targets is not None:
            # Every target instance must be found, otherwise the evaluation would count misses.
            found = {}
            for sc, im, ob, si in zip(
                cols["scene_id"], cols["im_id"], cols["obj_id"], cols["source"]
            ):
                if si == s_idx:
                    found[(sc, im, ob)] = found.get((sc, im, ob), 0) + 1
            missing = {k: n for k, n in targets.items() if found.get(k, 0) != n}
            if missing:
                raise ValueError(
                    f"{len(missing)} targets of {src} don't match scene_gt, e.g. {next(iter(missing))}"
                )

    n = len(cols["source"])
    index = {k: np.array(cols[k], dtype=np.int32).reshape(n) for k in INT_COLUMNS}
    index["R"] = np.array(cols["R"], dtype=np.float64).reshape(n, 3, 3)  # row-major cam_R_m2c
    index["t"] = np.array(cols["t"], dtype=np.float64).reshape(n, 3)  # mm
    index["K"] = np.array(cols["K"], dtype=np.float64).reshape(n, 3, 3)
    index["img_wh"] = np.array(cols["img_wh"], dtype=np.int32).reshape(n, 2)
    index["bbox_obj"] = np.array(cols["bbox_obj"], dtype=np.int32).reshape(n, 4)  # x, y, w, h
    index["bbox_visib"] = np.array(cols["bbox_visib"], dtype=np.int32).reshape(n, 4)
    index["visib_fract"] = np.array(cols["visib_fract"], dtype=np.float32).reshape(n)
    index["px_count_visib"] = np.array(cols["px_count_visib"], dtype=np.int32).reshape(n)
    index["source_dirs"] = np.array(source_dirs)
    index["source_exts"] = np.array(source_exts)
    index["obj_ids"] = np.array(obj_ids, dtype=np.int32)
    models = load_models_info(bop_root, models_dataset, obj_ids)
    index["diameters"] = models["diameter"]
    index["symmetric"] = models["symmetric"]
    return index


def index_key(dataset: str, split: str, bop_root: str, min_visib_fract: float) -> str:
    """Short hash of everything that defines an index, used in the cache file name."""
    cfg = SPLITS[dataset]
    spec = {
        "version": INDEX_VERSION,
        "bop_root": os.path.abspath(bop_root),
        "sources": [asdict(s) for s in cfg[split]],
        "obj_ids": cfg["obj_ids"],
        "models_dataset": cfg["models_dataset"],
        "min_visib_fract": min_visib_fract,
    }
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]


def load_index(
    dataset: str,
    split: str,
    bop_root: str | None = None,
    cache_dir: str | None = None,
    min_visib_fract: float = 0.1,
    rebuild: bool = False,
) -> dict:
    """Return the index of a split, building and caching it on first use.

    Args:
        dataset: Target dataset in SPLITS, e.g. "lmo".
        split: "train", "val", "val_pbr", "val_real" or "test".
        bop_root: Root of the standard BOP tree (default: default_bop_root()).
        cache_dir: Where the .npz files live (default: default_cache_dir()). None of the source
            data is ever written to.
        min_visib_fract: Visibility threshold for training-type sources.
        rebuild: Ignore an existing cache file.

    Returns:
        Dict of numpy arrays, as returned by build_index.
    """
    bop_root = bop_root or default_bop_root()
    cache_dir = cache_dir or default_cache_dir()
    if split not in SPLITS[dataset] or split in ("obj_ids", "models_dataset"):
        raise ValueError(f"Unknown split {split!r} for {dataset}")
    path = os.path.join(
        cache_dir, f"{dataset}_{split}_{index_key(dataset, split, bop_root, min_visib_fract)}.npz"
    )
    if os.path.exists(path) and not rebuild:
        with np.load(path) as data:
            return {k: data[k] for k in data.files}

    start = time.time()
    cfg = SPLITS[dataset]
    index = build_index(
        bop_root, cfg[split], cfg["obj_ids"], cfg["models_dataset"], min_visib_fract
    )
    os.makedirs(cache_dir, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as f:  # a file object keeps np.savez from renaming it
        np.savez(f, **index)
    os.replace(tmp_path, path)
    logging.info(
        f"Built {dataset}/{split} index: {len(index['source'])} rows in {time.time() - start:.0f} s -> {path}"
    )
    return index


def image_path(index: dict, row: int) -> str:
    """Path of the RGB image of an index row."""
    src = int(index["source"][row])
    return os.path.join(
        str(index["source_dirs"][src]),
        f"{int(index['scene_id'][row]):06d}",
        "rgb",
        f"{int(index['im_id'][row]):06d}.{index['source_exts'][src]}",
    )


def summarize(index: dict) -> str:
    """Human-readable counts: rows, images, rows per object."""
    n = len(index["source"])
    images = len(
        set(zip(index["source"].tolist(), index["scene_id"].tolist(), index["im_id"].tolist()))
    )
    per_obj = np.bincount(index["obj_idx"], minlength=len(index["obj_ids"]))
    per_obj_txt = ", ".join(
        f"{o}: {c}" for o, c in zip(index["obj_ids"].tolist(), per_obj.tolist())
    )
    return f"{n} rows from {images} images; per object {{{per_obj_txt}}}"


# M10 augmentation study (2026-11-08): color / blur / noise alone, simple = the three together,
# domain_gap_strong = domain_gap with every op at p = 0.8 instead of 0.5
PIXEL_AUGS = ("none", "standard", "domain_gap", "color", "blur", "noise", "simple", "domain_gap_strong")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@uint8_io
@preserve_channel_dim
@maybe_process_in_chunks
def sun_flare_overlay_fast(
    img: np.ndarray, flare_center, src_radius: int, src_color, circles: list
) -> np.ndarray:
    """albumentations' add_sun_flare_overlay with bit-identical output, ~3x faster.

    The original blends the whole image once per flare circle and once per sun circle (40 for
    the default src_radius 400), 15-18 ms per 384 px crop (now ~6 ms, half of it the float -> uint8
    conversion of @uint8_io). Two exact shortcuts, both resting on
    two properties of albucore's uint8 add_weighted (checked in tests/test_bop_dataset.py): it
    is elementwise with a result that does not depend on the array's size or layout, and
    add_weighted(v, a, v, 1 - a) == v.
    - Flare circles: outside the circles drawn so far the overlay equals the output, so the blend
      is the identity there; blend only their bounding box.
    - Sun circles: concentric, one colour. A pixel's final value depends only on its value v
      and on the first (smallest) circle i that covers it, after which it is blended once per
      step k >= i. A table T[i][v] per channel (built with the same add_weighted on the 256
      values) replaces the 40 full-image blends with one lookup.
    """
    overlay = img.copy()
    output = img.copy()
    h, w = img.shape[:2]

    weighted_brightness = 0.0
    total_radius_length = 0.0
    x0, y0, x1, y1 = w, h, 0, 0  # union of the flare circles drawn so far (bounding box)
    for alpha, (x, y), rad3, circle_color in circles:
        weighted_brightness += alpha * rad3
        total_radius_length += rad3
        cv2.circle(overlay, (x, y), rad3, circle_color, -1)
        x0, y0 = max(min(x0, x - rad3 - 1), 0), max(min(y0, y - rad3 - 1), 0)
        x1, y1 = min(max(x1, x + rad3 + 2), w), min(max(y1, y + rad3 + 2), h)
        if x0 < x1 and y0 < y1:
            roi = (slice(y0, y1), slice(x0, x1))
            output[roi] = add_weighted(
                np.ascontiguousarray(overlay[roi]), alpha, np.ascontiguousarray(output[roi]), 1 - alpha
            )

    point = [int(v) for v in flare_center]
    num_times = src_radius // 10
    max_alpha = weighted_brightness / total_radius_length * 5
    alpha = np.linspace(0.0, min(max_alpha, 1.0), num=num_times)
    rad = np.linspace(1, src_radius, num=num_times)

    # first[pixel] = smallest sun circle covering it (num_times = none): paint largest first
    first = np.full((h, w), num_times, np.uint16)
    for i in reversed(range(num_times)):
        cv2.circle(first, point, int(rad[i]), i, -1)

    channels = output.shape[2]
    values = np.repeat(np.arange(256, dtype=np.uint8)[:, None], channels, axis=1)  # (256, C)
    color = np.broadcast_to(np.asarray(src_color, np.uint8), values.shape).copy()
    table = np.empty((num_times + 1, 256, channels), np.uint8)
    table[num_times] = values
    for i in reversed(range(num_times)):  # T[i][v] = T[i + 1][g_i(v)]
        a = alpha[num_times - i - 1]
        alp = a * a * a
        step = add_weighted(color, alp, values, 1 - alp)
        table[i] = np.take_along_axis(table[i + 1], step.astype(np.intp), axis=0)

    flat_index = first.astype(np.intp) * 256
    for c in range(channels):
        output[..., c] = table[:, :, c].reshape(-1)[flat_index + output[..., c]]
    return output


class FastRandomSunFlare(A.RandomSunFlare):
    """A.RandomSunFlare with the same random parameters and bit-identical output ("overlay")."""

    def apply(self, img: np.ndarray, flare_center, circles, **params) -> np.ndarray:
        if self.method != "overlay":
            return super().apply(img, flare_center=flare_center, circles=circles, **params)
        return sun_flare_overlay_fast(img, flare_center, self.src_radius, self.src_color, circles)


# M18.7: what the dense targets say under the synthetic occlusion rectangles
OCCLUSION_TARGETS = ("keep", "hide", "hide_mask")


def pixel_transform(
    pixel_aug: str,
    fast_sun_flare: bool = True,
    occlusion: bool = False,
    occlusion_p: float = 0.5,
    occlusion_max_holes: int = 4,
    occlusion_max_size: float = 0.3,
    occlusion_mark: bool = False,
) -> A.Compose:
    """Photometric augmentations + ImageNet normalization, for crops already at model size.

    "standard" and "domain_gap" are the SPEEDDataset pipelines without Resize (the crop warp
    already outputs the model size) and, for "domain_gap", without OpticalDistortion: it is a
    geometric warp, so it would make the pose labels wrong. fast_sun_flare=False uses the original
    A.RandomSunFlare (same output, slower; kept for the equality test).

    M10 augmentation study: "color" (brightness / contrast, gamma, hue-saturation), "blur"
    (Gaussian, motion, defocus), "noise" (Gaussian, ISO sensor noise), "simple" (color + blur +
    noise, without domain_gap's gray / tone curve / CLAHE / solarize / sun flare / compression),
    "domain_gap_strong" (domain_gap with p = 0.8). Every op is applied independently with p = 0.5.
    """
    if pixel_aug not in PIXEL_AUGS:
        raise ValueError(f"pixel_aug must be one of {PIXEL_AUGS}, got {pixel_aug!r}")
    augs = []
    if pixel_aug == "standard":
        augs = [
            A.OneOf(
                [A.RandomBrightnessContrast(p=1.0), A.RandomGamma(p=1.0), A.CLAHE(p=1.0)], p=0.5
            ),
            A.OneOf(
                [
                    A.ImageCompression(quality_range=(40, 90), p=1.0),
                    A.Downscale(scale_range=(0.7, 0.95), p=1.0),
                ],
                p=0.5,
            ),
        ]
    elif pixel_aug in ("domain_gap", "domain_gap_strong"):
        p = 0.8 if pixel_aug == "domain_gap_strong" else 0.5
        augs = [
            A.ToGray(p=p),
            A.RandomToneCurve(p=p),
            A.RandomGamma(p=p),
            A.CLAHE(p=p),
            A.RandomBrightnessContrast(p=p),
            A.Solarize(p=p),
            (FastRandomSunFlare if fast_sun_flare else A.RandomSunFlare)(
                flare_roi=(0, 0, 1, 1), p=p
            ),
            A.ISONoise(p=p),
            A.MotionBlur(p=p),
            A.Defocus(p=p),
            A.OneOf([A.ImageCompression(p=1.0), A.Downscale(p=1.0)], p=p),
        ]
    else:
        color = [
            A.RandomBrightnessContrast(p=0.5),
            A.RandomGamma(p=0.5),
            A.HueSaturationValue(p=0.5),
        ]
        blur = [A.GaussianBlur(blur_limit=(3, 7), p=0.5), A.MotionBlur(p=0.5), A.Defocus(p=0.5)]
        noise = [A.GaussNoise(std_range=(0.02, 0.1), p=0.5), A.ISONoise(p=0.5)]
        augs = {
            "none": [],
            "color": color,
            "blur": blur,
            "noise": noise,
            "simple": color + blur + noise,
        }[pixel_aug]
    if occlusion:
        # M11 (2026-11-14): synthetic occlusion, 1-4 rectangles of 10-30 % of the crop side filled
        # with uniform noise; labels are unchanged (also the M18 dense targets). M18.7 varies the
        # probability, the number and the size.
        augs = list(augs) + [
            A.CoarseDropout(
                num_holes_range=(1, occlusion_max_holes),
                hole_height_range=(0.1, occlusion_max_size),
                hole_width_range=(0.1, occlusion_max_size),
                fill="random_uniform",
                # called with mask=zeros, the erased pixels come back as 1 (M18.7)
                fill_mask=1 if occlusion_mark else None,
                p=occlusion_p,
            )
        ]
    return A.Compose(
        augs
        + [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=1.0), ToTensorV2()]
    )


def nearest_rotation(R: np.ndarray) -> np.ndarray:
    """Closest rotation matrix (Frobenius norm) to a 3x3 matrix, via SVD.

    LM-O test GT rotations are slightly non-orthonormal (|RRᵀ - I| up to 0.01). The quaternion
    conversion behind the labels would project them onto a rotation up to ~0.2° away from the
    nearest one; snapping first keeps labels and GT within 1e-6. PBR and LM GT change by ~1e-6.
    """
    U, _, Vt = np.linalg.svd(R)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def bop_bbox_to_xyxy(bbox) -> list[float]:
    """BOP [x, y, w, h] (first pixel, last - first) to [x1, y1, x2, y2] in K coordinates.

    In BOP, pixel i covers [i, i + 1) in the coordinates K projects to (its centre is at
    i + 0.5): projecting a model with its GT pose gives a box whose left/top edges match x, y and
    whose right/bottom edges match x + w + 1, y + h + 1 (measured on LM PBR and LM-O test, see
    tests/test_bop_dataset.py). So the box covers [x, x + w + 1] x [y, y + h + 1].
    """
    x, y, w, h = (float(v) for v in bbox)
    return [x, y, x + w + 1.0, y + h + 1.0]


def crop_warp_matrix(bbox, out_size: int, scale: float = 1.0) -> np.ndarray:
    """2x3 affine map (cv2 pixel indices) from the image to a square crop of side out_size.

    The square has side max(w, h) and the same centre as bbox, so the object keeps its aspect
    ratio (as SPEEDDataset.crop_image + padding + resize, in one interpolation step). bbox is in
    K coordinates, where image pixel i is centred at i + 0.5: point u maps to crop coordinate
    scale * (u - bbox centre) + out_size / 2, also with crop pixel j centred at j + 0.5.

    Args:
        bbox: [x1, y1, x2, y2] in K coordinates.
        out_size: Side of the output crop in pixels.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox)
    # M11 (2026-11-14): scale > 1 widens the square around the same centre (context margin)
    scale = out_size / (scale * max(x2 - x1, y2 - y1))
    # pixel index i -> u = i + 0.5 -> crop coordinate -> crop index (- 0.5)
    tx = 0.5 * out_size - 0.5 + scale * (0.5 - 0.5 * (x1 + x2))
    ty = 0.5 * out_size - 0.5 + scale * (0.5 - 0.5 * (y1 + y2))
    return np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)


def crop_image(
    image: np.ndarray, bbox, out_size: int, context: bool = False, scale: float = 1.0
) -> np.ndarray:
    """Square crop of bbox at out_size, as one warpAffine; zeros outside the image.

    Args:
        image: H x W x C image.
        bbox: [x1, y1, x2, y2] in K coordinates (see bop_bbox_to_xyxy).
        out_size: Output side in pixels.
        context: If False (default, as SPEEDDataset), the bands of the square outside bbox are
            black; if True they show the surrounding image.
    """
    M = crop_warp_matrix(bbox, out_size, scale)
    crop = cv2.warpAffine(
        image,
        M,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if not context:
        x1, y1, x2, y2 = (float(v) for v in bbox)
        scale, half = M[0, 0], 0.5 * out_size
        # bbox spans [half - r, half + r] in crop coordinates; keep pixels whose centre is inside
        rx, ry = 0.5 * scale * (x2 - x1), 0.5 * scale * (y2 - y1)
        lo_x, hi_x = int(np.ceil(half - rx - 0.5)), int(np.floor(half + rx - 0.5))
        lo_y, hi_y = int(np.ceil(half - ry - 0.5)), int(np.floor(half + ry - 0.5))
        crop[:, : max(lo_x, 0)] = 0
        crop[:, hi_x + 1 :] = 0
        crop[: max(lo_y, 0)] = 0
        crop[hi_y + 1 :] = 0
    return crop


class BOPDataset(Dataset):
    """One sample per index row: the object's square crop and its pose labels.

    Returns a dict (src/engine.py unpack_batch) with:
    - images: (3, S, S) normalized crop.
    - translations: U = (U_x, U_y, U_z) relative to the crop bbox, U_z in `depth_mode`.
    - rotations: allocentric rotation R_relᵀ·R (3x3, or a quaternion), as SPEEDDataset.
    - bboxes: the crop bbox [x1, y1, x2, y2] in K coordinates (bop_bbox_to_xyxy, after
      jitter), needed to undo U.
    - K, img_wh, obj_idx, diameter: per-sample camera and object, for the inverse transforms.
    - mask, xyz, xyz_valid (only with dense_size > 0, M18): visible-object mask (1, S, S), object
      coordinates normalised by the model box (3, S, S) and where they are valid (1, S, S).
    - R_m2c, t_m2c: the original BOP pose (egocentric, t in mm), and obj_id, scene_id, im_id,
      gt_id, row: to trace a sample back to its files.
    """

    def __init__(
        self,
        dataset: str = "lmo",
        split: str = "train",
        img_size: int = 384,
        rotation_format: str = "matrix",
        depth_mode: str = "site",
        bbox_source: str = "visib",
        augment: bool | None = None,
        bbox_jitter_percent: float = 10.0,
        bbox_jitter_prob: float = 0.5,
        pixel_aug: str = "standard",
        crop_context: bool = False,
        crop_scale: float = 1.0,
        occlusion_aug: bool = False,
        occlusion_p: float = 0.5,
        occlusion_max_holes: int = 4,
        occlusion_max_size: float = 0.3,
        occlusion_targets: str = "keep",
        cutout_p: float = 0.0,
        real_background: bool = False,
        no_rotation_compensation: bool = False,
        dense_size: int = 0,
        index: dict | None = None,
        bop_root: str | None = None,
        cache_dir: str | None = None,
    ):
        """
        Args:
            dataset, split: Index to use (see SPLITS), unless `index` is given.
            img_size: Side of the square crop (the model input size).
            rotation_format: "matrix" or "quaternion".
            depth_mode: "site" (BOP default) or "legacy"; see src/utils.py.
            bbox_source: "visib" (bbox_visib, what a detector sees), "obj" (bbox_obj, amodal), or
                "mix": bbox_visib or bbox_obj at random per sample when augmenting (M7: the
                default detections lie in between), bbox_visib otherwise.
            augment: Bbox jitter + pixel augmentations; default True for split "train" only.
            bbox_jitter_percent, bbox_jitter_prob: As SPEED's --bbox_crop_percent, applied with
                this probability (SPEED: 0.5).
            pixel_aug: "none", "standard" or "domain_gap" (used only when augmenting).
                "domain_gap" (SPEED+ lighting) makes many LM crops unrecognizable: ablate in M3.
            crop_context: Fill the square around the bbox with image instead of black.
            crop_scale: Side of the square crop in units of max(w, h) of the box (M11; 1 = tight).
                The labels still refer to the box, so this only changes what the network sees.
            occlusion_aug: Also erase 1-4 random rectangles of the crop (M11), when augmenting.
            occlusion_p, occlusion_max_holes, occlusion_max_size: Probability, largest number and
                largest side (fraction of the crop side) of those rectangles.
            occlusion_targets: What the dense targets say under those rectangles (M18.7): "keep"
                (as before: mask and XYZ unchanged, so noise counts as visible object), "hide"
                (removed from mask and xyz_valid, as a real occluder), "hide_mask" (removed from
                the mask only; XYZ is still supervised there).
            cutout_p: When augmenting, with this probability paste the visible pixels of another
                object (a random other row) over the crop (M18.7). The pasted pixels leave the
                dense targets (mask, xyz_valid), as a real occluder would; pose labels unchanged.
            real_background: When augmenting, paste the object of a real training image (rows of
                source > 0, e.g. T-LESS train_primesense on a black background) onto a random
                PBR image (source 0), with its mask_visib (M17).
            no_rotation_compensation: Regress the egocentric rotation instead.
            dense_size: If > 0, also return the dense targets of M18 at this side (pixels of the
                crop grid): `mask`, `xyz`, `xyz_valid` (see dense_targets). `dataset` then names the
                models (SPLITS[dataset]["models_dataset"]) the XYZ normalisation comes from.
            index: A prebuilt index (dict of arrays), e.g. for tests.
            bop_root, cache_dir: Passed to load_index.
        """
        if rotation_format not in ("matrix", "quaternion"):
            raise ValueError(
                f"rotation_format must be matrix or quaternion, got {rotation_format!r}"
            )
        if depth_mode not in DEPTH_MODES:
            raise ValueError(f"depth_mode must be one of {DEPTH_MODES}, got {depth_mode!r}")
        if occlusion_targets not in OCCLUSION_TARGETS:
            raise ValueError(
                f"occlusion_targets must be one of {OCCLUSION_TARGETS}, got {occlusion_targets!r}"
            )
        if bbox_source not in ("visib", "obj", "mix"):
            raise ValueError(f"bbox_source must be visib, obj or mix, got {bbox_source!r}")
        self.index = (
            index if index is not None else load_index(dataset, split, bop_root, cache_dir)
        )
        self.img_size = img_size
        self.rotation_format = rotation_format
        self.depth_mode = depth_mode
        self.bbox_source = bbox_source
        self.bbox_key = "bbox_visib" if bbox_source == "mix" else f"bbox_{bbox_source}"
        self.augment = (split == "train") if augment is None else augment
        self.bbox_jitter = bbox_jitter_percent / 100.0
        self.bbox_jitter_prob = bbox_jitter_prob
        self.crop_context = crop_context
        self.crop_scale = crop_scale
        self.no_rotation_compensation = no_rotation_compensation
        self.real_background = real_background and self.augment
        self.pbr_rows = np.flatnonzero(self.index["source"] == 0) if self.real_background else None
        self.transform = pixel_transform(
            pixel_aug if self.augment else "none",
            occlusion=occlusion_aug and self.augment,
            occlusion_p=occlusion_p,
            occlusion_max_holes=occlusion_max_holes,
            occlusion_max_size=occlusion_max_size,
            occlusion_mark=occlusion_targets != "keep",
        )
        # only needed when the targets must follow the rectangles
        self.occlusion_targets = (
            occlusion_targets if occlusion_aug and self.augment and dense_size > 0 else "keep"
        )
        self.cutout_p = cutout_p if self.augment else 0.0
        self.dense_size = dense_size
        self._scene_cameras: dict = {}
        if dense_size > 0:
            self.xyz_centre, self.xyz_half = object_extents(
                bop_root or default_bop_root(),
                SPLITS[dataset]["models_dataset"],
                [int(o) for o in self.index["obj_ids"]],
            )

    # The engine reads val_dataset.camera; BOP samples carry their own K, so it is only a fallback
    camera = Camera

    def __len__(self) -> int:
        return len(self.index["source"])

    def load_image(self, row: int) -> np.ndarray:
        """RGB uint8 image of a row."""
        path = image_path(self.index, row)
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not load image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def mask_path(self, row: int) -> str:
        """Path of the mask_visib image of a row (BOP: <scene>/mask_visib/<im>_<gt>.png)."""
        index = self.index
        return os.path.join(
            str(index["source_dirs"][int(index["source"][row])]),
            f"{int(index['scene_id'][row]):06d}",
            "mask_visib",
            f"{int(index['im_id'][row]):06d}_{int(index['gt_id'][row]):06d}.png",
        )

    def replace_background(self, row: int, image: np.ndarray) -> np.ndarray:
        """The row's visible object on a random PBR image resized to this image (M17)."""
        mask = cv2.imread(self.mask_path(row), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not load mask: {self.mask_path(row)}")
        bg = self.load_image(int(np.random.choice(self.pbr_rows)))
        bg = cv2.resize(bg, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
        return np.where(mask[..., None] > 0, image, bg)

    def paste_occluder(self, row: int, crop: np.ndarray, bbox) -> tuple[np.ndarray, np.ndarray]:
        """M18.7: the visible pixels of another object pasted over a crop of `row`.

        A random row of a different object gives the occluder (its image inside the box of its
        mask_visib), resized to 30-70 % of the longer side of the target's box and centred at a
        random point of that box; nothing is pasted outside the box (black bands).
        Returns (crop, covered): covered (S, S) bool marks the replaced pixels.
        """
        size = self.img_size
        covered = np.zeros((size, size), dtype=bool)
        obj = self.index["obj_idx"][row]
        for _ in range(10):
            other = int(np.random.randint(len(self)))
            if self.index["obj_idx"][other] != obj:
                break
        else:
            return crop, covered  # single-object training: no other object to paste
        mask = cv2.imread(self.mask_path(other), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not load mask: {self.mask_path(other)}")
        x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
        if w < 2 or h < 2:
            return crop, covered
        patch = self.load_image(other)[y : y + h, x : x + w]
        patch_mask = mask[y : y + h, x : x + w]

        M = crop_warp_matrix(bbox, size, self.crop_scale)
        # the target's box in crop pixels (bbox is in K coordinates: pixel i is centred at i + 0.5)
        bx1, bx2 = (M[0, 0] * (v - 0.5) + M[0, 2] for v in (bbox[0], bbox[2]))
        by1, by2 = (M[1, 1] * (v - 0.5) + M[1, 2] for v in (bbox[1], bbox[3]))
        scale = np.random.uniform(0.3, 0.7) * max(bx2 - bx1, by2 - by1) / max(w, h)
        pw, ph = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        patch = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_LINEAR)
        patch_mask = cv2.resize(patch_mask, (pw, ph), interpolation=cv2.INTER_NEAREST) > 0
        left = int(round(np.random.uniform(bx1, bx2) - pw / 2))
        top = int(round(np.random.uniform(by1, by2) - ph / 2))
        x0, x1 = max(left, 0, int(np.ceil(bx1))), min(left + pw, size, int(np.floor(bx2)) + 1)
        y0, y1 = max(top, 0, int(np.ceil(by1))), min(top + ph, size, int(np.floor(by2)) + 1)
        if x1 <= x0 or y1 <= y0:
            return crop, covered
        inside = patch_mask[y0 - top : y1 - top, x0 - left : x1 - left]
        covered[y0:y1, x0:x1] = inside
        crop = crop.copy()
        crop[y0:y1, x0:x1][inside] = patch[y0 - top : y1 - top, x0 - left : x1 - left][inside]
        return crop, covered

    def covered_dense(self, covered: np.ndarray, bbox) -> np.ndarray:
        """A crop-resolution (img_size) pixel mask sampled at the dense grid (dense_size)."""
        M_img = crop_warp_matrix(bbox, self.img_size, self.crop_scale)
        M = crop_warp_matrix(bbox, self.dense_size, self.crop_scale)
        grid = np.arange(self.dense_size, dtype=np.float64)
        index = []
        for axis in (0, 1):
            u = (grid - M[axis, 2]) / M[axis, axis] + 0.5  # K coordinate of each dense pixel
            i = np.round(M_img[axis, axis] * (u - 0.5) + M_img[axis, 2]).astype(int)
            index.append(np.clip(i, 0, self.img_size - 1))
        return covered[np.ix_(index[1], index[0])]

    def crop_bbox(self, row: int) -> list[float]:
        """The [x1, y1, x2, y2] bbox the crop and labels use, jittered when augmenting."""
        key = self.bbox_key
        if self.bbox_source == "mix" and self.augment and np.random.random() < 0.5:
            key = "bbox_obj"
        bbox = bop_bbox_to_xyxy(self.index[key][row])
        if self.augment and self.bbox_jitter > 0 and np.random.random() < self.bbox_jitter_prob:
            width, height = (int(v) for v in self.index["img_wh"][row])
            bbox = [
                float(v) for v in random_bbox_augmentation(bbox, width, height, self.bbox_jitter)
            ]
        return bbox

    def labels(self, row: int, bbox) -> tuple[torch.Tensor, torch.Tensor]:
        """(U, rotation) for a row and crop bbox, computed in float64."""
        R = torch.from_numpy(nearest_rotation(self.index["R"][row])).unsqueeze(0)
        t = torch.from_numpy(self.index["t"][row]).unsqueeze(0)
        K = torch.from_numpy(self.index["K"][row])
        U = translation_to_bbox_relative_translation(
            t,
            torch.tensor([bbox], dtype=torch.float64),
            Camera,
            K=K,
            img_wh=tuple(int(v) for v in self.index["img_wh"][row]),
            depth_mode=self.depth_mode,
            diameter=float(self.index["diameters"][self.index["obj_idx"][row]]),
        )
        q = get_apparent_orientation(
            t,
            rotation_matrix_to_quaternion(R),
            no_rotation_compensation=self.no_rotation_compensation,
        )
        rotation = quaternion_to_rotation_matrix(q) if self.rotation_format == "matrix" else q
        return U.squeeze(0), rotation.squeeze(0)

    def depth_path(self, row: int) -> str:
        """Path of the depth image of a row (BOP: <scene>/depth/<im>.png, 16 bit)."""
        index = self.index
        return os.path.join(
            str(index["source_dirs"][int(index["source"][row])]),
            f"{int(index['scene_id'][row]):06d}",
            "depth",
            f"{int(index['im_id'][row]):06d}.png",
        )

    def depth_scale(self, row: int) -> float:
        """Millimetres per depth unit of a row's image (scene_camera.json), cached per scene."""
        index = self.index
        key = (int(index["source"][row]), int(index["scene_id"][row]))
        if key not in self._scene_cameras:
            path = os.path.join(
                str(index["source_dirs"][key[0]]), f"{key[1]:06d}", "scene_camera.json"
            )
            self._scene_cameras[key] = _load_json(path)
        return float(self._scene_cameras[key][str(int(index["im_id"][row]))]["depth_scale"])

    def dense_targets(self, row: int, bbox) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dense targets of the crop (M18): mask (S, S), xyz (3, S, S), valid (S, S), S = dense_size.

        Each crop pixel j, i looks at the image point u = (j - tx) / s + 0.5 (K coordinates, as
        crop_warp_matrix); its mask_visib and depth are those of the nearest image pixel. The 3D
        point is p = depth * K^-1 (u, v, 1) in the camera frame, and the target its object
        coordinate Rᵀ(p - t) with the GT pose, normalised by the model box (object_extents).
        - mask: 1 where the object is visible, inside the image and (without crop_context)
          inside the crop box: the black bands of the image carry no object.
        - valid: mask and depth > 0 and the point within 15 % of the model box. Depth noise,
          other objects in front of a mask edge and slightly inconsistent real GT fail it.
        """
        index = self.index
        size = self.dense_size
        mask_img = cv2.imread(self.mask_path(row), cv2.IMREAD_GRAYSCALE)
        depth_img = cv2.imread(self.depth_path(row), cv2.IMREAD_UNCHANGED)
        if mask_img is None or depth_img is None:
            raise FileNotFoundError(f"Could not load mask / depth of row {row}")
        M = crop_warp_matrix(bbox, size, self.crop_scale)
        grid = np.arange(size, dtype=np.float64)
        u = (grid - M[0, 2]) / M[0, 0] + 0.5  # K coordinates of the crop columns (S,)
        v = (grid - M[1, 2]) / M[1, 1] + 0.5  # and rows
        height, width = mask_img.shape
        ui = np.clip(np.floor(u).astype(int), 0, width - 1)  # pixel containing the crop pixel
        vi = np.clip(np.floor(v).astype(int), 0, height - 1)
        inside_x = (u >= 0) & (u < width)
        inside_y = (v >= 0) & (v < height)
        if not self.crop_context:
            x1, y1, x2, y2 = (float(c) for c in bbox)
            inside_x &= (u >= x1) & (u <= x2)
            inside_y &= (v >= y1) & (v <= y2)
        mask = (mask_img[np.ix_(vi, ui)] > 0) & inside_y[:, None] & inside_x[None, :]
        depth = depth_img[np.ix_(vi, ui)].astype(np.float64) * self.depth_scale(row)

        K = index["K"][row].astype(np.float64)
        uu, vv = np.meshgrid(u, v)  # (S, S)
        points = np.stack(  # camera frame, mm
            [(uu - K[0, 2]) / K[0, 0] * depth, (vv - K[1, 2]) / K[1, 1] * depth, depth], axis=-1
        )
        R = nearest_rotation(index["R"][row].astype(np.float64))
        t = index["t"][row].astype(np.float64)
        local = (points - t) @ R  # row-wise Rᵀ(p - t)
        obj = int(index["obj_idx"][row])
        xyz = (local - self.xyz_centre[obj]) / self.xyz_half[obj]  # (S, S, 3)
        valid = mask & (depth > 0) & np.all(np.abs(xyz) <= 1.15, axis=-1)
        xyz = np.where(valid[..., None], xyz, 0.0)
        return mask.astype(np.float32), xyz.transpose(2, 0, 1).astype(np.float32), valid

    def __getitem__(self, row: int) -> dict:
        index = self.index
        bbox = self.crop_bbox(row)
        image = self.load_image(row)
        if self.real_background and index["source"][row] > 0:
            image = self.replace_background(row, image)
        crop = crop_image(image, bbox, self.img_size, self.crop_context, self.crop_scale)
        covered = None
        if self.cutout_p > 0 and np.random.random() < self.cutout_p:
            crop, covered = self.paste_occluder(row, crop, bbox)
        erased = None
        if self.occlusion_targets == "keep":
            image = self.transform(image=crop.astype(np.float32) / 255.0)["image"]
        else:
            out = self.transform(
                image=crop.astype(np.float32) / 255.0,
                mask=np.zeros(crop.shape[:2], dtype=np.uint8),
            )
            image, erased = out["image"], np.asarray(out["mask"]) > 0
        U, rotation = self.labels(row, bbox)
        obj_idx = int(index["obj_idx"][row])
        sample = {
            "images": image,
            "translations": U.float(),
            "rotations": rotation.float(),
            "bboxes": torch.tensor(bbox, dtype=torch.float32),
            "K": torch.from_numpy(index["K"][row]).float(),
            "img_wh": torch.from_numpy(index["img_wh"][row]).float(),
            "obj_idx": obj_idx,
            "diameter": torch.tensor(index["diameters"][obj_idx], dtype=torch.float32),
            "R_m2c": torch.from_numpy(index["R"][row]).float(),
            "t_m2c": torch.from_numpy(index["t"][row]).float(),
            "obj_id": int(index["obj_id"][row]),
            "scene_id": int(index["scene_id"][row]),
            "im_id": int(index["im_id"][row]),
            "gt_id": int(index["gt_id"][row]),
            "row": row,
        }
        if self.dense_size > 0:
            mask, xyz, valid = self.dense_targets(row, bbox)
            if covered is not None:  # pasted occluder: not visible any more
                keep = ~self.covered_dense(covered, bbox)
                mask, xyz, valid = mask * keep, xyz * keep, valid & keep
            if erased is not None:  # under the occlusion rectangles
                keep = ~self.covered_dense(erased, bbox)
                mask = mask * keep
                if self.occlusion_targets == "hide":
                    xyz, valid = xyz * keep, valid & keep
            sample["mask"] = torch.from_numpy(mask).unsqueeze(0)
            sample["xyz"] = torch.from_numpy(xyz)
            sample["xyz_valid"] = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0)
        return sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build (or load) and summarize BOP index caches")
    parser.add_argument("--dataset", default="lmo", choices=sorted(SPLITS))
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val_pbr", "val_real", "val", "test"]
    )
    parser.add_argument("--bop_root", default=None)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--min_visib_fract", type=float, default=0.1)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    for split in args.splits:
        start = time.time()
        idx = load_index(
            args.dataset, split, args.bop_root, args.cache_dir, args.min_visib_fract, args.rebuild
        )
        print(f"{args.dataset}/{split}: {summarize(idx)} ({time.time() - start:.1f} s)")
