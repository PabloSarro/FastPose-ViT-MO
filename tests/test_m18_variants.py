"""scripts/m18_dense.sh: every variant name gives the intended training flags and seed.

The script runs in a temporary folder with stand-ins for `.venv/bin/python` (records the arguments
of src/train.py) and `nvidia-smi`, and with no pose modes to evaluate; nothing is trained.
"""

import os
import stat
import subprocess
from pathlib import Path

import pytest

from src.train_args import build_parser

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "m18_dense.sh"

# densex5 and, per variant, only the arguments that differ from it
BASE = {
    "xyz_loss_weight": 5.0,
    "mask_loss_weight": 1.0,
    "rotation_loss_weight": 1.0,
    "translation_loss_weight": 2.0,
    "bbox_crop_percent": 10.0,
    "bop_occlusion_aug": True,
    "bop_occlusion_p": 0.5,
    "bop_occlusion_max_holes": 4,
    "bop_occlusion_max_size": 0.3,
    "bop_cutout_p": 0.0,
    "bop_occlusion_targets": "keep",
    "bop_train_split": "train",
    "bop_real_fraction": None,
    "vit_model": "vit_b_16_384",
    "dense_symmetric_xyz": False,
    "dense_symmetry_choice": "rotation",
    "no_regression_head": False,
    "symmetric_rotation_loss": True,
    "object_conditioning": "token",
    "dense_size": 64,
}
CHANGES = {
    "dense": {"xyz_loss_weight": 1.0},
    "densex5": {},
    "densexl": {"xyz_loss_weight": 0.2},
    "densesym": {"xyz_loss_weight": 1.0, "dense_symmetric_xyz": True},
    "densesymx5": {"dense_symmetric_xyz": True},
    "densesymx5l": {"dense_symmetric_xyz": True, "vit_model": "vit_l_16_512"},
    "densesymx5h": {"dense_symmetric_xyz": True, "vit_model": "vit_h_14_518"},
    "densex5l": {"vit_model": "vit_l_16_512"},
    "densex10": {"xyz_loss_weight": 10.0},
    "densex5m05": {"mask_loss_weight": 0.5},
    "densex5m20": {"mask_loss_weight": 2.0},
    "densex5m50": {"mask_loss_weight": 5.0},
    "densex5r05": {"rotation_loss_weight": 0.5},
    "densex5r20": {"rotation_loss_weight": 2.0},
    "densex5j15": {"bbox_crop_percent": 15.0},
    "densex5op8": {"bop_occlusion_p": 0.8},
    "densex5obig": {"bop_occlusion_max_holes": 6, "bop_occlusion_max_size": 0.4},
    "densex5ocut": {"bop_cutout_p": 0.5},
    "densex5real": {"bop_train_split": "train_mix", "bop_real_fraction": 0.25},
    "densex5ochide": {"bop_occlusion_targets": "hide"},
    "densex5ocmask": {"bop_occlusion_targets": "hide_mask"},
    "nhx1": {"xyz_loss_weight": 1.0, "no_regression_head": True},
    "nhx1l": {"xyz_loss_weight": 1.0, "no_regression_head": True, "vit_model": "vit_l_16_512"},
    "nhs1": {"xyz_loss_weight": 1.0, "no_regression_head": True, "dense_symmetric_xyz": True, "dense_symmetry_choice": "xyz"},
    "nhs1l": {"xyz_loss_weight": 1.0, "no_regression_head": True, "dense_symmetric_xyz": True, "dense_symmetry_choice": "xyz", "vit_model": "vit_l_16_512"},
    "densex5nosymrot": {"symmetric_rotation_loss": False},
    "densex5both": {"object_conditioning": "both"},
    "densex5d128": {"dense_size": 128},
    "densesymx5real": {"dense_symmetric_xyz": True, "bop_train_split": "train_mix", "bop_real_fraction": 0.25},
    "densesymx5lreal": {"dense_symmetric_xyz": True, "bop_train_split": "train_mix", "bop_real_fraction": 0.25, "vit_model": "vit_l_16_512"},
}


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def train_args(tmp_path: Path, variant: str, dataset: str | None = None, extra_env: dict | None = None):
    executable(
        tmp_path / ".venv" / "bin" / "python",
        '#!/usr/bin/env bash\n[[ $1 == src/train.py ]] && printf "%s\\n" "${@:2}" > args.txt\n'
        "exit 0\n",
    )
    executable(tmp_path / "bin" / "nvidia-smi", "#!/usr/bin/env bash\necho GPU 0\n")
    det = tmp_path / "datasets/bop_detections/default_task1/bop23_default_detections_for_task1"
    (det / "gdrnppdet-pbr").mkdir(parents=True, exist_ok=True)
    (det / "gdrnppdet-pbr" / "gdrnppdet-pbr_lmo-test_x.json").write_text("[]")
    for name in ("ycbv", "tless"):
        (det / "gdrnppdet-pbr" / f"gdrnppdet-pbr_{name}-test_x.json").write_text("[]")
    env = {k: v for k, v in os.environ.items() if k not in ("SPE", "EPOCHS", "NUM_WORKERS", "DATASET", "DENSE")}
    if dataset:
        env["DATASET"] = dataset
    env.update(extra_env or {})
    env.update(
        RUN_DIR=str(tmp_path / "run"),
        NAS_HOME=str(tmp_path),
        MODES=" ",  # no evaluation (an empty string would mean the default modes)
        PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}",
    )
    done = subprocess.run(
        ["bash", str(SCRIPT), variant], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    if done.returncode:
        return done, None
    return done, build_parser().parse_args((tmp_path / "args.txt").read_text().split("\n")[:-1])


@pytest.mark.parametrize("variant", sorted(CHANGES))
@pytest.mark.parametrize("suffix, seed", [("", 0), ("2", 1)])
def test_variant_flags_and_seed(tmp_path, variant, suffix, seed):
    done, args = train_args(tmp_path, variant + suffix)
    assert done.returncode == 0, done.stdout + done.stderr
    expected = {**BASE, **CHANGES[variant]}
    assert {k: getattr(args, k) for k in expected} == expected
    assert args.bop_sampler_seed == seed
    assert args.dense_heads and args.bop_epoch_samples == 2 * 42208


def test_unknown_variant_is_refused(tmp_path):
    done, _ = train_args(tmp_path, "densex7")
    assert done.returncode == 5 and "unknown variant" in done.stdout


@pytest.mark.parametrize(
    "dataset, train_name, budget",
    [("lmo", "LMO", 2 * 42208), ("ycbv", "YCBV", 221592), ("tless", "TLESS", 316560)],
)
def test_dataset_sets_training_data_and_budget(tmp_path, dataset, train_name, budget):
    done, args = train_args(tmp_path, "densesymx5l", dataset)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (args.dataset, args.bop_epoch_samples, args.bop_val_split) == (train_name, budget, "val")
    assert args.vit_model == "vit_l_16_512" and args.dense_symmetric_xyz


@pytest.mark.parametrize("variant", ["densex5real", "densesymx5real", "densesymx5lreal"])
def test_tless_real_images_get_a_background(tmp_path, variant):
    done, args = train_args(tmp_path, variant, "tless")
    assert done.returncode == 0, done.stdout + done.stderr
    assert args.bop_real_background and args.bop_train_split == "train_mix"


@pytest.mark.parametrize("dataset", ["lmo", "ycbv", "tless"])
def test_no_background_without_real_images(tmp_path, dataset):
    done, args = train_args(tmp_path, "densesymx5l", dataset)
    assert done.returncode == 0, done.stdout + done.stderr
    assert not args.bop_real_background and args.bop_train_split == "train"


def test_unknown_dataset_is_refused(tmp_path):
    done, _ = train_args(tmp_path, "densex5", "hb")
    assert done.returncode == 5 and "unknown dataset" in done.stdout


@pytest.mark.parametrize(
    "dataset, gt_val, val, noisy",
    [("lmo", None, "val_real val_pbr", "val_real"), ("ycbv", None, None, "val_pbr"),
     ("tless", None, None, "val_pbr"), ("tless", "1", "val_pbr", "val_pbr"), ("lmo", "0", None, "val_real")],
)
def test_dataset_sets_evaluation(tmp_path, dataset, gt_val, val, noisy):
    """val = splits of the GT-box validation, None where it is skipped."""
    # The evaluation commands, recorded by stand-ins for the evaluator and the BOP evaluation.
    executable(
        tmp_path / ".venv" / "bin" / "python",
        '#!/usr/bin/env bash\n[[ $1 == src/bop_evaluate.py ]] || exit 0\necho "$*" >> calls.txt\n'
        'while (( $# )); do [[ $1 == --out_dir ]] && mkdir -p "$2"; shift; done\n',
    )
    executable(tmp_path / "bin" / "nvidia-smi", "#!/usr/bin/env bash\necho GPU 0\n")
    executable(tmp_path / "scripts" / "bop_eval.sh", '#!/usr/bin/env bash\necho "bop $2" >> calls.txt\n')
    det = tmp_path / "datasets/bop_detections/default_task1/bop23_default_detections_for_task1/gdrnppdet-pbr"
    det.mkdir(parents=True)
    (det / f"gdrnppdet-pbr_{dataset}-test_x.json").write_text("[]")
    env = {k: v for k, v in os.environ.items() if k not in ("SPE", "EPOCHS", "NUM_WORKERS", "GT_VAL")}
    env.update(RUN_DIR=str(tmp_path / "run"), NAS_HOME=str(tmp_path), MODES="pnp", DATASET=dataset,
               PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    if gt_val is not None:
        env["GT_VAL"] = gt_val
    done = subprocess.run(["bash", str(SCRIPT), "densex5"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    if val is not None:
        first = calls.pop(0)
        assert f"--splits {val} --pose_mode pnp" in first and "--box_noise" not in first
        assert f"--dataset {dataset} " in first
    assert len(calls) == 3
    assert all(f"--dataset {dataset} " in c for c in calls[:2])
    assert f"--splits {noisy} --pose_mode pnp --box_noise 0.1" in calls[0]
    assert "--splits test " in calls[1] and f"gdrnppdet-pbr_{dataset}-test_x.json" in calls[1]
    assert calls[2] == f"bop fastposevitmo_{dataset}-test.csv"


def test_dense_size_can_be_set_for_any_variant(tmp_path):
    done, args = train_args(tmp_path, "densesymx5l", "tless", {"DENSE": "128", "SPE": "633120"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert (args.dense_size, args.bop_epoch_samples, args.dataset) == (128, 633120, "TLESS")
