"""M18.10: the symmetry of the XYZ target picked from the predicted XYZ map (no regression head)."""

import os
import subprocess
import sys

import pytest
import torch

from src.bop_dataset import SPLITS, object_extents, symmetry_table
from src.engine import (
    TrainingConfig,
    ValidationConfig,
    symmetric_xyz_target_from_map,
    train_epoch,
    val_epoch,
)
from src.losses import SymmetricRotation6DLoss, dense_losses
from tests.test_dense_engine import batch
from tests.test_no_regression_head import NoHeadDense, boom
from tests.test_symmetric_xyz import BOP_ROOT, pytestmark  # noqa: F401 (skip without the BOP tree)


def setup(name):
    cfg = SPLITS[name]
    crit = SymmetricRotation6DLoss(*symmetry_table(BOP_ROOT, cfg["models_dataset"], cfg["obj_ids"]))
    centre, half = object_extents(BOP_ROOT, cfg["models_dataset"], cfg["obj_ids"])
    f32 = dict(dtype=torch.float32)
    return crit, torch.as_tensor(centre, **f32), torch.as_tensor(half, **f32), list(cfg["obj_ids"])


def maps(n, size=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    xyz = torch.rand(n, 3, size, size, generator=g) * 2 - 1
    return xyz, (torch.rand(n, 1, size, size, generator=g) > 0.3).float()


# eggbox, glue; a shifted and a continuous YCB-V symmetry; T-LESS continuous and discrete
@pytest.mark.parametrize(
    "name,obj_id", [("lmo", 10), ("lmo", 11), ("ycbv", 19), ("ycbv", 13), ("tless", 1), ("tless", 5)]
)
def test_a_map_of_symmetric_pose_k_gets_target_k(name, obj_id):
    crit, centre, half, ids = setup(name)
    o = torch.tensor([ids.index(obj_id)])
    assert crit.is_symmetric[o].item()
    xyz, valid = maps(1)
    n_sym = crit.sym_table.shape[1]
    for k in range(0, n_sym, max(1, n_sym // 12)):
        predicted = crit.symmetric_xyz(xyz, torch.tensor([k]), o, centre, half)
        noise = 1e-4 * torch.randn(predicted.shape, generator=torch.Generator().manual_seed(k))
        dense = torch.cat([torch.zeros_like(valid), predicted + noise], dim=1)
        dense = torch.where(valid > 0, dense, torch.full_like(dense, 50.0))  # must be ignored
        target = symmetric_xyz_target_from_map(crit, dense, xyz, valid, o, centre, half)
        torch.testing.assert_close(target, predicted, atol=2e-3, rtol=0)


@pytest.mark.parametrize("name", ["lmo", "ycbv", "tless"])
def test_target_gives_the_smallest_loss_of_every_crop(name):
    crit, centre, half, ids = setup(name)
    obj = torch.arange(len(ids))
    xyz, valid = maps(len(ids))
    pred, _ = maps(len(ids), seed=1)
    dense = torch.cat([torch.zeros_like(valid), pred], dim=1)
    target = symmetric_xyz_target_from_map(crit, dense, xyz, valid, obj, centre, half)
    for i in range(len(ids)):
        one = slice(i, i + 1)
        loss = lambda t: dense_losses(dense[one], valid[one], t, valid[one])[1].item()  # noqa: E731,B023
        every = [
            loss(crit.symmetric_xyz(xyz[one], torch.tensor([k]), obj[one], centre, half))
            for k in range(crit.sym_table.shape[1])
        ]
        assert loss(target[one]) == pytest.approx(min(every), abs=1e-5)
        if not crit.is_symmetric[i]:
            assert torch.equal(target[one], xyz[one])  # untouched, bit for bit


def test_symmetric_flags_match_the_datasets():
    counts = {name: int(setup(name)[0].is_symmetric.sum()) for name in ("lmo", "ycbv", "tless")}
    assert counts["lmo"] == 2 and counts["tless"] == 27 and counts["ycbv"] > 0


def eggbox_batch(ids):
    b = batch()
    b["obj_idx"] = torch.full((4,), ids.index(10))
    return b


def test_epochs_without_regression_head_use_the_symmetric_target():
    crit, centre, half, ids = setup("lmo")
    b, model = eggbox_batch(ids), NoHeadDense()
    with torch.no_grad():
        dense = model(b["images"], return_dense=True)[1]
    target = symmetric_xyz_target_from_map(
        crit, dense, b["xyz"], b["xyz_valid"], b["obj_idx"], centre, half
    )
    symmetric = sum(dense_losses(dense, b["mask"], target, b["xyz_valid"])).item()
    plain = sum(dense_losses(dense, b["mask"], b["xyz"], b["xyz_valid"])).item()
    assert symmetric < plain - 1e-4  # the test tells the two apart
    shared = dict(
        rotation_format="matrix", merge_outputs=True, dense=True, regression_head=False,
        symmetry_choice="xyz", xyz_centre=centre, xyz_half=half,
    )
    val = val_epoch(
        model, [b], boom, boom, torch.device("cpu"), 0, None,
        ValidationConfig(symmetry_criterion=crit, **shared),
    )
    assert val[0] == pytest.approx(symmetric, abs=1e-5)
    before = model.dense.weight.detach().clone()
    total, _, _ = train_epoch(
        model, [b], torch.optim.SGD(model.parameters(), lr=0.1), boom, crit, torch.device("cpu"),
        0, None, TrainingConfig(symmetric_xyz=True, use_per_iteration_scheduling=False, **shared),
    )
    assert total == pytest.approx(symmetric, abs=1e-5)
    assert not torch.equal(before, model.dense.weight)


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--no_regression_head", "--dense_symmetric_xyz"], "needs --dense_symmetry_choice xyz"),
        (["--dense_symmetry_choice", "xyz"], "needs --dense_symmetric_xyz"),
    ],
)
def test_wrong_flag_combinations_are_refused(flags, message):
    done = subprocess.run(
        [sys.executable, "src/train.py", "--dataset", "LMO", "--dense_heads",
         "--symmetric_rotation_loss", "--rotation_format", "matrix", "--rotation_loss",
         "6d_relative_frobenius", "--selection_metric", "val_loss", *flags],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "."},
    )
    assert done.returncode == 2 and message in done.stderr
