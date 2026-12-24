"""M18.9: a model without the regression head trains and validates on the dense outputs only."""

import pytest
import torch

from src.engine import TrainingConfig, ValidationConfig, train_epoch, val_epoch
from tests.test_dense_engine import batch


class NoHeadDense(torch.nn.Module):
    """Dense-only model: the forward returns (None, dense) like FastPoseViT(regression_head=False)."""

    def __init__(self, size=8):
        super().__init__()
        self.dense = torch.nn.Conv2d(3, 4, 1)
        self.size = size

    def forward(self, x, obj_idx=None, return_dense=False):
        dense = self.dense(torch.nn.functional.adaptive_avg_pool2d(x, self.size))
        if not return_dense:
            raise ValueError("a model without the regression head only returns (None, dense)")
        return None, dense


def boom(*args):
    raise AssertionError("no pose loss may be computed without the regression head")


def test_train_epoch_without_head_uses_dense_losses_only():
    model = NoHeadDense()
    before = model.dense.weight.detach().clone()
    config = TrainingConfig(
        rotation_format="matrix",
        merge_outputs=True,
        use_per_iteration_scheduling=False,
        dense=True,
        mask_loss_weight=1.0,
        xyz_loss_weight=2.0,
        regression_head=False,
    )
    total, trans, rot = train_epoch(
        model, [batch(), batch()], torch.optim.SGD(model.parameters(), lr=0.1),
        boom, boom, torch.device("cpu"), 0, None, config,
    )
    assert trans == 0.0 and rot == 0.0 and total > 0
    assert not torch.equal(before, model.dense.weight)


def test_val_epoch_without_head_reports_dense_loss():
    model = NoHeadDense()
    config = ValidationConfig(
        rotation_format="matrix", merge_outputs=True, dense=True, regression_head=False
    )
    val_loss, val_trans, val_rot, metrics = val_epoch(
        model, [batch()], boom, boom, torch.device("cpu"), 0, None, config
    )
    assert val_loss > 0 and val_trans == 0.0 and val_rot == 0.0
    assert "bop" not in metrics and "dense" in metrics


def test_no_head_forward_without_dense_is_an_error():
    with pytest.raises(ValueError):
        NoHeadDense()(torch.zeros(1, 3, 16, 16))


def test_vit_b_without_regression_head_builds_and_returns_dense_only():
    from src.models import FastPoseViT

    kwargs = dict(
        vit_model="vit_b_16_no_weights", num_hidden_layers=0, hidden_layer_dim=0,
        out_dim_translation=3, out_dim_rotation=6, merge_outputs=True, no_mlp=True,
        dense_heads=True, dense_size=16,
    )
    full = FastPoseViT(**kwargs).eval()
    model = FastPoseViT(regression_head=False, **kwargs).eval()
    assert model.translation is None and model.rotation is None and model.output is None
    assert sum(p.numel() for p in model.parameters()) < sum(p.numel() for p in full.parameters())
    x = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        pose, dense = model(x, return_dense=True)
    assert pose is None and dense.shape == (1, 4, 16, 16)
    with pytest.raises(ValueError):
        model(x)
