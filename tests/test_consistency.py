"""M18.8: reprojection consistency between the regression pose and the predicted XYZ map."""

import numpy as np
import torch

from src.bop_dataset import crop_warp_matrix
from src.engine import TrainingConfig, consistency_weight_at, crop_pixel_grid, reprojection_consistency
from src.utils import (
    get_apparent_orientation,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_6d,
    rotation_matrix_to_quaternion,
    translation_to_bbox_relative_translation,
)

S = 8


def random_rotation(gen):
    q = torch.randn(4, generator=gen)
    q = q / q.norm()
    return quaternion_to_rotation_matrix(q[None])[0]


def make_batch(n=3, seed=0):
    """Ground-truth pose, camera and crop, with the exact network outputs and XYZ map they imply."""
    gen = torch.Generator().manual_seed(seed)
    K = torch.tensor([[572.4, 0, 325.0], [0, 573.6, 243.0], [0, 0, 1.0]]).repeat(n, 1, 1)
    R = torch.stack([random_rotation(gen) for _ in range(n)])
    T = torch.stack(
        [torch.tensor([60.0 * i - 40.0, 30.0 - 20.0 * i, 600.0 + 150.0 * i]) for i in range(n)]
    )
    diameter = torch.tensor([150.0, 200.0, 250.0])[:n]
    # a crop box around the projected centre (K coordinates)
    ctr = torch.stack([K[:, 0, 0] * T[:, 0] / T[:, 2] + K[:, 0, 2], K[:, 1, 1] * T[:, 1] / T[:, 2] + K[:, 1, 2]], 1)
    side = K[:, 0, 0] * diameter / T[:, 2]
    bbox = torch.cat([ctr - side[:, None] / 2, ctr + side[:, None] / 2], 1)
    U = translation_to_bbox_relative_translation(
        T, bbox, None, K=K, depth_mode="site", diameter=diameter
    )
    R_app = quaternion_to_rotation_matrix(
        get_apparent_orientation(T, rotation_matrix_to_quaternion(R))
    )
    rot6d = rotation_matrix_to_6d(R_app)
    # the object point seen by every dense cell, at a depth near the object centre
    centre = torch.zeros(n, 3)
    half = torch.full((n, 3), 100.0)
    uv = crop_pixel_grid(bbox, S)  # (n, S*S, 2)
    z = T[:, 2:3] + torch.linspace(-20, 20, S * S)[None]
    cam = torch.stack(
        [(uv[..., 0] - K[:, 0, 2:3]) / K[:, 0, 0:1] * z, (uv[..., 1] - K[:, 1, 2:3]) / K[:, 1, 1:2] * z, z], -1
    )
    obj = (cam - T[:, None]) @ R  # = R^T (p - T) for each row
    xyz = (obj - centre[:, None]) / half[:, None]
    dense = torch.zeros(n, 4, S, S)
    dense[:, 1:4] = xyz.transpose(1, 2).reshape(n, 3, S, S)
    ones = torch.ones(n, 1, S, S)
    return dict(U=U, rot6d=rot6d, dense=dense, mask=ones, valid=ones, bbox=bbox, K=K,
                diameter=diameter, centre=centre, half=half)


def loss_of(b, **kw):
    return reprojection_consistency(
        b["U"], b["rot6d"], b["dense"], b["mask"], b["valid"], b["bbox"], b["K"],
        b["diameter"], b["centre"], b["half"], **kw,
    )


def test_pixel_grid_matches_pnp_formula():
    bbox = torch.tensor([[100.0, 80.0, 220.0, 170.0]])
    grid = crop_pixel_grid(bbox, S, 1.0)[0].numpy()
    M = crop_warp_matrix(bbox[0].tolist(), S, 1.0)
    xs, ys = np.meshgrid(np.arange(S), np.arange(S))
    u = (xs - M[0, 2]) / M[0, 0] + 0.5
    v = (ys - M[1, 2]) / M[1, 1] + 0.5
    np.testing.assert_allclose(grid, np.stack([u, v], -1).reshape(-1, 2), atol=1e-4)


def test_zero_loss_with_exact_outputs():
    b = make_batch()
    assert loss_of(b).item() < 1e-5


def test_loss_grows_when_pose_or_xyz_is_wrong():
    b = make_batch()
    wrong = dict(b)
    wrong["U"] = b["U"] + torch.tensor([0.05, 0.0, 0.0])
    assert loss_of(wrong).item() > 1e-3
    wrong = dict(b)
    wrong["dense"] = b["dense"].clone()
    wrong["dense"][:, 1] += 0.2
    assert loss_of(wrong).item() > 1e-3


def test_masked_pixels_are_ignored():
    b = make_batch()
    b["dense"][:, 1:4, :4] += 5.0  # garbage in the upper half
    b["mask"] = torch.ones_like(b["mask"])
    b["mask"][:, :, :4] = 0
    assert loss_of(b).item() < 1e-5


def test_detach_modes_route_gradients():
    for detach, want_pose, want_xyz in (("none", True, True), ("xyz", True, False), ("pose", False, True)):
        b = make_batch()
        b["U"] = (b["U"] + 0.02).requires_grad_(True)
        b["rot6d"] = b["rot6d"].clone().requires_grad_(True)
        b["dense"] = b["dense"].clone().requires_grad_(True)
        loss_of(b, detach=detach).backward()
        has = lambda t: t.grad is not None and t.grad.abs().sum() > 0  # noqa: E731
        assert has(b["U"]) == want_pose and has(b["rot6d"]) == want_pose
        assert (b["dense"].grad is not None and b["dense"].grad[:, 1:4].abs().sum() > 0) == want_xyz


def test_error_is_clamped_for_wild_xyz():
    b = make_batch()
    b["dense"][:, 1:4] = torch.randn_like(b["dense"][:, 1:4]) * 50.0  # points anywhere, even behind
    assert loss_of(b, max_err=0.25).item() <= 0.25 + 1e-6


def test_warmup_ramps_linearly_then_holds():
    cfg = TrainingConfig(rotation_format="matrix", consistency_weight=10.0, consistency_warmup_epochs=4.0)
    assert consistency_weight_at(cfg, 0, 0.0) == 0.0
    assert abs(consistency_weight_at(cfg, 1, 0.0) - 2.5) < 1e-9
    assert abs(consistency_weight_at(cfg, 2, 0.5) - 6.25) < 1e-9
    assert consistency_weight_at(cfg, 7, 0.9) == 10.0
