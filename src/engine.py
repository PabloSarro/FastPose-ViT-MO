# This file contains the training and validation loops for the model.

import logging
import os
from collections import deque
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from src.utils import (
    smooth_loss,
    process_rotation,
    bbox_relative_translation_to_translation,
    rotation_matrix_to_quaternion,
    get_absolute_orientation,
    rotation_matrix_to_6d,
    quaternion_to_rotation_matrix,
    get_rotation_matrix,
)
from src.losses import SymmetricRotation6DLoss, dense_losses
from src.metrics import compute_metrics

logger = logging.getLogger("src.utils")  # the training log: setup_logging attaches its handlers there


@dataclass
class TrainingConfig:
    """Configuration for training parameters."""

    rotation_format: str
    rotation_loss_type: Optional[str] = None
    smooth_window: int = 500
    merge_outputs: bool = False
    max_grad_norm: float = 1.0
    muon_lrs: Optional[list[float]] = None
    adam_lrs: Optional[list[float]] = None
    muon_param_groups: Optional[list[int]] = None
    adam_param_groups: Optional[list[int]] = None
    use_per_iteration_scheduling: bool = True
    global_iteration_start: int = 0
    translation_loss_weight: float = 1.0  # M11: total = weight * translation + rotation (training)
    rotation_loss_weight: float = 1.0  # M18.7: weight of the rotation term of that total
    # M18 dense heads: total += mask_loss_weight * BCE(mask) + xyz_loss_weight * L1(XYZ)
    dense: bool = False
    mask_loss_weight: float = 1.0
    xyz_loss_weight: float = 1.0
    # M18.9: False = the model has no regression head (pose from PnP only): no pose losses
    regression_head: bool = True
    # M18.6a: XYZ target of the symmetry the rotation loss picks (needs SymmetricRotation6DLoss
    # as rotation_criterion); the model-box centre / half-extent tensors (n_obj, 3) on the device
    symmetric_xyz: bool = False
    symmetry_choice: str = "rotation"  # M18.10: "xyz" = picked from the predicted XYZ map instead
    xyz_centre: Optional[torch.Tensor] = None
    xyz_half: Optional[torch.Tensor] = None
    # M18.8 reprojection consistency between the regression pose and the predicted XYZ map
    # (weight 0 = off). detach: "none" (both heads get gradient), "xyz" (the XYZ map is a constant:
    # the regression head learns from it) or "pose" (the pose is a constant: the XYZ head learns).
    consistency_weight: float = 0.0
    consistency_detach: str = "none"
    consistency_warmup_epochs: float = 10.0  # the weight ramps linearly from 0 over these epochs
    depth_mode: str = "site"
    crop_scale: float = 1.0


@dataclass
class ValidationConfig:
    """Configuration for validation parameters."""

    rotation_format: str
    smooth_window: int = 500
    merge_outputs: bool = False
    no_rotation_compensation: bool = False
    use_absolute_translation: bool = False
    depth_mode: str = "legacy"
    # BOP: src.bop_metrics.BOPPoseMetrics for the symmetric ADD(-S)/MSSD/MSPD recalls, or None
    pose_metrics: Optional[object] = None
    # M18: also report the dense losses and mask IoU (they are not part of the validation loss)
    dense: bool = False
    regression_head: bool = True  # M18.9: False = no pose metrics (the model has no pose output)
    # M18.6a: SymmetricRotation6DLoss (the training one) to pick the XYZ target's symmetry, + extents
    symmetry_criterion: Optional[object] = None
    symmetry_choice: str = "rotation"  # as TrainingConfig
    xyz_centre: Optional[torch.Tensor] = None
    xyz_half: Optional[torch.Tensor] = None


# Batch fields beyond SPEED's (images, translations, rotations, bboxes); None when absent
OPTIONAL_BATCH_KEYS = ("K", "img_wh", "obj_idx", "diameter")
# BOP batch fields SymmetricRotation6DLoss.pose_loss needs, in its argument order
SYMMETRIC_POSE_KEYS = ("R_m2c", "t_m2c", "K", "bboxes", "img_wh", "diameter")


def unpack_batch(batch: tuple | list | dict) -> dict:
    """Return a batch as a dict, whether it comes from SPEED or BOP.

    Args:
        batch: SPEED tuple (images, translations, rotations, bboxes), or a dict with those
            keys and optionally K (B, 3, 3), img_wh (B, 2), obj_idx (B,) and diameter (B,).

    Returns:
        Dict with keys images, translations, rotations, bboxes and OPTIONAL_BATCH_KEYS.
    """
    if isinstance(batch, dict):
        out = dict(batch)
    else:
        images, translations, rotations, bboxes = batch
        out = {
            "images": images,
            "translations": translations,
            "rotations": rotations,
            "bboxes": bboxes,
        }
    for key in OPTIONAL_BATCH_KEYS:
        out.setdefault(key, None)
    return out


def forward_model(
    model: nn.Module, images: torch.Tensor, obj_idx: torch.Tensor | None, merge_outputs: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model and split its output into (translations, rotations).

    Args:
        model: FastPoseViT model.
        images: Batch of images on the model's device.
        obj_idx: Object index of each sample for per-object heads, or None.
        merge_outputs: Whether the model has a single merged output head.

    Returns:
        Tuple of (pred_translations, pred_rotations).
    """
    output = model(images) if obj_idx is None else model(images, obj_idx)
    if merge_outputs:
        return output[:, :3], output[:, 3:]
    return output


def forward_dense(
    model: nn.Module, images: torch.Tensor, obj_idx: torch.Tensor | None, merge_outputs: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """forward_model for a model with dense heads: (translations, rotations, dense (B, 4, S, S))."""
    output, dense = model(images, obj_idx, return_dense=True)
    if output is None:  # M18.9: no regression head
        return None, None, dense
    if merge_outputs:
        return output[:, :3], output[:, 3:], dense
    return output[0], output[1], dense


def dense_targets_of(batch: dict, device: torch.device) -> tuple:
    """(mask, xyz, valid) of a batch on `device`; a clear error if the dataset has no dense targets."""
    if "mask" not in batch:
        raise KeyError("dense heads need dense targets: build the BOPDataset with dense_size > 0")
    return tuple(batch[k].to(device, non_blocking=True) for k in ("mask", "xyz", "xyz_valid"))


def consistency_weight_at(config: "TrainingConfig", epoch: int, progress: float) -> float:
    """Consistency weight at `epoch` (0-based) and the fraction `progress` of it: linear warm-up."""
    if config.consistency_warmup_epochs <= 0:
        return config.consistency_weight
    ramp = (epoch + progress) / config.consistency_warmup_epochs
    return config.consistency_weight * min(1.0, ramp)


def crop_pixel_grid(bboxes: torch.Tensor, size: int, crop_scale: float = 1.0) -> torch.Tensor:
    """K coordinates (u, v) of the centres of the size x size dense cells of each crop (B, size*size, 2).

    Same map as src.pnp.dense_correspondences: u = (x - M[0, 2]) / M[0, 0] + 0.5 with the
    crop_warp_matrix of the box, for the cell index x (and likewise v).
    """
    from src.bop_dataset import crop_warp_matrix

    idx = torch.arange(size, dtype=torch.float64)
    vv, uu = torch.meshgrid(idx, idx, indexing="ij")
    out = []
    for box in bboxes.detach().cpu().double().tolist():
        M = crop_warp_matrix(box, size, crop_scale)
        out.append(
            torch.stack(
                [(uu - M[0, 2]) / M[0, 0] + 0.5, (vv - M[1, 2]) / M[1, 1] + 0.5], dim=-1
            ).reshape(-1, 2)
        )
    return torch.stack(out).to(device=bboxes.device, dtype=torch.float32)


def reprojection_consistency(
    pred_translations: torch.Tensor,
    pred_rotations_6d: torch.Tensor,
    pred_dense: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor,
    bboxes: torch.Tensor,
    K: torch.Tensor,
    diameter: torch.Tensor | None,
    centre: torch.Tensor,
    half: torch.Tensor,
    depth_mode: str = "site",
    crop_scale: float = 1.0,
    detach: str = "none",
    huber: float = 0.05,
    max_err: float = 0.25,
) -> torch.Tensor:
    """M18.8: do the regression pose and the predicted XYZ map agree in the image?

    The pose recovered from the regression head (translation targets U and apparent rotation R',
    as in validation) moves the predicted object points of the pixels of the true mask into the
    camera; their projection must fall on the pixel they come from. Differentiable in both heads.

    Args:
        pred_translations: Raw predicted U (B, 3); pred_rotations_6d: raw 6D rotation (B, 6).
        pred_dense: (B, 4, S, S) network output (channels 1-3: normalised XYZ).
        mask, valid: True visible mask and "XYZ defined" maps (B, 1, S, S).
        bboxes: Crop boxes (B, 4) in K coordinates; K: (B, 3, 3); diameter: (B,) or None.
        centre, half: Per-sample model-box centre / half-extent in mm (B, 3).
        detach: "none", "xyz" or "pose" (which side is held constant).

    Returns:
        Mean over the pixels of the Huber loss of the reprojection distance / box side, with the
        distance clamped at max_err box sides.
    """
    with autocast("cuda", enabled=False):
        U = pred_translations.float()
        R6 = pred_rotations_6d.float()
        xyz = pred_dense[:, 1:4].float()
        if detach == "pose":
            U, R6 = U.detach(), R6.detach()
        if detach == "xyz":
            xyz = xyz.detach()
        bboxes = bboxes.float()
        T = bbox_relative_translation_to_translation(
            U, bboxes, None, K=K, depth_mode=depth_mode, diameter=diameter
        )
        q = rotation_matrix_to_quaternion(get_rotation_matrix(R6))
        R = quaternion_to_rotation_matrix(get_absolute_orientation(T, q))
        size = xyz.shape[-1]
        pts = xyz.flatten(2).transpose(1, 2) * half[:, None, :] + centre[:, None, :]  # (B, N, 3) mm
        cam = pts @ R.transpose(1, 2) + T[:, None, :]
        z = cam[..., 2].clamp(min=1.0)
        fx, fy = K[:, 0, 0, None], K[:, 1, 1, None]
        cx, cy = K[:, 0, 2, None], K[:, 1, 2, None]
        proj = torch.stack([cam[..., 0] / z * fx + cx, cam[..., 1] / z * fy + cy], dim=-1)
        uv = crop_pixel_grid(bboxes, size, crop_scale)
        side = (bboxes[:, 2:] - bboxes[:, :2]).amax(dim=1)[:, None]  # (B, 1)
        # clamped: with the untrained XYZ head the points lie anywhere (even behind the camera) and an
        # unbounded error blew up the first epoch of the first runs (2026-12-18, consistency 12 to 23)
        err = ((proj - uv).norm(dim=-1) / side).clamp(max=max_err)
        hub = torch.where(err < huber, 0.5 * err * err / huber, err - 0.5 * huber)
        w = (mask * valid).flatten(1).float()
        return (hub * w).sum() / w.sum().clamp(min=1.0)


def symmetric_xyz_target(
    criterion: SymmetricRotation6DLoss,
    xyz: torch.Tensor,
    pred_6d: torch.Tensor,
    rotations: torch.Tensor,
    obj_idx: torch.Tensor,
    batch: dict,
    centre: torch.Tensor,
    half: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """The XYZ target of the symmetry that `criterion` picks for the predicted rotation (M18.6a).

    Args:
        pred_6d: Raw predicted 6D rotations (B, 6); rotations: allocentric targets (B, 3, 3).
    """
    pose = None
    if criterion.has_offsets:  # symmetries that shift the model need the original BOP pose
        pose = tuple(batch[k].to(device, non_blocking=True) for k in SYMMETRIC_POSE_KEYS)
    k = criterion.choose_symmetry(pred_6d, rotations, obj_idx, pose)
    return criterion.symmetric_xyz(xyz, k, obj_idx, centre, half)


def symmetric_xyz_target_from_map(
    criterion: SymmetricRotation6DLoss,
    pred_dense: torch.Tensor,
    xyz: torch.Tensor,
    valid: torch.Tensor,
    obj_idx: torch.Tensor,
    centre: torch.Tensor,
    half: torch.Tensor,
) -> torch.Tensor:
    """The XYZ target of the symmetry closest to the predicted XYZ map (M18.10): works without a
    regression head. Crops of asymmetric objects keep their target exactly."""
    with torch.no_grad(), torch.autocast(xyz.device.type, enabled=False):
        k = criterion.choose_symmetry_from_xyz(
            pred_dense[:, 1:4], xyz, valid, obj_idx, centre, half
        )
        target = criterion.symmetric_xyz(xyz.float(), k, obj_idx, centre.float(), half.float())
        return torch.where(criterion.is_symmetric[obj_idx][:, None, None, None], target, xyz.float())


class ProgressTracker:
    """Handles progress tracking and smoothed loss display."""

    def __init__(self, smooth_window: int, desc: str) -> None:
        self.loss_deque: deque[float] = deque(maxlen=smooth_window)
        self.loss_translation_deque: deque[float] = deque(maxlen=smooth_window)
        self.loss_rotation_deque: deque[float] = deque(maxlen=smooth_window)
        self.pbar: tqdm | None = None
        self.desc = desc

    def setup_progress_bar(self, total_batches: int) -> tqdm:
        """Set up progress bar for the epoch.

        Args:
            total_batches: Total number of batches in the epoch.

        Returns:
            The initialized tqdm progress bar.
        """
        # DDP: only rank 0 shows progress bars
        disable = int(os.environ.get("RANK", "0")) != 0
        self.pbar = tqdm(total=total_batches, desc=self.desc, disable=disable)
        return self.pbar

    def update_losses(
        self,
        total_loss: torch.Tensor,
        trans_loss: torch.Tensor,
        rot_loss: torch.Tensor,
        batch_idx: int,
    ) -> None:
        """Update loss tracking and display every 10 batches.

        Args:
            total_loss: Total loss of the batch (scalar tensor, may be on the GPU).
            trans_loss: Translation loss of the batch.
            rot_loss: Rotation loss of the batch.
            batch_idx: Current batch index.
        """
        update_interval = 10
        if batch_idx % update_interval == 0:
            # Only the displayed batches are copied to the CPU, in one transfer: a .item() per
            # batch made the CPU wait for the GPU at every step instead of queueing the next one
            total_loss, trans_loss, rot_loss = (
                torch.stack([total_loss, trans_loss, rot_loss]).detach().tolist()
            )
            self.loss_deque.append(total_loss)
            self.loss_translation_deque.append(trans_loss)
            self.loss_rotation_deque.append(rot_loss)

            smoothed_loss = smooth_loss(self.loss_deque)
            smoothed_loss_translation = smooth_loss(self.loss_translation_deque)
            smoothed_loss_rotation = smooth_loss(self.loss_rotation_deque)

            self.pbar.set_postfix(
                {
                    "loss": f"{smoothed_loss:.4f}",
                    "trans_loss": f"{smoothed_loss_translation:.4f}",
                    "rot_loss": f"{smoothed_loss_rotation:.4f}",
                }
            )

            self.pbar.update(update_interval)

    def close(self) -> None:
        """Close the progress bar."""
        if self.pbar:
            self.pbar.close()


class LossAccumulator:
    """Efficiently accumulates losses with minimal GPU-CPU transfers."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.total_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        self.translation_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        self.rotation_loss = torch.tensor(0.0, device=device, dtype=torch.float32)

    def add_batch_losses(
        self, total: torch.Tensor, translation: torch.Tensor, rotation: torch.Tensor
    ) -> None:
        """Add losses from a batch keeping everything on GPU.

        Args:
            total: Total loss tensor for the batch.
            translation: Translation loss tensor for the batch.
            rotation: Rotation loss tensor for the batch.
        """
        self.total_loss.add_(total.detach())
        self.translation_loss.add_(translation.detach())
        self.rotation_loss.add_(rotation.detach())

    def sums(self) -> list[float]:
        """The summed total, translation and rotation losses (for a checkpoint inside an epoch)."""
        return torch.stack([self.total_loss, self.translation_loss, self.rotation_loss]).tolist()

    def load_sums(self, sums: list[float]) -> None:
        """Continue from the sums of an interrupted epoch."""
        for total, value in zip(
            (self.total_loss, self.translation_loss, self.rotation_loss), sums, strict=True
        ):
            total.fill_(value)

    def get_averages(self, num_batches: int) -> tuple[float, float, float]:
        """Get average losses across all accumulated batches.

        Args:
            num_batches: Number of batches accumulated.

        Returns:
            Tuple of (average_total_loss, average_translation_loss, average_rotation_loss).
        """
        inv_batches = torch.tensor(1.0 / num_batches, device=self.device, dtype=torch.float32)

        # Batch the final GPU-CPU transfer
        loss_tensor = torch.stack(
            [
                self.total_loss * inv_batches,
                self.translation_loss * inv_batches,
                self.rotation_loss * inv_batches,
            ]
        ).cpu()

        return loss_tensor[0].item(), loss_tensor[1].item(), loss_tensor[2].item()


class CoordinateTransformer:
    """Handles coordinate space transformations for validation."""

    def __init__(
        self,
        rotation_format: str,
        val_camera,
        no_rotation_compensation: bool,
        use_absolute_translation: bool = False,
        depth_mode: str = "legacy",
    ) -> None:
        self.rotation_format = rotation_format
        self.val_camera = val_camera
        self.no_rotation_compensation = no_rotation_compensation
        self.use_absolute_translation = use_absolute_translation
        self.depth_mode = depth_mode
        self.is_matrix_format = rotation_format == "matrix"

    def transform_to_absolute(
        self,
        pred_translations: torch.Tensor,
        pred_rotations: torch.Tensor,
        translations: torch.Tensor,
        rotations: torch.Tensor,
        bboxes: torch.Tensor | None,
        K: torch.Tensor | None = None,
        img_wh: torch.Tensor | None = None,
        diameter: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Transform predictions and targets to absolute coordinate space.

        Args:
            pred_translations: Predicted translation vectors.
            pred_rotations: Predicted rotation tensors.
            translations: Ground truth translation vectors.
            rotations: Ground truth rotation tensors.
            bboxes: Bounding box tensors or None.
            K: Per-sample intrinsics (B, 3, 3), or None for the val_camera.
            img_wh: Per-sample image (width, height) (B, 2), for K with depth_mode "legacy".
            diameter: Per-sample object diameters (B,), for depth_mode "site".

        Returns:
            Tuple of (abs_pred_translations, abs_pred_rotations, abs_translations, abs_rotations).
        """
        device = pred_translations.device
        device_bboxes = bboxes.to(device, non_blocking=True) if bboxes is not None else None

        # Check if transformations are needed
        has_bbox = device_bboxes is not None and not torch.all(device_bboxes.eq(0))
        needs_rotation_transform = self.is_matrix_format or not self.no_rotation_compensation
        needs_translation_transform = has_bbox and not self.use_absolute_translation

        # Only clone if we actually need to modify the tensors
        if needs_translation_transform:
            abs_pred_translations = pred_translations.clone()
            abs_translations = translations.clone()
        else:
            abs_pred_translations = pred_translations
            abs_translations = translations

        if needs_rotation_transform:
            abs_pred_rotations = pred_rotations.clone()
            abs_rotations = rotations.clone()
        else:
            abs_pred_rotations = pred_rotations
            abs_rotations = rotations

        # Convert matrix rotations to quaternions
        if self.is_matrix_format:
            abs_pred_rotations = rotation_matrix_to_quaternion(abs_pred_rotations)
            abs_rotations = rotation_matrix_to_quaternion(abs_rotations)

        # Convert relative translations to absolute
        if has_bbox:
            # Per-sample camera and object values (BOP); none of them for SPEED
            camera_kwargs = {}
            if K is not None or self.depth_mode != "legacy":
                camera_kwargs = {
                    "K": K.to(device, non_blocking=True) if K is not None else None,
                    "img_wh": img_wh.to(device, non_blocking=True) if img_wh is not None else None,
                    "depth_mode": self.depth_mode,
                    "diameter": (
                        diameter.to(device, non_blocking=True) if diameter is not None else None
                    ),
                }
            abs_pred_translations = bbox_relative_translation_to_translation(
                abs_pred_translations,
                device_bboxes,
                self.val_camera,
                **camera_kwargs,
            )
            abs_translations = bbox_relative_translation_to_translation(
                abs_translations,
                device_bboxes,
                self.val_camera,
                **camera_kwargs,
            )

        # Apply rotation compensation
        if not self.no_rotation_compensation:
            abs_pred_rotations = get_absolute_orientation(
                translation=abs_pred_translations,
                rotation_quat=abs_pred_rotations,
                no_rotation_compensation=self.no_rotation_compensation,
            )
            abs_rotations = get_absolute_orientation(
                translation=abs_translations,
                rotation_quat=abs_rotations,
                no_rotation_compensation=self.no_rotation_compensation,
            )

        return abs_pred_translations, abs_pred_rotations, abs_translations, abs_rotations


def apply_style_augmentation(
    images: torch.Tensor,
    style_augmentor,
    train_dataset,
    device: torch.device,
) -> torch.Tensor:
    """Apply style augmentation to images if configured.

    Args:
        images: Batch of input images tensor.
        style_augmentor: StyleAugmentor instance or None.
        train_dataset: Training dataset with style augmentation methods.
        device: Target device for computation.

    Returns:
        Processed images tensor on the target device.
    """
    if (
        style_augmentor is not None
        and train_dataset is not None
        and hasattr(train_dataset, "domain_gap_pixel_augmentation")
        and train_dataset.domain_gap_pixel_augmentation
        and train_dataset.do_style_aug
    ):
        try:
            images = images.to(device, non_blocking=True)
            styled_images = style_augmentor(images, alpha=0.5)
            return train_dataset.finalize_style_augmented_batch(styled_images)
        except Exception as e:
            logging.warning(f"Style augmentation failed: {e}")
            return train_dataset.finalize_style_augmented_batch(
                images.to(device, non_blocking=True)
            )

    return images.to(device, non_blocking=True)


def update_learning_rates(
    optimizer: optim.Optimizer,
    current_iteration: int,
    muon_lrs: list[float] | None,
    adam_lrs: list[float] | None,
    muon_param_groups: list[int] | None,
    adam_param_groups: list[int] | None,
    scheduler,
    use_per_iteration_scheduling: bool = True,
    epoch: int = 0,
) -> None:
    """Update learning rates for optimizers.

    Args:
        optimizer: The optimizer to update.
        current_iteration: Current training iteration.
        muon_lrs: Pre-computed learning rates for Muon parameters.
        adam_lrs: Pre-computed learning rates for Adam parameters.
        muon_param_groups: Indices of Muon parameter groups.
        adam_param_groups: Indices of Adam parameter groups.
        scheduler: Learning rate scheduler or None.
        use_per_iteration_scheduling: Whether to step per iteration.
        epoch: Current epoch number.
    """
    if muon_lrs is not None:
        # Choose index based on scheduling mode
        if use_per_iteration_scheduling:
            lr_index = min(current_iteration, len(muon_lrs) - 1)
        else:
            # For per-epoch scheduling, use epoch as index
            lr_index = min(epoch, len(muon_lrs) - 1)

        muon_lr = muon_lrs[lr_index]
        adam_lr = adam_lrs[lr_index] if adam_lrs else muon_lr * 0.1

        if muon_param_groups:
            for idx in muon_param_groups:
                optimizer.param_groups[idx]["lr"] = muon_lr
        if adam_param_groups:
            for idx in adam_param_groups:
                optimizer.param_groups[idx]["lr"] = adam_lr
    elif scheduler is not None and use_per_iteration_scheduling:
        # Only step scheduler per-iteration if explicitly using per-iteration scheduling
        scheduler.step()


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    translation_criterion: nn.Module,
    rotation_criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
    config: TrainingConfig,
    scaler: GradScaler = None,
    style_augmentor: nn.Module = None,
    train_dataset=None,
    scheduler=None,
    start_batch: int = 0,
    loss_sums: list[float] | None = None,
    after_batch=None,
) -> tuple[float, float, float]:
    """
    Training loop with simplified interface using configuration objects.

    Args:
        model: Model to train
        train_loader: Training data loader
        optimizer: Optimizer to use for training
        translation_criterion: Translation loss criterion
        rotation_criterion: Rotation loss criterion
        device: Device to use for training
        epoch: Current epoch
        writer: Tensorboard writer
        config: Training configuration object
        scaler: Mixed precision gradient scaler
        style_augmentor: StyleAugmentor for neural style transfer
        train_dataset: Training dataset for finalizing style-augmented images
        scheduler: Learning rate scheduler for per-iteration stepping
        start_batch: Batches of this epoch already done (resume inside an epoch); train_loader must
            then yield only the remaining ones, while len(train_loader) stays the whole epoch
        loss_sums: The loss sums of those batches, as given to after_batch
        after_batch: Called after every step as after_batch(batches_done, get_loss_sums), where
            get_loss_sums() returns the loss sums of the epoch so far (list of floats)

    Returns:
        tuple[float, float, float]: Total loss, translation loss, rotation loss
    """
    model.train()

    # Initialize helper objects
    loss_accumulator = LossAccumulator(device)
    progress_tracker = ProgressTracker(config.smooth_window, f"Epoch {epoch + 1} [Train]")
    total_batches = len(train_loader)
    progress_tracker.setup_progress_bar(total_batches)

    # Use global iteration counter from config
    current_iteration = config.global_iteration_start + start_batch
    is_6d_rotation_loss = config.rotation_loss_type and "6d" in config.rotation_loss_type
    dense_sums = torch.zeros(3, device=device)  # M18: summed mask BCE, XYZ L1, M18.8 consistency
    if start_batch:
        progress_tracker.pbar.update(start_batch)
        loss_accumulator.load_sums(loss_sums[:3])
        dense_sums += torch.tensor(loss_sums[3:], device=device)

    def get_loss_sums() -> list[float]:
        return loss_accumulator.sums() + dense_sums.tolist()

    for batch_idx, batch in enumerate(train_loader, start=start_batch):
        batch = unpack_batch(batch)
        images, translations, rotations, bboxes = (
            batch["images"],
            batch["translations"],
            batch["rotations"],
            batch["bboxes"],
        )
        obj_idx = batch["obj_idx"]

        # Apply style augmentation
        images = apply_style_augmentation(images, style_augmentor, train_dataset, device)

        # Move data to device
        translations = translations.to(device, non_blocking=True)
        rotations = rotations.to(device, non_blocking=True)
        if obj_idx is not None:
            obj_idx = obj_idx.to(device, non_blocking=True)

        # Forward pass with conditional autocast
        use_amp = scaler is not None
        with autocast("cuda", enabled=use_amp):
            if config.dense:
                pred_translations, pred_rotations, pred_dense = forward_dense(
                    model, images, obj_idx, config.merge_outputs
                )
            else:
                pred_translations, pred_rotations = forward_model(
                    model, images, obj_idx, config.merge_outputs
                )

            if config.regression_head:
                # Process rotations based on loss type
                if isinstance(rotation_criterion, SymmetricRotation6DLoss) and (
                    rotation_criterion.has_offsets
                ):
                    # M8: symmetries that also shift the model (YCB-V clamps): the translation label
                    # follows the symmetric pose the rotation loss picks
                    loss_rotation, translations = rotation_criterion.pose_loss(
                        pred_rotations,
                        obj_idx,
                        *(batch[k].to(device, non_blocking=True) for k in SYMMETRIC_POSE_KEYS),
                    )
                elif isinstance(rotation_criterion, SymmetricRotation6DLoss):
                    loss_rotation = rotation_criterion(pred_rotations, rotations, obj_idx)
                elif is_6d_rotation_loss:
                    target_rotations_6d = rotation_matrix_to_6d(rotations)
                    loss_rotation = rotation_criterion(pred_rotations, target_rotations_6d)
                else:
                    pred_rotations = process_rotation(pred_rotations, config.rotation_format)
                    loss_rotation = rotation_criterion(pred_rotations, rotations)

                loss_translation = translation_criterion(pred_translations, translations, bboxes)
                total_loss = (
                    config.translation_loss_weight * loss_translation
                    + config.rotation_loss_weight * loss_rotation
                )
            else:  # M18.9: PnP only, no pose loss
                loss_translation = loss_rotation = torch.zeros((), device=device)
                total_loss = loss_translation
            if config.dense:
                mask, xyz, valid = dense_targets_of(batch, device)
                if config.symmetric_xyz and config.symmetry_choice == "xyz":
                    xyz = symmetric_xyz_target_from_map(
                        rotation_criterion, pred_dense, xyz, valid, obj_idx,
                        config.xyz_centre, config.xyz_half,
                    )
                elif config.symmetric_xyz:
                    xyz = symmetric_xyz_target(
                        rotation_criterion, xyz, pred_rotations, rotations, obj_idx, batch,
                        config.xyz_centre, config.xyz_half, device,
                    )
                loss_mask, loss_xyz = dense_losses(pred_dense, mask, xyz, valid)
                total_loss = (
                    total_loss
                    + config.mask_loss_weight * loss_mask
                    + config.xyz_loss_weight * loss_xyz
                )
                loss_cons = torch.zeros((), device=device)
                if config.consistency_weight > 0:
                    ids = obj_idx.to(device)
                    loss_cons = reprojection_consistency(
                        pred_translations, pred_rotations, pred_dense, mask, valid,
                        bboxes.to(device), batch["K"].to(device),
                        batch["diameter"].to(device) if batch["diameter"] is not None else None,
                        config.xyz_centre[ids], config.xyz_half[ids],
                        config.depth_mode, config.crop_scale, config.consistency_detach,
                    )
                    total_loss = total_loss + loss_cons * consistency_weight_at(
                        config, epoch, batch_idx / total_batches
                    )
                dense_sums += torch.stack(
                    [loss_mask.detach(), loss_xyz.detach(), loss_cons.detach()]
                )

        # Backward pass
        if use_amp:
            scaler.scale(total_loss).backward()
            if config.max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

        optimizer.zero_grad(set_to_none=True)

        # Update learning rates
        update_learning_rates(
            optimizer,
            current_iteration,
            config.muon_lrs,
            config.adam_lrs,
            config.muon_param_groups,
            config.adam_param_groups,
            scheduler,
            config.use_per_iteration_scheduling,
            epoch,
        )
        current_iteration += 1

        # Update tracking
        loss_accumulator.add_batch_losses(total_loss, loss_translation, loss_rotation)

        # Update progress and loss display every 10 batches
        progress_tracker.update_losses(total_loss, loss_translation, loss_rotation, batch_idx)

        if after_batch is not None:
            after_batch(batch_idx + 1, get_loss_sums)

    progress_tracker.close()

    # Get final averages
    train_loss, train_loss_translation, train_loss_rotation = loss_accumulator.get_averages(
        total_batches
    )

    if config.dense:
        mask_avg, xyz_avg, cons_avg = (dense_sums / total_batches).tolist()
        logger.info(
            f"Epoch {epoch + 1} dense train losses: mask BCE {mask_avg:.4f}, XYZ L1 {xyz_avg:.4f}"
            + (f", consistency {cons_avg:.4f}" if config.consistency_weight > 0 else "")
        )
        if writer is not None:
            writer.add_scalar("Loss/Train/Mask", mask_avg, epoch)
            writer.add_scalar("Loss/Train/XYZ", xyz_avg, epoch)

    # Log results
    if writer is not None:
        writer.add_scalar("Loss/Train/Total", train_loss, epoch)
        writer.add_scalar("Loss/Train/Translation", train_loss_translation, epoch)
        writer.add_scalar("Loss/Train/Rotation", train_loss_rotation, epoch)

    return train_loss, train_loss_translation, train_loss_rotation


def val_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    translation_criterion: nn.Module,
    rotation_criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
    config: ValidationConfig,
    val_dataset=None,
) -> tuple[float, float, float, dict]:
    """
    Validation loop with simplified interface using configuration objects.

    Args:
        model: Model to validate
        val_loader: Validation data loader
        translation_criterion: Translation loss criterion
        rotation_criterion: Rotation loss criterion
        device: Device to use for validation
        epoch: Current epoch
        writer: Tensorboard writer
        config: Validation configuration object
        val_dataset: Validation dataset for camera parameters

    Returns:
        tuple[float, float, float, dict]: Total loss, translation loss, rotation loss, validation metrics
    """
    model.eval()

    # Initialize helper objects
    val_camera = val_dataset.camera if val_dataset else None
    coordinate_transformer = CoordinateTransformer(
        config.rotation_format,
        val_camera,
        config.no_rotation_compensation,
        config.use_absolute_translation,
        config.depth_mode,
    )
    progress_tracker = ProgressTracker(config.smooth_window, f"Epoch {epoch + 1} [Val]")
    if config.pose_metrics is not None:
        config.pose_metrics.reset()
    total_val_batches = len(val_loader)
    progress_tracker.setup_progress_bar(total_val_batches)

    # Initialize accumulators
    val_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
    val_loss_translation = torch.tensor(0.0, device=device, dtype=torch.float32)
    val_loss_rotation = torch.tensor(0.0, device=device, dtype=torch.float32)

    val_metrics = {
        "translation_metric_mean": 0.0,
        "rotation_metric_mean": 0.0,
        "relative_translation_metric_mean": 0.0,
        "relative_total_metric": 0.0,
    }

    inv_total_batches_tensor = torch.tensor(
        1.0 / total_val_batches, device=device, dtype=torch.float32
    )
    dense_sums = torch.zeros(4, device=device)  # M18: mask BCE, XYZ L1 (summed), mask inter, union

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            batch = unpack_batch(batch)
            images, translations, rotations, bboxes = (
                batch["images"],
                batch["translations"],
                batch["rotations"],
                batch["bboxes"],
            )
            obj_idx = batch["obj_idx"]

            # Move data to device
            images = images.to(device, non_blocking=True)
            translations = translations.to(device, non_blocking=True)
            rotations = rotations.to(device, non_blocking=True)
            if obj_idx is not None:
                obj_idx = obj_idx.to(device, non_blocking=True)

            # Forward pass with conditional autocast
            with autocast("cuda", enabled=device.type == "cuda"):
                if config.dense:
                    pred_translations, pred_rotations, pred_dense = forward_dense(
                        model, images, obj_idx, config.merge_outputs
                    )
                else:
                    pred_translations, pred_rotations = forward_model(
                        model, images, obj_idx, config.merge_outputs
                    )

                if config.regression_head:
                    pred_6d = pred_rotations  # raw network rotation (M18.6a symmetric XYZ target)
                    pred_rotations = process_rotation(pred_rotations, config.rotation_format)

            if not config.regression_head:  # M18.9: dense metrics only
                loss_translation = loss_rotation = total_loss = torch.zeros((), device=device)
                metrics = {}
            else:
                # Transform to absolute coordinate space
                abs_pred_translations, abs_pred_rotations, abs_translations, abs_rotations = (
                    coordinate_transformer.transform_to_absolute(
                        pred_translations,
                        pred_rotations,
                        translations,
                        rotations,
                        bboxes,
                        K=batch["K"],
                        img_wh=batch["img_wh"],
                        diameter=batch["diameter"],
                    )
                )

                # Calculate loss and metrics on absolute coordinates
                loss_translation = translation_criterion(abs_pred_translations, abs_translations, None)
                loss_rotation = rotation_criterion(abs_pred_rotations, abs_rotations)
                total_loss = loss_translation + loss_rotation

                metrics = compute_metrics(
                    abs_pred_translations, abs_translations, abs_pred_rotations, abs_rotations
                )
                if config.pose_metrics is not None:
                    # Against the original BOP pose (R_m2c, t_m2c in mm), as src/bop_evaluate.py
                    config.pose_metrics.update(
                        quaternion_to_rotation_matrix(abs_pred_rotations.float()),
                        abs_pred_translations.float(),
                        batch["R_m2c"].to(device),
                        batch["t_m2c"].to(device),
                        batch["K"].to(device),
                        obj_idx,
                        batch["img_wh"][:, 0],
                    )

            if config.dense:
                mask, xyz, valid = dense_targets_of(batch, device)
                if config.symmetry_criterion is not None and config.symmetry_choice == "xyz":
                    xyz = symmetric_xyz_target_from_map(
                        config.symmetry_criterion, pred_dense, xyz, valid, obj_idx,
                        config.xyz_centre, config.xyz_half,
                    )
                elif config.symmetry_criterion is not None:
                    xyz = symmetric_xyz_target(
                        config.symmetry_criterion, xyz, pred_6d, rotations, obj_idx, batch,
                        config.xyz_centre, config.xyz_half, device,
                    )
                loss_mask, loss_xyz = dense_losses(pred_dense, mask, xyz, valid)
                if not config.regression_head:  # M18.9: the validation loss is the dense loss
                    total_loss = loss_mask + loss_xyz
                predicted = pred_dense[:, :1].float() > 0
                target = mask > 0.5
                dense_sums += torch.stack(
                    [
                        loss_mask.detach(),
                        loss_xyz.detach(),
                        (predicted & target).sum().float(),
                        (predicted | target).sum().float(),
                    ]
                )

            # Accumulate losses
            val_loss.add_(total_loss.detach())
            val_loss_translation.add_(loss_translation.detach())
            val_loss_rotation.add_(loss_rotation.detach())

            # Accumulate metrics
            for key in val_metrics:
                val_metrics[key] += metrics.get(key, 0.0)

            # Update progress and loss display every 10 batches
            progress_tracker.update_losses(total_loss, loss_translation, loss_rotation, batch_idx)

    progress_tracker.close()

    # Calculate final averages
    loss_tensor = torch.stack(
        [
            val_loss * inv_total_batches_tensor,
            val_loss_translation * inv_total_batches_tensor,
            val_loss_rotation * inv_total_batches_tensor,
        ]
    )
    loss_cpu = loss_tensor.cpu()
    val_loss = loss_cpu[0].item()
    val_loss_translation = loss_cpu[1].item()
    val_loss_rotation = loss_cpu[2].item()

    inv_total_batches_scalar = inv_total_batches_tensor.item()
    for key in val_metrics:
        val_metrics[key] *= inv_total_batches_scalar

    if config.pose_metrics is not None:
        val_metrics["bop"] = config.pose_metrics.compute()
    if config.dense:
        mask_loss, xyz_loss, inter, union = dense_sums.tolist()
        val_metrics["dense"] = {
            "mask_loss": mask_loss * inv_total_batches_scalar,
            "xyz_loss": xyz_loss * inv_total_batches_scalar,
            "mask_iou": inter / max(union, 1.0),
        }
        logger.info(
            "Epoch %d dense val: mask BCE %.4f, XYZ L1 %.4f, mask IoU %.4f"
            % (epoch + 1, *val_metrics["dense"].values())
        )

    # Log results
    if writer is not None:
        if "dense" in val_metrics:
            writer.add_scalar("Loss/Validation/Mask", val_metrics["dense"]["mask_loss"], epoch)
            writer.add_scalar("Loss/Validation/XYZ", val_metrics["dense"]["xyz_loss"], epoch)
            writer.add_scalar("Dense/Validation/MaskIoU", val_metrics["dense"]["mask_iou"], epoch)
        if "bop" in val_metrics:
            bop = val_metrics["bop"]
            for key in ("AR_MSSD", "AR_MSPD", "score", "ADD@0.1d"):
                writer.add_scalar(f"BOP/Validation/{key}", bop[key], epoch)
            for obj_id, (ar_mssd, ar_mspd) in bop["per_object"].items():
                writer.add_scalar(f"BOP/Validation/AR_MSSD/obj_{obj_id}", ar_mssd, epoch)
                writer.add_scalar(f"BOP/Validation/AR_MSPD/obj_{obj_id}", ar_mspd, epoch)
        writer.add_scalar("Loss/Validation/Total", val_loss, epoch)
        writer.add_scalar("Loss/Validation/Translation", val_loss_translation, epoch)
        writer.add_scalar("Loss/Validation/Rotation", val_loss_rotation, epoch)

    return val_loss, val_loss_translation, val_loss_rotation, val_metrics
