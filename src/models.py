# This file contains the models used in this project

import warnings

import torch
import torch.nn as nn

from torchvision.models import convnext_base, ConvNeXt_Base_Weights

from src.vit_models import (
    vit_b_16,
    vit_b_32,
    vit_l_16,
    vit_l_32,
    vit_h_14,
    ViT_B_16_Weights,
    ViT_B_32_Weights,
    ViT_L_16_Weights,
    ViT_L_32_Weights,
    ViT_H_14_Weights,
)

# Supported backbone models (ViT and ConvNeXt variants)
SUPPORTED_VIT_MODELS = [
    "vit_b_16",
    "vit_b_16_no_weights",
    "vit_b_16_384",
    "vit_b_16_384_no_weights",
    "vit_b_16_256",
    "vit_b_16_512",
    "vit_b_16_640",
    "vit_b_32",
    "vit_l_16",
    "vit_l_16_512",
    "vit_l_32",
    "vit_h_14",
    "vit_h_14_518",
    "convnext_base",
]

# How a multi-object model knows each sample's object (M4): per-object output heads (option a),
# a per-object class token with one shared head (option b), or both
OBJECT_CONDITIONINGS = ("heads", "token", "both")

# Dictionary mapping model names to their corresponding functions, weights, outputs sizes, and image sizes in format (height, width)
VIT_MODELS = {
    # ViT models
    "vit_b_16": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1, 768, (224, 224)),
    "vit_b_16_no_weights": (vit_b_16, None, 768, (224, 224)),
    "vit_b_16_384": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1, 768, (384, 384)),
    "vit_b_16_384_no_weights": (vit_b_16, None, 768, (384, 384)),
    # M15: the 384 px SWAG E2E weights at a larger input; the position embeddings are resized
    # to the larger patch grid when the weights are loaded (resize_pos_embedding)
    # M19 refiner: the 384 px weights at 256 px (16 x 16 patches), position embeddings resized
    "vit_b_16_256": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1, 768, (256, 256)),
    "vit_b_16_512": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1, 768, (512, 512)),
    "vit_b_16_640": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1, 768, (640, 640)),
    "vit_b_32": (vit_b_32, ViT_B_32_Weights.IMAGENET1K_V1, 768, (224, 224)),
    "vit_l_16": (vit_l_16, ViT_L_16_Weights.IMAGENET1K_SWAG_LINEAR_V1, 1024, (224, 224)),
    "vit_l_16_512": (vit_l_16, ViT_L_16_Weights.IMAGENET1K_SWAG_E2E_V1, 1024, (512, 512)),
    "vit_l_32": (vit_l_32, ViT_L_32_Weights.IMAGENET1K_V1, 1024, (224, 224)),
    "vit_h_14": (vit_h_14, ViT_H_14_Weights.IMAGENET1K_SWAG_LINEAR_V1, 1280, (224, 224)),
    "vit_h_14_518": (vit_h_14, ViT_H_14_Weights.IMAGENET1K_SWAG_E2E_V1, 1280, (518, 518)),
    # ConvNeXt models
    "convnext_base": (convnext_base, ConvNeXt_Base_Weights.IMAGENET1K_V1, 1024, (224, 224)),
}


def resize_pos_embedding(state_dict: dict, grid: int, n_prefix: int = 1) -> dict:
    """Resize a ViT state dict's patch position embeddings to a `grid` x `grid` patch grid (M15).

    The first `n_prefix` entries (class tokens) are kept; the patch embeddings are resized
    bicubically on their 2D grid, as when fine-tuning a ViT at a higher resolution. Unchanged
    when the grid already matches.
    """
    pos = state_dict["encoder.pos_embedding"]  # (1, n_prefix + g * g, D)
    prefix, patches = pos[:, :n_prefix], pos[:, n_prefix:]
    old = int(round(patches.shape[1] ** 0.5))
    if old * old != patches.shape[1]:
        raise ValueError(f"patch position embeddings are not a square grid: {patches.shape[1]}")
    if old == grid:
        return state_dict
    dim = patches.shape[-1]
    patches = patches.reshape(1, old, old, dim).permute(0, 3, 1, 2).float()
    patches = nn.functional.interpolate(
        patches, size=(grid, grid), mode="bicubic", align_corners=False
    )
    patches = patches.permute(0, 2, 3, 1).reshape(1, grid * grid, dim).to(pos.dtype)
    state_dict = dict(state_dict)
    state_dict["encoder.pos_embedding"] = torch.cat([prefix, patches], dim=1)
    return state_dict


class MLPWithProjection(nn.Module):
    """
    MLP with a linear projection layer at the end, with optional normalization and dropout
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: list[int],
        activation_function: nn.Module,
        out_channels: int,
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
        use_residual: bool = True,
    ):
        """
        Initialize the MLP with projection layer

        Args:
            in_channels (int): Number of input channels
            hidden_channels (list): List of hidden layer dimensions
            activation_function (nn.Module): Activation function to use
            out_channels (int): Number of output channels
            use_layer_norm (bool): Whether to use layer normalization after each hidden layer
            dropout_rate (float): Dropout rate (0.0 means no dropout)
            use_residual (bool): Whether to use residual connections
        """
        super().__init__()
        self.use_residual = use_residual

        # Build custom MLP with normalization and dropout support
        layers = []
        prev_dim = in_channels

        for hidden_dim in hidden_channels:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(activation_function())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.projection = nn.Linear(hidden_channels[-1], out_channels)

        # Residual connection projection if dimensions don't match
        if self.use_residual and in_channels != out_channels:
            self.residual_proj = nn.Linear(in_channels, out_channels)
        else:
            self.residual_proj = None

        # Optimized initialization
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass through MLP with optional residual connection.

        Args:
            x: Input tensor of shape (batch_size, in_channels).

        Returns:
            Output tensor of shape (batch_size, out_channels).
        """
        if self.use_residual:
            residual = x

        x = self.mlp(x)
        x = self.projection(x)

        if self.use_residual:
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)
            x = x + residual

        return x

    def _initialize_weights(self) -> None:
        """Initialize weights optimized for pose estimation MLPs."""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                # He initialization for ReLU activations
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Smaller initialization for final projection to improve training stability
        nn.init.normal_(self.projection.weight, mean=0.0, std=0.01)
        if self.projection.bias is not None:
            nn.init.zeros_(self.projection.bias)

        # Identity-like initialization for residual projection
        if self.residual_proj is not None:
            nn.init.kaiming_normal_(
                self.residual_proj.weight, mode="fan_in", nonlinearity="linear"
            )
            if self.residual_proj.bias is not None:
                nn.init.zeros_(self.residual_proj.bias)


class DenseHead(nn.Module):
    """Decoder from the ViT patch tokens to a visible-object mask and object coordinates (M18).

    Tokens (B, g*g, D) -> grid (B, D, g, g) -> 1x1 conv to `hidden` -> bilinear x2 + 3x3 conv ->
    bilinear to `size` + 3x3 conv -> 1x1 conv with 4 channels per output set: channel 0 = mask
    logit, channels 1-3 = normalised XYZ (src/bop_dataset.object_extents). GroupNorm, no batch
    statistics: the batch is small and the objects differ.

    Args:
        in_dim: Token width (the backbone hidden size).
        grid: Patch grid side g (input size / patch size).
        size: Output side in pixels (--dense_size).
        sets: Number of output sets: num_objects with per-object heads, else 1.
        hidden: Decoder width.
    """

    def __init__(self, in_dim: int, grid: int, size: int, sets: int = 1, hidden: int = 256):
        super().__init__()
        self.grid, self.size, self.sets = grid, size, sets
        half = hidden // 2

        def block(cin: int, cout: int, kernel: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel, padding=kernel // 2),
                nn.GroupNorm(16, cout),
                nn.GELU(),
            )

        self.proj = block(in_dim, hidden, 1)
        self.conv1 = block(hidden, half, 3)
        self.conv2 = block(half, half, 3)
        self.out = nn.Conv2d(half, 4 * sets, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, g*g, D) -> (B, 4 * sets, size, size)."""
        b, n, d = tokens.shape
        if n != self.grid * self.grid:
            raise ValueError(f"expected {self.grid}x{self.grid} patch tokens, got {n}")
        x = tokens.transpose(1, 2).reshape(b, d, self.grid, self.grid)
        x = self.proj(x)
        x = self.conv1(nn.functional.interpolate(x, scale_factor=2, mode="bilinear"))
        x = self.conv2(nn.functional.interpolate(x, size=self.size, mode="bilinear"))
        return self.out(x)


class FastPoseViT(nn.Module):
    """
    6D pose estimation model using Vision Transformer or ConvNeXt backbone with MLPs
    """

    def __init__(
        self,
        vit_model: str,
        num_hidden_layers: int,
        hidden_layer_dim: int,
        out_dim_translation: int,
        out_dim_rotation: int,
        vit_weights: str = None,
        merge_outputs: bool = False,
        nb_class_tokens: int = 1,
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
        use_residual: bool = True,
        no_mlp: bool = False,
        num_objects: int = 1,
        object_conditioning: str = "heads",
        dense_heads: bool = False,
        dense_size: int = 64,
        regression_head: bool = True,
    ):
        """
        Model initialization

        Args:
            vit_model (str): Backbone model name (ViT or ConvNeXt variant)
            num_hidden_layers (int): Number of hidden layers in the MLPs
            hidden_layer_dim (int): Dimension of hidden layers in the MLPs
            out_dim_translation (int): Dimension of the output for translation
            out_dim_rotation (int): Dimension of the output for rotation
            vit_weights (str, optional): Path to custom backbone weights. Defaults to None.
            merge_outputs (bool, optional): Whether to merge translation and rotation MLP heads. Defaults to False.
            nb_class_tokens (int, optional): Number of class tokens (ViT only, ignored for ConvNeXt). Defaults to 1.
            use_layer_norm (bool, optional): Whether to use layer normalization in MLPs. Defaults to False.
            dropout_rate (float, optional): Dropout rate for MLPs. Defaults to 0.0.
            use_residual (bool, optional): Whether to use residual connections in MLPs. Defaults to True.
            no_mlp (bool, optional): Whether to skip MLP layers and use direct projection only. Defaults to False.
            num_objects (int, optional): Number of objects with their own output heads (the last
                layers output num_objects times more values, see forward). With 1, the model is
                identical to the single-object one, so existing weights load unchanged. Defaults to 1.
            object_conditioning (str, optional): How the model knows the sample's object when
                num_objects > 1 (see OBJECT_CONDITIONINGS): "heads" = one output head per object
                (option a), "token" = one shared head and a per-object class token (option b),
                "both" = a + b. Defaults to "heads".
            dense_heads (bool, optional): Add the M18 decoder on the patch tokens (mask + object
                coordinates, see DenseHead; ViT only). Its outputs are computed only when forward
                is called with return_dense=True, so the pose output is unchanged. Defaults to False.
            dense_size (int, optional): Side of the dense outputs. Defaults to 64.
        """
        super().__init__()

        if num_objects < 1:
            raise ValueError(f"num_objects must be >= 1, got {num_objects}")
        if object_conditioning not in OBJECT_CONDITIONINGS:
            raise ValueError(
                f"object_conditioning must be one of {OBJECT_CONDITIONINGS}, got {object_conditioning}"
            )
        self.num_objects = num_objects
        self.object_heads = num_objects > 1 and object_conditioning in ("heads", "both")
        self.object_tokens = num_objects > 1 and object_conditioning in ("token", "both")
        self.out_dim_translation = out_dim_translation
        self.out_dim_rotation = out_dim_rotation
        # M18.9: without the regression head the pose comes from the dense outputs only (PnP)
        self.regression_head = regression_head
        if not regression_head and not dense_heads:
            raise ValueError("regression_head=False needs dense_heads=True (the pose is PnP)")
        if self.object_heads:
            # One set of outputs per object; the sample's object is selected in forward
            out_dim_translation *= num_objects
            out_dim_rotation *= num_objects

        if vit_model not in VIT_MODELS:
            raise ValueError(
                f"Unsupported model: {vit_model}. Choose from {list(VIT_MODELS.keys())}"
            )

        # Determine backbone type
        self.backbone_type = "convnext" if vit_model.startswith("convnext") else "vit"

        model_func, default_weights, backbone_output_dim, img_size = VIT_MODELS[vit_model]

        if self.backbone_type == "vit":
            # Multiply output_dim by the number of class tokens for ViT
            backbone_output_dim *= nb_class_tokens

            # Load Vision Transformer
            self.backbone = model_func(
                weights=None,
                nb_class_tokens=nb_class_tokens,
                image_size=img_size[0],
                dropout=dropout_rate,
                attention_dropout=dropout_rate,
            )

            if vit_weights:
                # Load custom weights
                state_dict = torch.load(vit_weights)
                adapted_state_dict = self._adapt_state_dict_for_nb_class_tokens(
                    state_dict, nb_class_tokens
                )
                self.backbone.load_state_dict(adapted_state_dict)
            else:
                # Load default weights if available
                if default_weights is not None:
                    state_dict = default_weights.get_state_dict(progress=True, check_hash=True)
                    # Weights of another input size (M15): resize the patch position embeddings
                    state_dict = resize_pos_embedding(
                        state_dict, img_size[0] // self.backbone.patch_size
                    )
                    adapted_state_dict = self._adapt_state_dict_for_nb_class_tokens(
                        state_dict, nb_class_tokens
                    )
                    self.backbone.load_state_dict(adapted_state_dict)
                else:
                    for name, param in self.backbone.named_parameters():
                        if "weight" in name and param.dim() >= 2:
                            nn.init.xavier_uniform_(param)
                        elif "bias" in name and param.dim() == 1:
                            nn.init.constant_(param, 0)

            # Remove classification head
            self.backbone.heads = nn.Identity()

            if self.object_tokens:
                # Per-object class token = shared class token + this object's embedding. The
                # embeddings start at zero (= the pretrained model) and have the class token's
                # shape per object, so Muon updates each one like the class token.
                hidden_dim = self.backbone.class_token.shape[-1]
                self.object_token = nn.Parameter(torch.zeros(num_objects, 1, hidden_dim))

            self.dense = None
            if dense_heads:
                self.dense = DenseHead(
                    self.backbone.hidden_dim,
                    self.backbone.image_size // self.backbone.patch_size,
                    dense_size,
                    sets=num_objects if self.object_heads else 1,
                )

        else:  # ConvNeXt
            if self.object_tokens:
                raise ValueError("object tokens need a ViT backbone (no class token in ConvNeXt)")
            if dense_heads:
                raise ValueError("dense heads need a ViT backbone (patch tokens)")
            self.dense = None
            if nb_class_tokens > 1:
                warnings.warn(
                    f"nb_class_tokens={nb_class_tokens} is ignored for ConvNeXt backbone "
                    "(only applicable to ViT models)"
                )

            # Load ConvNeXt with pretrained weights
            if vit_weights:
                # Load custom weights
                self.backbone = model_func(weights=None)
                state_dict = torch.load(vit_weights, map_location="cpu", weights_only=True)
                self.backbone.load_state_dict(state_dict)
            else:
                self.backbone = model_func(weights=default_weights)

            # Remove classification head, keep only feature extractor
            self.backbone.classifier = nn.Identity()

            # Global average pooling to convert feature maps to feature vector
            self.gap = nn.AdaptiveAvgPool2d(1)

        # Add translation and rotation heads
        self.merge_outputs = merge_outputs
        self.no_mlp = no_mlp

        if not regression_head:
            self.output = self.translation = self.rotation = None
        elif no_mlp:
            # Direct projection without MLP layers
            if merge_outputs:
                out_dim = out_dim_translation + out_dim_rotation
                self.output = nn.Linear(backbone_output_dim, out_dim)
            else:
                self.translation = nn.Linear(backbone_output_dim, out_dim_translation)
                self.rotation = nn.Linear(backbone_output_dim, out_dim_rotation)
        else:
            # Use MLP with projection layers
            if merge_outputs:
                out_dim = out_dim_translation + out_dim_rotation
                self.output = MLPWithProjection(
                    backbone_output_dim,
                    [hidden_layer_dim] * num_hidden_layers,
                    nn.ReLU,
                    out_dim,
                    use_layer_norm=use_layer_norm,
                    dropout_rate=dropout_rate,
                    use_residual=use_residual,
                )
            else:
                self.translation = MLPWithProjection(
                    backbone_output_dim,
                    [hidden_layer_dim] * num_hidden_layers,
                    nn.ReLU,
                    out_dim_translation,
                    use_layer_norm=use_layer_norm,
                    dropout_rate=dropout_rate,
                    use_residual=use_residual,
                )
                self.rotation = MLPWithProjection(
                    backbone_output_dim,
                    [hidden_layer_dim] * num_hidden_layers,
                    nn.ReLU,
                    out_dim_rotation,
                    use_layer_norm=use_layer_norm,
                    dropout_rate=dropout_rate,
                    use_residual=use_residual,
                )

    def _adapt_state_dict_for_nb_class_tokens(
        self, state_dict: dict, nb_class_tokens: int
    ) -> dict:
        """
        Function to adapt the state dict of a Vision Transformer model to have a different number of class tokens.
        The standard torchvision weights have a single class token, but we can add more. We thus need to handle the case
        where we want to load these torchvision weights into a model with a different number of class tokens.

        Args:
            state_dict (dict): The state dict to adapt
            nb_class_tokens (int): The number of class tokens in the new model

        Returns:
            dict: The adapted state dict
        """
        # Get the original class token
        original_class_token = state_dict["class_token"]  # Shape: [1, 1, hidden_dim]
        hidden_dim = original_class_token.shape[-1]

        if original_class_token.shape[1] != nb_class_tokens:
            # Create new class tokens
            new_class_tokens = torch.zeros(1, nb_class_tokens, hidden_dim)
            # Copy the original token to the first position
            new_class_tokens[:, 0:1, :] = original_class_token
            # Initialize remaining tokens with xavier uniform
            if nb_class_tokens > 1:
                nn.init.xavier_uniform_(new_class_tokens[:, 1:, :])
            state_dict["class_token"] = new_class_tokens

            # Handle position embeddings
            pos_embed = state_dict["encoder.pos_embedding"]  # Shape: [1, N+1, hidden_dim]
            pos_token_embed = pos_embed[:, :1, :]  # Class token position embedding
            pos_img_embed = pos_embed[:, 1:, :]  # Image patches position embeddings

            # Create new position embeddings for additional class tokens
            new_pos_tokens = torch.zeros(1, nb_class_tokens, hidden_dim)
            new_pos_tokens[:, 0:1, :] = pos_token_embed
            # Initialize remaining position embeddings with xavier uniform
            if nb_class_tokens > 1:
                nn.init.xavier_uniform_(new_pos_tokens[:, 1:, :])

            # Concatenate new position embeddings
            new_pos_embed = torch.cat([new_pos_tokens, pos_img_embed], dim=1)
            state_dict["encoder.pos_embedding"] = new_pos_embed

        return state_dict

    def _select_object(self, out: torch.Tensor, obj_idx: torch.Tensor | None) -> torch.Tensor:
        """Keep each sample's own object outputs from the per-object heads.

        Args:
            out (torch.Tensor): Head output (B, num_objects * D)
            obj_idx (torch.Tensor | None): Object index of each sample (B,), in [0, num_objects)

        Returns:
            torch.Tensor: (B, D) if obj_idx is given, else all objects (B, num_objects, D)
        """
        out = out.view(out.shape[0], self.num_objects, -1)
        if obj_idx is None:
            return out
        return out[torch.arange(out.shape[0], device=out.device), obj_idx.to(out.device)]

    def forward(
        self, x: torch.Tensor, obj_idx: torch.Tensor | None = None, return_dense: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the model

        Args:
            x (torch.Tensor): Input image tensor
            obj_idx (torch.Tensor, optional): Object index of each sample (B,). Only used with
                num_objects > 1. Required with object tokens; with per-object heads only, the
                outputs of all objects are returned without it, with an extra object dimension
                (B, num_objects, D).

            return_dense (bool, optional): With dense heads, return (pose output, dense) where
                dense is (B, 4, dense_size, dense_size): channel 0 = mask logit, 1-3 = XYZ. The
                pose output is exactly what it is without this flag.

        Returns:
            torch.Tensor: Output tensor
        """
        if return_dense and self.dense is None:
            raise ValueError("return_dense needs a model built with dense_heads=True")
        if not return_dense and not self.regression_head:
            raise ValueError("a model without the regression head only returns (None, dense)")
        tokens = None
        if self.object_tokens:
            if obj_idx is None:
                raise ValueError("object tokens need obj_idx")
            x = self.backbone(
                x,
                class_token_offset=self.object_token[obj_idx.to(x.device)],
                return_tokens=return_dense,
            )
        elif self.backbone_type == "vit":
            x = self.backbone(x, return_tokens=return_dense)
        else:  # ConvNeXt
            x = self.backbone.features(x)  # [batch, channels, H, W]
            x = self.gap(x)  # [batch, channels, 1, 1]
            x = x.flatten(1)  # [batch, channels]
        if return_dense:
            x, tokens = x  # class-token features, patch tokens

        pose = self._pose_output(x, obj_idx) if self.regression_head else None
        if not return_dense:
            return pose
        dense = self.dense(tokens)
        if self.object_heads:  # keep the sample's own object: (B, num_objects * 4, S, S) -> (B, 4, S, S)
            dense = dense.view(dense.shape[0], self.num_objects, 4, *dense.shape[-2:])
            if obj_idx is not None:
                dense = dense[torch.arange(dense.shape[0], device=dense.device), obj_idx.to(dense.device)]
        return pose, dense

    def _pose_output(self, x: torch.Tensor, obj_idx: torch.Tensor | None):
        """The translation / rotation heads on the class-token features (forward, unchanged)."""
        if not self.object_heads:
            if self.merge_outputs:
                return self.output(x)
            else:
                return self.translation(x), self.rotation(x)

        if self.merge_outputs:
            return self._select_object(self.output(x), obj_idx)
        else:
            return (
                self._select_object(self.translation(x), obj_idx),
                self._select_object(self.rotation(x), obj_idx),
            )

    def load_from_pretrained(self, path: str) -> None:
        """
        Load model weights from a pretrained model

        Args:
            path (str): Path to the pretrained model weights

        Returns:
            None
        """
        state_dict = torch.load(path, map_location="cpu", weights_only=True)

        # Check if loading full FastPoseViT model state dict
        if "backbone.class_token" in state_dict or "backbone.features.0.0.weight" in state_dict:
            self.load_state_dict(state_dict)
        # Legacy support: loading old model with "vit." prefix
        elif "vit.class_token" in state_dict:
            # Rename vit.* keys to backbone.*
            new_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith("vit."):
                    new_key = "backbone." + key[4:]
                    new_state_dict[new_key] = value
                else:
                    new_state_dict[key] = value
            self.load_state_dict(new_state_dict)
        # If loading only backbone state dict (ViT or ConvNeXt)
        else:
            if self.backbone_type == "vit":
                adapted_state_dict = self._adapt_state_dict_for_nb_class_tokens(
                    state_dict, self.backbone.class_token.shape[1]
                )
                self.backbone.load_state_dict(adapted_state_dict)
            else:
                self.backbone.load_state_dict(state_dict)

    def save(self, path: str) -> None:
        """
        Save the model weights

        Args:
            path (str): Path to save the model weights

        Returns:
            None
        """
        torch.save(self.state_dict(), path)
