"""TrafficConvNet-3L: Lightweight 3-layer 2D CNN (~0.62M GELU) for grayscale traffic images."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class TrafficConvNet3L(nn.Module):
    """Lightweight 3-layer 2D CNN (~0.62M params, GELU) for 1-channel network traffic images.

    Architecture:
        Stage 1: Conv2d(in_channels, 48, 3, padding=1) -> BN(48)  -> GELU -> MaxPool2d(2, 2)
        Stage 2: Conv2d(48, 128, 3, padding=1)         -> BN(128) -> GELU -> MaxPool2d(2, 2)
        Stage 3: Conv2d(128, 256, 3, padding=1)        -> BN(256) -> GELU -> AdaptiveAvgPool2d((2, 2))
        Head:    Flatten(1024) -> Dropout(p) -> Linear(1024, 256) -> GELU -> Dropout(p) -> Linear(256, num_classes)

    The final convolutional layer is exposed directly as ``self.conv3`` for Grad-CAM.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.dropout = dropout

        # Stage 1: (B, in_channels, 64, 64) -> (B, 48, 32, 32)
        self.conv1 = nn.Conv2d(in_channels, 48, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(48)
        self.act1 = nn.GELU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Stage 2: (B, 48, 32, 32) -> (B, 128, 16, 16)
        self.conv2 = nn.Conv2d(48, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.act2 = nn.GELU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Stage 3: (B, 128, 16, 16) -> conv3/act3 (B, 256, 16, 16) -> pooled (B, 256, 2, 2)
        # conv3 is exposed cleanly for Grad-CAM.
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.act3 = nn.GELU()
        self.adaptive_pool = nn.AdaptiveAvgPool2d((2, 2))

        # Classifier head: 1024 -> 256 -> num_classes
        self.flatten = nn.Flatten()
        self.drop1 = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(256 * 2 * 2, 256)
        self.act4 = nn.GELU()
        self.drop2 = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(256, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the last convolutional layer for Grad-CAM attribution."""
        return self.conv3

    def extract_feature_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run a forward pass and return intermediate feature maps, embeddings, and logits.

        Returns:
            Dictionary containing:
                - ``stage1``: output after Stage 1 MaxPool ``(B, 48, H/2, W/2)``
                - ``stage2``: output after Stage 2 MaxPool ``(B, 128, H/4, W/4)``
                - ``stage3``: output after Stage 3 GELU before AdaptiveAvgPool ``(B, 256, H/4, W/4)``
                - ``pooled``: flattened AdaptiveAvgPool output ``(B, 1024)``
                - ``embedding``: penultimate FC + GELU representation ``(B, 256)``
                - ``logits``: final classification logits ``(B, num_classes)``
        """
        stage1 = self.pool1(self.act1(self.bn1(self.conv1(x))))
        stage2 = self.pool2(self.act2(self.bn2(self.conv2(stage1))))
        stage3 = self.act3(self.bn3(self.conv3(stage2)))
        pooled = self.flatten(self.adaptive_pool(stage3))
        embedding = self.act4(self.fc1(self.drop1(pooled)))
        logits = self.fc2(self.drop2(embedding))
        return {
            "stage1": stage1,
            "stage2": stage2,
            "stage3": stage3,
            "pooled": pooled,
            "embedding": embedding,
            "logits": logits,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.act1(self.bn1(self.conv1(x))))
        x = self.pool2(self.act2(self.bn2(self.conv2(x))))
        x = self.adaptive_pool(self.act3(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        x = self.drop1(x)
        x = self.act4(self.fc1(x))
        x = self.drop2(x)
        logits = self.fc2(x)
        return logits


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
    }


def compute_macs_flops(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 1, 64, 64),
) -> Dict[str, float]:
    """Compute exact per-sample MACs and FLOPs via forward hooks.

    Counts Conv2d, Linear, and BatchNorm2d operations for a single forward pass.
    Uses the standard convention ``FLOPs = 2 * MACs`` (1 multiply + 1 add per MAC).
    """
    total_macs = 0
    handles = []

    def conv_hook(module: nn.Conv2d, _inp, out: torch.Tensor) -> None:
        nonlocal total_macs
        # out shape: (B, C_out, H_out, W_out)
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = module.kernel_size
        c_in_per_group = module.in_channels // module.groups
        macs = c_out * h_out * w_out * c_in_per_group * k_h * k_w
        total_macs += int(macs)

    def linear_hook(module: nn.Linear, _inp, _out: torch.Tensor) -> None:
        nonlocal total_macs
        total_macs += int(module.in_features * module.out_features)

    def bn_hook(module: nn.BatchNorm2d, _inp, out: torch.Tensor) -> None:
        nonlocal total_macs
        # Normalization + affine (2 ops per element -> 1 MAC equivalent per element)
        _, c, h, w = out.shape
        total_macs += int(c * h * w)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.BatchNorm2d):
            handles.append(m.register_forward_hook(bn_hook))

    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    try:
        dummy = torch.zeros(input_shape, dtype=torch.float32, device=device)
        with torch.no_grad():
            model(dummy)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    flops = 2 * total_macs
    return {
        "macs": int(total_macs),
        "flops": int(flops),
        "mmacs": round(total_macs / 1e6, 6),
        "mflops": round(flops / 1e6, 6),
    }
