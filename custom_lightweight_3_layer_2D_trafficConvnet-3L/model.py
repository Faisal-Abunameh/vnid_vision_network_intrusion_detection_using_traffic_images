"""TrafficConvNet-3L: Lightweight 3-layer 2D CNN for grayscale traffic images."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class TrafficConvNet3L(nn.Module):
    """Lightweight 3-layer 2D CNN designed for 1-channel network traffic images.

    Architecture:
        Conv2d(in_channels, 32, 3, padding=1) -> BN -> ReLU -> MaxPool2d(2)
        Conv2d(32, 64, 3, padding=1)          -> BN -> ReLU -> MaxPool2d(2)
        Conv2d(64, 128, 3, padding=1)         -> BN -> ReLU -> AdaptiveAvgPool2d((4, 4))
        Flatten -> Dropout -> Linear(2048, 128) -> ReLU -> Dropout -> Linear(128, num_classes)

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

        # Block 1
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=False)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=False)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 3 (conv3 exposed cleanly for Grad-CAM)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU(inplace=False)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Classifier head
        self.flatten = nn.Flatten()
        self.drop1 = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(128 * 4 * 4, 128)
        self.relu4 = nn.ReLU(inplace=False)
        self.drop2 = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the last convolutional layer for Grad-CAM attribution."""
        return self.conv3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.adaptive_pool(self.relu3(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        x = self.drop1(x)
        x = self.relu4(self.fc1(x))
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
