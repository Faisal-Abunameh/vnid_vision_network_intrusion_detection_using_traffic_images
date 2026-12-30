"""Structural Stem Adaptation of 1-Channel ResNet-18 for 64x64 grayscale traffic images."""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Traffic1Ch(nn.Module):
    """1-Channel ResNet-18 with structural stem adaptation for 64x64 traffic images.

    Key architectural adaptations over standard ImageNet ResNet-18:
        1. Input stem ``conv1`` replaced with ``Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)``.
           When ImageNet pretrained weights are available, ``conv1.weight`` is initialized by
           averaging the pretrained RGB weights over the channel dimension, center-cropping the
           7x7 kernel to ``[2:5, 2:5]`` (3x3), and rescaling to preserve weight standard deviation.
        2. Stem ``maxpool`` replaced with ``nn.Identity()`` to eliminate destructive early 4x
           downsampling. Spatial resolutions across stages for a ``64x64`` input become:
           ``layer1: 64x64``, ``layer2: 32x32``, ``layer3: 16x16``, ``layer4: 8x8``
           (4x finer Grad-CAM grid per axis than standard ``2x2``).
        3. Classification head ``fc`` replaced with ``Sequential(Dropout(dropout), Linear(512, num_classes))``.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.pretrained_requested = bool(pretrained)
        self.dropout = float(dropout)
        self.pretrained_loaded: bool = False

        if pretrained:
            try:
                backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
                self.pretrained_loaded = True
            except Exception as exc:  # pragma: no cover - offline fallback
                warnings.warn(
                    f"Failed to load pretrained ResNet-18 weights ({exc}); "
                    "falling back to random initialization (weights=None).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                backbone = resnet18(weights=None)
                self.pretrained_loaded = False
        else:
            backbone = resnet18(weights=None)
            self.pretrained_loaded = False

        # Structural stem adaptation: 7x7 stride-2 RGB conv1 -> 3x3 stride-1 1-ch conv1
        old_conv1 = backbone.conv1
        new_conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        if self.pretrained_loaded:
            with torch.no_grad():
                old_w = old_conv1.weight.data  # (64, 3, 7, 7)
                w_gray = old_w.mean(dim=1, keepdim=True)  # (64, 1, 7, 7)
                w_crop = w_gray[:, :, 2:5, 2:5].contiguous()  # (64, 1, 3, 3)
                old_std = old_w.std().clamp_min(1e-8)
                crop_std = w_crop.std().clamp_min(1e-8)
                new_conv1.weight.copy_(w_crop * (old_std / crop_std))

        backbone.conv1 = new_conv1
        # Remove early MaxPool so layer1 receives full 64x64 resolution
        backbone.maxpool = nn.Identity()
        # Regularized classifier head
        backbone.fc = nn.Sequential(
            nn.Dropout(p=self.dropout),
            nn.Linear(512, self.num_classes),
        )
        self.backbone = backbone

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the last residual block in layer4 (8x8 spatial grid for 64x64 input)."""
        return self.backbone.layer4[-1]

    def extract_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass returning multi-scale feature maps, 512-d embedding, and logits.

        Returns:
            Dict with keys ``layer1`` (B,64,64,64), ``layer2`` (B,128,32,32),
            ``layer3`` (B,256,16,16), ``layer4`` (B,512,8,8), ``embedding`` (B,512),
            and ``logits`` (B,num_classes).
        """
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)

        f1 = b.layer1(x)
        f2 = b.layer2(f1)
        f3 = b.layer3(f2)
        f4 = b.layer4(f3)

        pooled = b.avgpool(f4)
        embedding = torch.flatten(pooled, 1)
        logits = b.fc(embedding)
        return {
            "layer1": f1,
            "layer2": f2,
            "layer3": f3,
            "layer4": f4,
            "embedding": embedding,
            "logits": logits,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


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
    Uses the standard convention ``FLOPs = 2 * MACs``.
    """
    total_macs = 0
    handles = []

    def conv_hook(module: nn.Conv2d, _inp, out: torch.Tensor) -> None:
        nonlocal total_macs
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
