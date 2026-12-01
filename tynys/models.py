"""
The neural network used twice in Tynys:
  * as the COUGH DETECTOR  ("is this 0.5 s sound a cough?"), and
  * as the TB COUGH MODEL  ("does this cough sound like pulmonary TB?").
Same architecture, different training data and different weights.

Pipeline inside one model:
    raw audio (8000 samples)
      -> LogMelFrontend          (fixed maths, see frontend.py)
      -> SpecAugment             (random masking, ONLY while training)
      -> BatchNorm               (learned global normalisation of the image)
      -> 4 convolution blocks    (learn local time-frequency patterns)
      -> global average pooling  (one 128-number "fingerprint" of the cough)
      -> dropout + linear layer  (one number: the logit)
The logit is a score on (-inf, +inf); sigmoid(logit) is a probability.
About 98 thousand trainable weights: small enough to run on any phone.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .frontend import LogMelFrontend


class SpecAugment(nn.Module):
    """Hide random frequency bands and time steps during training.

    The network can no longer rely on one narrow detail (for example a hum of
    one specific phone), which makes it more robust. Does nothing in eval mode,
    so it never appears in the exported ONNX model.
    """

    def __init__(self, max_freq=8, max_time=6, n_masks=2):
        super().__init__()
        self.max_freq, self.max_time, self.n_masks = max_freq, max_time, n_masks

    def forward(self, x):
        if not self.training:
            return x
        x = x.clone()
        batch, _, n_mels, n_frames = x.shape
        fill = x.mean(dim=(1, 2, 3))                      # per-example average value
        for b in range(batch):
            for _ in range(self.n_masks):
                f = int(torch.randint(0, self.max_freq + 1, (1,)))
                f0 = int(torch.randint(0, n_mels - f + 1, (1,)))
                x[b, :, f0:f0 + f, :] = fill[b]
                t = int(torch.randint(0, self.max_time + 1, (1,)))
                t0 = int(torch.randint(0, n_frames - t + 1, (1,)))
                x[b, :, :, t0:t0 + t] = fill[b]
        return x


def conv_block(c_in, c_out):
    """3x3 convolution -> batch norm -> ReLU -> 2x2 max pooling."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, ceil_mode=True),
    )


class CoughCNN(nn.Module):
    """Small CNN: log-mel image (B, 1, 64, 51) -> logit (B, 1)."""

    def __init__(self, channels=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        self.input_norm = nn.BatchNorm2d(1)
        blocks, c_in = [], 1
        for c_out in channels:
            blocks.append(conv_block(c_in, c_out))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(c_in, 1)

    def embed(self, image):
        """128-number fingerprint of the sound (useful for analysis/plots)."""
        x = self.features(self.input_norm(image))
        return self.pool(x).flatten(1)

    def forward(self, image):
        return self.head(self.dropout(self.embed(image)))


class TynysNet(nn.Module):
    """Complete model: raw 16 kHz audio clip -> logit. This is what we export."""

    def __init__(self):
        super().__init__()
        self.frontend = LogMelFrontend()
        self.augment = SpecAugment()
        self.cnn = CoughCNN()

    def forward(self, wave):            # wave: (batch, 8000)
        image = self.frontend(wave)
        image = self.augment(image)     # identity in eval mode
        return self.cnn(image)          # (batch, 1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def pick_device() -> torch.device:
    """Use an NVIDIA GPU or Apple-silicon GPU (MPS) when available, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
