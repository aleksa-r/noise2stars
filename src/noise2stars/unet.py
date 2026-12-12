"""A compact U-Net (PyTorch) used as the denoising network.

Three resolution levels, batch-norm-free (so the network behaves the same on any image
size and brightness), ~470 k parameters with the default width. Two outputs per pixel:

* ``mean`` - the predicted signal, as a residual (input + correction), which makes the
  identity easy to represent and speeds up training;
* ``logvar`` - log of the predicted *uncertainty* of that signal (the spread of plausible
  values given the neighbourhood), used for Bayesian blending at inference time.
"""

from __future__ import annotations

import torch
from torch import nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
    )


class UNet(nn.Module):
    """U-Net with ``depth`` downsampling steps; input height/width must be divisible by
    ``2 ** depth`` (inference code pads automatically)."""

    def __init__(self, channels: int = 1, width: int = 16, depth: int = 3):
        super().__init__()
        self.depth = depth
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        c = channels
        widths = [width * 2**i for i in range(depth + 1)]
        for w in widths[:-1]:
            self.down.append(_block(c, w))
            c = w
        self.bottom = _block(c, widths[-1])
        for w_skip, w_in in zip(reversed(widths[:-1]), reversed(widths[1:]), strict=True):
            self.upconv.append(nn.ConvTranspose2d(w_in, w_skip, 2, stride=2))
            self.up.append(_block(2 * w_skip, w_skip))
        self.head = nn.Conv2d(widths[0], 2 * channels, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mean, logvar)``, each shaped like ``x``."""
        skips = []
        h = x
        for blk in self.down:
            h = blk(h)
            skips.append(h)
            h = self.pool(h)
        h = self.bottom(h)
        for upc, blk, skip in zip(self.upconv, self.up, reversed(skips), strict=True):
            h = blk(torch.cat([upc(h), skip], dim=1))
        out = self.head(h)
        c = x.shape[1]
        return x + out[:, :c], out[:, c:].clamp(-12.0, 12.0)
