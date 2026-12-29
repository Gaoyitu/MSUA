"""Inference-only VQ-VAE adapted from FoundationVision/VAR (see LICENSE-VAR)."""
from __future__ import annotations
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..protocol import PATCHES
from .autoencoder import Decoder, Encoder


class Residual(nn.Conv2d):
    """The pretrained residual transform mixes the identity and a 3x3 convolution."""

    def __init__(self, channels: int):
        super().__init__(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return x.mul(0.5) + super().forward(x).mul_(0.5)


class SharedResiduals(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.qresi_ls = nn.ModuleList(Residual(channels) for _ in range(4))
        # Four shared transforms. Preserve the reference nearest-tick selection.
        self.ticks = np.linspace(1 / 3 / 4, 1 - 1 / 3 / 4, 4)

    def forward(self, x: Tensor, stage: int) -> Tensor:
        position = stage / (len(PATCHES) - 1)
        index = int(np.argmin(np.abs(self.ticks - position)))
        return self.qresi_ls[index](x)


class Quantizer(nn.Module):
    def __init__(self, channels: int = 32, vocabulary: int = 4096):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, channels)
        self.quant_resi = SharedResiduals(channels)
        # Kept for strict compatibility with the training checkpoint.
        self.register_buffer("ema_vocab_hit_SV", torch.zeros(len(PATCHES), vocabulary))

    def contribution(self, indices: Tensor, stage: int, *, encoding: bool = False) -> Tensor:
        """Map a grid of tokens to its contribution on the common 16x16 canvas."""
        side = PATCHES[stage]
        # The reference encoder and synthesis paths use different tensor strides.
        # Keep both layouts, since they can select different convolution kernels.
        batch = indices.shape[0]
        if encoding:
            grid = self.embedding(indices.view(batch, side, side)).permute(0, 3, 1, 2)
        else:
            grid = (
                self.embedding(indices)
                .transpose(1, 2)
                .reshape(batch, self.embedding.embedding_dim, side, side)
            )
        if side != PATCHES[-1]:
            grid = F.interpolate(grid, (PATCHES[-1], PATCHES[-1]), mode="bicubic")
        return self.quant_resi(grid.contiguous() if encoding else grid, stage)

    @torch.no_grad()
    def encode(self, features: Tensor) -> list[Tensor]:
        """Quantize the clean residual at every scale before any I2I updates."""
        batch, channels, height, width = features.shape
        if (height, width) != (PATCHES[-1], PATCHES[-1]):
            raise ValueError("expected a 16x16 VQ feature map")
        residual = features.clone()
        codebook = self.embedding.weight
        norms = codebook.square().sum(dim=1)
        tokens = []
        for stage, side in enumerate(PATCHES):
            grid = (
                residual
                if side == width
                else F.interpolate(residual, (side, side), mode="area")
            )
            vectors = grid.permute(0, 2, 3, 1).reshape(-1, channels)
            # Squared L2 distances without constructing a pixels x codes x channels array.
            distances = vectors.square().sum(dim=1, keepdim=True) + norms
            distances.addmm_(vectors, codebook.T, alpha=-2, beta=1)
            indices = distances.argmin(dim=1).reshape(batch, side * side)
            tokens.append(indices)
            if stage + 1 < len(PATCHES):
                residual.sub_(self.contribution(indices, stage, encoding=True))
        return tokens


class VQVAE(nn.Module):
    """256x256 RGB images <-> 32x16x16 latents, using the 4096-entry codebook."""

    def __init__(self):
        super().__init__()
        settings = dict(
            ch=160,
            in_channels=3,
            ch_mult=(1, 1, 2, 2, 4),
            num_res_blocks=2,
            z_channels=32,
            dropout=0.0,
            using_sa=True,
            using_mid_sa=True,
        )
        self.encoder = Encoder(double_z=False, **settings)
        self.decoder = Decoder(**settings)
        self.quantize = Quantizer()
        self.quant_conv = nn.Conv2d(32, 32, 3, padding=1)
        self.post_quant_conv = nn.Conv2d(32, 32, 3, padding=1)

    @torch.no_grad()
    def encode(self, image: Tensor) -> list[Tensor]:
        return self.quantize.encode(self.quant_conv(self.encoder(image)))

    def decode(self, latent: Tensor) -> Tensor:
        """Keep the path to the latent differentiable even though weights are frozen."""
        rgb = self.decoder(self.post_quant_conv(latent)).clamp_(-1, 1)
        return rgb.add(1).mul(0.5)
