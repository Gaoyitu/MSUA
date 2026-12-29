"""Fixed-scale MSUA. Both modes operate on the accumulated VQ latent."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .backbones.var import VAR, Cache, sample_tokens
from .backbones.vqvae import VQVAE
from .protocol import (
    EPSILON,
    FIRST_UPDATE,
    GUIDANCE,
    IMAGE_SIZE,
    NUM_CLASSES,
    PATCHES,
    STEP_SIZE,
    STEPS,
    TOP_K,
    TOP_P,
)


class RN50Surrogate(nn.Module):
    """Apply ImageNet normalization to native 256x256 RGB while preserving latent gradients."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb: Tensor) -> Tensor:
        # Both protocols feed the full decoder output directly into ResNet-50.
        if rgb.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"RN-50 expects {IMAGE_SIZE}x{IMAGE_SIZE} RGB images")
        return self.model((rgb - self.mean) / self.std)


@torch.enable_grad()
def update_latent(
    latent: Tensor,
    label: Tensor,
    vae: VQVAE,
    surrogate: nn.Module,
    *,
    steps: int = STEPS,
    epsilon: float = EPSILON,
    step_size: float = STEP_SIZE,
) -> Tensor:
    """Maximize ground-truth cross entropy within this stage's latent L-infinity box."""
    # Anchor *after* adding the current scale. Earlier scales remain part of it.
    anchor = latent.detach()
    lower, upper = anchor - epsilon, anchor + epsilon
    current = anchor.clone()
    for _ in range(steps):
        current.requires_grad_(True)
        loss = F.cross_entropy(surrogate(vae.decode(current)), label)
        (gradient,) = torch.autograd.grad(loss, current)
        if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
            raise FloatingPointError("non-finite loss or latent gradient")
        # Detach each step, retaining no history across updates or scales.
        with torch.no_grad():
            proposal = current + step_size * gradient.sign()
            current = torch.maximum(torch.minimum(proposal, upper), lower)
    return current.detach()


@torch.no_grad()
def i2i(image: Tensor, label: Tensor, vae: VQVAE, surrogate: nn.Module) -> Tensor:
    """Encode the clean [-1, 1] input once. Retain its tokens at all ten scales."""
    tokens = vae.encode(image)
    latent = image.new_zeros(image.shape[0], 32, PATCHES[-1], PATCHES[-1])
    for stage, indices in enumerate(tokens):
        latent.add_(vae.quantize.contribution(indices, stage))
        if stage >= FIRST_UPDATE:
            latent = update_latent(latent, label, vae, surrogate)
    return vae.decode(latent)


@torch.no_grad()
def l2i(label: Tensor, vae: VQVAE, var: VAR, surrogate: nn.Module, seed: int) -> Tensor:
    """Sample one image from its label. No input image or cached clean tokens."""
    rng = torch.Generator(device=label.device).manual_seed(seed)
    # Row 0 is class-conditioned. Row 1 uses VAR's unconditional class ID.
    condition = var.class_emb(torch.cat((label, torch.full_like(label, NUM_CLASSES))))
    positions = var.lvl_embed(var.lvl_1L) + var.pos_1LC
    tokens = condition.unsqueeze(1) + var.pos_start + positions[:, :1]
    latent = condition.new_zeros(1, 32, PATCHES[-1], PATCHES[-1])
    cache: Cache = {}
    offset = 0
    for stage, side in enumerate(PATCHES):
        offset += side**2
        logits = var(tokens, condition, cache)
        strength = GUIDANCE * stage / (len(PATCHES) - 1)
        guided = (1 + strength) * logits[:1] - strength * logits[1:]
        indices = sample_tokens(guided, rng, TOP_K, TOP_P)
        latent.add_(vae.quantize.contribution(indices, stage))
        if stage >= FIRST_UPDATE:
            latent = update_latent(latent, label, vae, surrogate)
        if stage + 1 < len(PATCHES):
            # Recompute the next input from the UPDATED latent. Reusing the clean
            # downsample here would remove the feedback into subsequent predictions.
            next_side = PATCHES[stage + 1]
            pooled = F.interpolate(latent, size=(next_side, next_side), mode="area")
            features = pooled.flatten(2).transpose(1, 2)
            pos = positions[:, offset : offset + next_side**2]
            tokens = (var.word_embed(features) + pos).repeat(2, 1, 1)
    return vae.decode(latent).clamp(0, 1)
