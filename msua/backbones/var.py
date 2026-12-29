"""VAR-d30 inference adapted from FoundationVision/VAR (MIT, see LICENSE-VAR).

The model uses PyTorch's scaled dot-product attention. The key/value history
belongs to an individual generation, so aborted samples cannot affect later ones.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..protocol import NUM_CLASSES, PATCHES

from typing import Tuple, Dict

KV = Tuple[Tensor, Tensor]
Cache = Dict[int, KV]


def sample_tokens(logits: Tensor, rng: torch.Generator, top_k: int, top_p: float) -> Tensor:
    """Apply VAR's top-k filter, then remove the low-probability tail."""
    if top_k > 0:
        highest = logits.topk(top_k, dim=-1, sorted=False).values
        logits = logits.masked_fill(logits < highest.amin(dim=-1, keepdim=True), -torch.inf)
    if top_p > 0:
        values, order = logits.sort(dim=-1)
        probs = values.softmax(dim=-1)
        # Some PyTorch versions lack a deterministic CUDA cumsum.
        if probs.is_cuda and torch.are_deterministic_algorithms_enabled():
            probs = probs.cpu()
        remove = (probs.cumsum(dim=-1) <= 1 - top_p).to(values.device)
        remove[..., -1] = False
        logits = logits.masked_fill(remove.scatter(-1, order, remove), -torch.inf)
    batch, length, vocab = logits.shape
    probabilities = logits.softmax(dim=-1).view(-1, vocab)
    draws = torch.multinomial(probabilities, 1, replacement=True, generator=rng)
    return draws.view(batch, length)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.mat_qkv = nn.Linear(width, width * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(width))
        self.v_bias = nn.Parameter(torch.zeros(width))
        self.register_buffer("zero_k_bias", torch.zeros(width))
        self.scale_mul_1H11 = nn.Parameter(torch.empty(1, heads, 1, 1))
        self.proj = nn.Linear(width, width)

    def forward(self, x: Tensor, cache: Cache, layer: int) -> Tensor:
        batch, length, width = x.shape
        bias = torch.cat((self.q_bias, self.zero_k_bias, self.v_bias))
        qkv = F.linear(x, self.mat_qkv.weight, bias)
        qkv = qkv.view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Learned per-head scaling replaces the default 1/sqrt(head_dim).
        scale = self.scale_mul_1H11.clamp_max(math.log(100)).exp()
        q = F.normalize(q, dim=-1).mul(scale)
        k = F.normalize(k, dim=-1)
        if layer in cache:
            prev_k, prev_v = cache[layer]
            k = torch.cat((prev_k, k), dim=2)
            v = torch.cat((prev_v, v), dim=2)
        cache[layer] = (k, v)
        output = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        return self.proj(output.transpose(1, 2).reshape(batch, length, width))


class FeedForward(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.attn = Attention(width, heads)
        self.ffn = FeedForward(width)
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x: Tensor, condition: Tensor, cache: Cache, layer: int) -> Tensor:
        # AdaLN supplies two independent sets of gates, scales and shifts.
        params = self.ada_lin(condition).view(x.shape[0], 1, 6, -1)
        g1, g2, s1, s2, b1, b2 = params.unbind(dim=2)
        h = self.norm(x).mul(s1.add(1)).add_(b1)
        x = x + self.attn(h, cache, layer).mul_(g1)
        h = self.norm(x).mul(s2.add(1)).add_(b2)
        return x + self.ffn(h).mul(g2)


class HeadNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        scale, shift = self.ada_lin(condition).view(x.shape[0], 1, 2, -1).unbind(2)
        return self.norm(x).mul(scale.add(1)).add_(shift)


class VAR(nn.Module):
    """Parameter names and persistent buffers follow the public VAR-d30 checkpoint."""

    def __init__(self, depth: int = 30, width: int = 1920, heads: int = 30):
        super().__init__()
        length = sum(side**2 for side in PATCHES)
        self.word_embed = nn.Linear(32, width)
        self.class_emb = nn.Embedding(NUM_CLASSES + 1, width)
        self.lvl_embed = nn.Embedding(len(PATCHES), width)
        self.pos_start = nn.Parameter(torch.empty(1, 1, width))
        self.pos_1LC = nn.Parameter(torch.empty(1, length, width))
        self.register_buffer("lvl_1L", torch.empty(1, length, dtype=torch.long))
        # Stored in the public checkpoint. The inference cache makes the mask unnecessary.
        self.register_buffer("attn_bias_for_masking", torch.empty(1, 1, length, length))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.head_nm = HeadNorm(width)
        self.head = nn.Linear(width, 4096)

    def forward(self, x: Tensor, condition: Tensor, cache: Cache) -> Tensor:
        for layer, block in enumerate(self.blocks):
            x = block(x, condition, cache, layer)
        return self.head(self.head_nm(x.float(), condition)).float()
