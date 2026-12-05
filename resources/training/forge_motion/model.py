"""Skeleton-agnostic motion transformer: T2 (flow matching generator) and T3 (critic).

Tokens are (frame, joint) pairs. Each block applies spatial attention across joints with a
learned bias per graph hop distance (topology awareness, as in UniMate's graph-aware attention),
then temporal attention across frames with rotary positions, then an MLP; all three are modulated
by adaLN-zero from the conditioning vector (flow time and text for T2). Joint identity comes from
CLIP embeddings of the joint names plus rest geometry, spectral features and Behaviour Sheet
flags, so the same weights run on any skeleton.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import CHANNELS, SKELETON_CHANNELS

TEXT_DIM = 512
MAX_HOPS = 16


def rotary(x: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding along dim -2 (sequence) of (..., L, D)."""
    length, dim = x.shape[-2], x.shape[-1]
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = torch.arange(length, device=x.device, dtype=torch.float32)[:, None] * freqs[None]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x[..., :half], x[..., half:2 * half]
    rotated = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    return torch.cat([rotated, x[..., 2 * half:]], dim=-1) if dim % 2 else rotated


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None].float() * 1000.0 * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, *, rope: bool = False) -> torch.Tensor:
        *batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(*batch, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.unbind(dim=-3)
        q, k, v = (t.transpose(-2, -3) for t in (q, k, v))               # (..., H, L, Dh)
        if rope:
            q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(-2, -3).reshape(*batch, length, dim))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, cond_dim: int):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6) for _ in range(3)])
        self.spatial = Attention(dim, heads)
        self.temporal = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(approximate="tanh"), nn.Linear(dim * 4, dim))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 9))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, spatial_mask: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, J, D); cond: (B, C)
        shift = self.modulation(cond)[:, None, None, :].chunk(9, dim=-1)
        h = self.norms[0](x) * (1 + shift[1]) + shift[0]
        x = x + shift[2] * self.spatial(h, spatial_mask)
        h = self.norms[1](x) * (1 + shift[4]) + shift[3]
        h = h.transpose(1, 2)                                              # (B, J, T, D)
        x = x + shift[5] * self.temporal(h, temporal_mask, rope=True).transpose(1, 2)
        h = self.norms[2](x) * (1 + shift[7]) + shift[6]
        return x + shift[8] * self.mlp(h)


class MotionTransformer(nn.Module):
    def __init__(self, dim: int = 384, heads: int = 6, depth: int = 8, *, out_channels: int = CHANNELS, use_text: bool = True):
        super().__init__()
        self.dim, self.heads, self.use_text = dim, heads, use_text
        self.input = nn.Linear(CHANNELS, dim)
        self.skeleton = nn.Sequential(nn.Linear(SKELETON_CHANNELS + TEXT_DIM, dim), nn.GELU(), nn.Linear(dim, dim))
        cond_dim = dim
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.text = nn.Sequential(nn.Linear(TEXT_DIM, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.null_text = nn.Parameter(torch.zeros(dim))
        self.hop_bias = nn.Embedding(MAX_HOPS + 2, heads)
        self.blocks = nn.ModuleList([Block(dim, heads, cond_dim) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 2))
        self.output = nn.Linear(dim, out_channels)
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def masks(self, graph: torch.Tensor, joint_mask: torch.Tensor, frame_mask: torch.Tensor, frames: int, dtype):
        hops = graph.clamp(max=MAX_HOPS + 1)
        bias = self.hop_bias(hops).permute(0, 3, 1, 2).to(dtype)          # (B, H, J, J)
        key_pad = (1.0 - joint_mask)[:, None, None, :].to(dtype) * -1e4
        spatial = (bias + key_pad)[:, None]                                # (B, 1, H, J, J) over frames
        temporal = ((1.0 - frame_mask)[:, None, None, None, :].to(dtype) * -1e4)  # (B, 1, 1, 1, T) over joints, heads
        return spatial, temporal

    def forward(self, x, t, *, skeleton, names, graph, joint_mask, frame_mask, text=None, has_text=None):
        b, frames, joints, _ = x.shape
        joint_feat = self.skeleton(torch.cat([skeleton, names], dim=-1))  # (B, J, D)
        h = self.input(x) + joint_feat[:, None]
        cond = self.time(timestep_embedding(t, self.dim))
        if self.use_text and text is not None:
            text_feat = self.text(text)
            gate = has_text[:, None] if has_text is not None else 1.0
            cond = cond + gate * text_feat + (1 - gate) * self.null_text[None]
        spatial, temporal = self.masks(graph, joint_mask, frame_mask, frames, h.dtype)
        for block in self.blocks:
            h = block(h, cond, spatial, temporal)
        shift, scale = self.final_mod(cond)[:, None, None, :].chunk(2, dim=-1)
        return self.output(self.final_norm(h) * (1 + scale) + shift)


class FlowT2(nn.Module):
    """Rectified-flow generator: predicts the velocity from noise to data."""

    def __init__(self, **kwargs):
        super().__init__()
        self.net = MotionTransformer(**kwargs)

    def loss(self, batch: dict, *, root_loss_weight: float = 0.0,
             uniform_timestep_fraction: float = 0.0) -> torch.Tensor:
        x1 = batch["x"]
        x0 = torch.randn_like(x1)
        uniform = torch.rand(x1.shape[0], device=x1.device)
        t = torch.sigmoid(torch.randn_like(uniform))
        if uniform_timestep_fraction:
            # Give sampling's noise endpoint coverage alongside logit-normal draws.
            t = torch.where(uniform < uniform_timestep_fraction, uniform / uniform_timestep_fraction, t)
        xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
        target = x1 - x0
        prediction = self.net(xt, t, skeleton=batch["skeleton"], names=batch["names"], graph=batch["graph"],
                              joint_mask=batch["joint_mask"], frame_mask=batch["frame_mask"], text=batch["text"],
                              has_text=batch["has_text"])
        weight = (batch["joint_mask"][:, None, :, None] * batch["frame_mask"][:, :, None, None])
        error = (prediction - target).square()
        loss = (error * weight).sum() / (weight.sum() * x1.shape[-1]).clamp(min=1)
        if root_loss_weight:
            # Depth is zero at the root, which need not be the first serialized joint.
            root = batch["skeleton"][..., 6] == 0
            root_weight = weight * root[:, None, :, None]
            travel_error = (error[..., 6:9] * root_weight).sum() / (3 * root_weight.sum()).clamp(min=1)
            loss = loss + root_loss_weight * travel_error
        return loss

    @torch.no_grad()
    def sample(self, batch: dict, *, steps: int = 40, cfg: float = 3.0, generator: torch.Generator | None = None,
               keep: torch.Tensor | None = None, keep_values: torch.Tensor | None = None) -> torch.Tensor:
        """Euler integration with classifier-free guidance; ``keep`` pins entries (in-betweening, editing)."""
        shape = batch["x"].shape if "x" in batch else (batch["skeleton"].shape[0], batch["frame_mask"].shape[1],
                                                        batch["skeleton"].shape[1], CHANNELS)
        x = torch.randn(shape, device=batch["skeleton"].device, generator=generator)
        ones = torch.ones(shape[0], device=x.device)
        for k in range(steps):
            t = torch.full((shape[0],), k / steps, device=x.device)
            kwargs = dict(skeleton=batch["skeleton"], names=batch["names"], graph=batch["graph"],
                          joint_mask=batch["joint_mask"], frame_mask=batch["frame_mask"], text=batch["text"])
            conditional = self.net(x, t, has_text=ones, **kwargs)
            if cfg != 1.0:
                unconditional = self.net(x, t, has_text=0 * ones, **kwargs)
                velocity = unconditional + cfg * (conditional - unconditional)
            else:
                velocity = conditional
            x = x + velocity / steps
            if keep is not None:
                tt = (k + 1) / steps
                noise = torch.randn_like(x)
                x = torch.where(keep, (1 - tt) * noise + tt * keep_values, x)
        return x


class Critic(nn.Module):
    """T3: per-frame, per-joint plausibility logits and a clip logit (bad = positive)."""

    def __init__(self, dim: int = 256, heads: int = 4, depth: int = 4):
        super().__init__()
        self.net = MotionTransformer(dim=dim, heads=heads, depth=depth, out_channels=1, use_text=False)
        nn.init.normal_(self.net.output.weight, std=1e-3)

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        x = batch["x"]
        t = torch.ones(x.shape[0], device=x.device)
        logits = self.net(x, t, skeleton=batch["skeleton"], names=batch["names"], graph=batch["graph"],
                          joint_mask=batch["joint_mask"], frame_mask=batch["frame_mask"]).squeeze(-1)  # (B, T, J)
        weight = batch["joint_mask"][:, None, :] * batch["frame_mask"][:, :, None]
        pooled = (logits * weight).sum(dim=(1, 2)) / weight.sum(dim=(1, 2)).clamp(min=1)
        return logits, pooled


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
