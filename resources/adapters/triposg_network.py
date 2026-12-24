"""The two networks of TripoSG 1.5B that make a shape, written for this project (MIT).

`Flow` turns the features of a picture into the latents of a shape, and `Surface` says how far a point is from it.

TripoSG's weights and most of its code are MIT. The file with the blocks of both networks is adapted from HunyuanDiT and
carries the Tencent Hunyuan Community License, whose territory excludes the European Union. This is a second
implementation, so none of TripoSG's network code is loaded. It was written from the paper
(https://arxiv.org/abs/2502.06608), from the names and shapes of the MIT weights, from the MIT file of the autoencoder
and from published building blocks: a U-ViT with skips, attention with normalised queries and keys, and picture features
through cross-attention. The source of the original blocks was not read. They were only run, to compare results.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class Evenly(nn.Module):
    """Scale a vector to unit root mean square, with one weight for each channel."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        size = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(size + 1e-6)).to(self.weight.dtype) * self.weight


class Norm(nn.LayerNorm):
    """Layer normalisation in full precision, also when the weights are not."""

    def forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, source: int | None = None, *, even: bool = True):
        super().__init__()
        self.heads, self.even = heads, even
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(source or width, width, bias=False)
        self.to_v = nn.Linear(source or width, width, bias=False)
        if even:
            self.norm_q, self.norm_k = Evenly(width // heads), Evenly(width // heads)
        elif source:
            self.norm_cross = nn.LayerNorm(source)
        self.to_out = nn.ModuleList([nn.Linear(width, width)])

    def _cut(self, *row):
        return torch.cat(row, dim=-1).unflatten(-1, (self.heads, -1)).transpose(1, 2).chunk(len(row), dim=-1)

    def forward(self, x, source=None):
        if source is not None and not self.even:
            source = self.norm_cross(source)
        # The weights were trained with these layers side by side, and the row of all of them was cut into heads. So one
        # head holds the first channels of the row, the next head the ones after them.
        if source is None:
            q, k, v = self._cut(self.to_q(x), self.to_k(x), self.to_v(x))
        else:
            (q,), (k, v) = self._cut(self.to_q(x)), self._cut(self.to_k(source), self.to_v(source))
        if self.even:
            q, k = self.norm_q(q), self.norm_k(k)
        seen = F.scaled_dot_product_attention(q, k, v)
        return self.to_out[0](seen.transpose(1, 2).flatten(2))


class Rise(nn.Module):
    """The first half of the feed-forward step."""

    def __init__(self, width: int, inner: int):
        super().__init__()
        self.proj = nn.Linear(width, inner)

    def forward(self, x):
        return F.gelu(self.proj(x))


class FeedForward(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        # The names in the weights count a dropout in between.
        self.net = nn.ModuleList([Rise(width, 4 * width), nn.Identity(), nn.Linear(4 * width, width)])

    def forward(self, x):
        for step in self.net:
            x = step(x)
        return x


class Block(nn.Module):
    """Look at itself, look at a source, think. A block leaves out what it has no layers for."""

    def __init__(self, width: int, heads: int, source: int | None = None, *, itself: bool = True, skip: bool = False, even: bool = True):
        super().__init__()
        if skip:
            self.skip_linear, self.skip_norm = nn.Linear(2 * width, width), Norm(width)
        self.itself, self.other = itself, source is not None
        if itself:
            self.norm1, self.attn1 = Norm(width), Attention(width, heads, even=even)
        if source is not None:
            self.norm2, self.attn2 = Norm(width), Attention(width, heads, source, even=even)
        self.norm3, self.ff = Norm(width), FeedForward(width)

    def forward(self, x, source=None, early=None):
        if early is not None:
            x = self.skip_norm(self.skip_linear(torch.cat([early, x], dim=-1)))
        if self.itself:
            x = x + self.attn1(self.norm1(x))
        if self.other:
            x = x + self.attn2(self.norm2(x), source)
        return x + self.ff(self.norm3(x))


class Moment(nn.Module):
    """How far the flow has come, as one more token."""

    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.linear_1, self.linear_2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, moment):
        half = self.width // 2
        speed = torch.exp(-math.log(10000) * torch.arange(half, device=moment.device, dtype=torch.float32) / half)
        angle = moment.float()[:, None] * speed
        wave = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1).to(self.linear_1.weight.dtype)
        return self.linear_2(F.gelu(self.linear_1(wave)))[:, None]


class Flow(nn.Module):
    """Which way the latents have to move at this moment, for a shape that looks like the picture."""

    def __init__(self, in_channels: int, width: int, num_layers: int, num_attention_heads: int, cross_attention_dim: int):
        super().__init__()
        self.channels, self.half = in_channels, num_layers // 2
        self.time_proj, self.proj_in = Moment(width), nn.Linear(in_channels, width)
        self.blocks = nn.ModuleList([
            Block(width, num_attention_heads, cross_attention_dim, skip=i >= num_layers - self.half) for i in range(num_layers)])
        self.norm_out, self.proj_out = Norm(width), nn.Linear(width, in_channels)

    def forward(self, latents, moment, picture):
        x = torch.cat([self.time_proj(moment), self.proj_in(latents)], dim=1)
        early = []
        for i, block in enumerate(self.blocks):
            x = block(x, picture, early.pop() if i >= len(self.blocks) - self.half else None)
            if i < self.half:
                early.append(x)
        return self.proj_out(self.norm_out(x)[:, 1:])


class _Points(nn.Module):
    def __init__(self, waves: int, width: int, heads: int, layers: int):
        super().__init__()
        self.blocks = nn.ModuleList([Block(width, heads, even=False) for _ in range(layers)])
        self.blocks.append(Block(width, heads, width, itself=False, even=False))
        self.proj_query = nn.Linear(3 * (2 * waves + 1), width)
        self.norm_out, self.proj_out = nn.LayerNorm(width), nn.Linear(width, 1)


class Surface(nn.Module):
    """The decoder half of TripoSG's autoencoder: from latents to a field that is negative inside the shape."""

    def __init__(self, latent_channels: int, width_decoder: int, num_attention_heads: int, num_layers_decoder: int, embed_frequency: int):
        super().__init__()
        self.waves = embed_frequency
        self.post_quant = nn.Linear(latent_channels, width_decoder)
        self.decoder = _Points(embed_frequency, width_decoder, num_attention_heads, num_layers_decoder)

    def shape(self, latents):
        """What every question about this shape needs. It has to be worked out once."""
        x = self.post_quant(latents)
        for block in self.decoder.blocks[:-1]:
            x = block(x)
        return x

    def forward(self, points, shape):
        angle = (points[..., None] * 2.0 ** torch.arange(self.waves, device=points.device, dtype=torch.float32)).flatten(-2)
        x = self.decoder.proj_query(torch.cat([points, angle.sin(), angle.cos()], dim=-1).to(shape.dtype))
        return -self.decoder.proj_out(self.decoder.norm_out(self.decoder.blocks[-1](x, shape)))


def load(kind: type[nn.Module], folder: Path, dtype=torch.float16) -> nn.Module:
    """One of these networks with TripoSG's weights, in main memory. Weights it has no place for are not read."""
    import inspect

    from safetensors import safe_open

    settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        network = kind(**{name: settings[name] for name in inspect.signature(kind).parameters})
    with safe_open(folder / "diffusion_pytorch_model.safetensors", "pt") as kept:
        network.load_state_dict({name: kept.get_tensor(name).to(dtype) for name in network.state_dict()}, assign=True)
    return network.eval().requires_grad_(False)
