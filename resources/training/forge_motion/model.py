"""Skeleton-agnostic motion transformer: T2 (flow matching generator) and T3 (critic).

Tokens are (frame, joint) pairs. Each block applies spatial attention across joints with a
learned bias per graph hop distance (topology awareness, as in UniMate's graph-aware attention),
then temporal attention across frames with rotary positions, then an MLP; all three are modulated
by adaLN-zero from the conditioning vector (flow time and text for T2). Joint identity comes from
CLIP embeddings of the joint names plus rest geometry, spectral features and Behaviour Sheet
flags, so the same weights run on any skeleton.

``v2=True`` is the T2 v2 of ``docs/plan.md`` ("T2 v2 design for M4"); every v1 name, shape and checkpoint is unchanged
when it is off. v2 adds, per block, cross-attention from the tokens to CLIP's 77 token states (a learned null token
stands in when the text is dropped), RMSNorm, QK-norm and a SwiGLU MLP; a learned family token and a loop flag in
the conditioning; and a known-frame input (clamped values and a mask), so a window can continue given frames or close
into a loop.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .families import FAMILIES, PROP_CATEGORIES, PROP_HANDS, family_index  # noqa: F401  (family_index is re-exported)
from .features import CHANNELS, SKELETON_CHANNELS

TEXT_DIM = 512
TEXT_TOKENS = 77                  # CLIP ViT-B/32 context length; the token states have TEXT_DIM channels
MAX_HOPS = 16


_ROTARY: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _rotary_tables(length: int, half: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin for each position and frequency, made once per shape (they were rebuilt on every call)."""
    key = (length, half, str(device), dtype)
    if key not in _ROTARY:
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / half)
        angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * freqs[None]
        _ROTARY[key] = angles.cos().to(dtype), angles.sin().to(dtype)
    return _ROTARY[key]


def rotary(x: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding along dim -2 (sequence) of (..., L, D)."""
    length, dim = x.shape[-2], x.shape[-1]
    half = dim // 2
    cos, sin = _rotary_tables(length, half, x.device, x.dtype)
    a, b = x[..., :half], x[..., half:2 * half]
    rotated = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    return torch.cat([rotated, x[..., 2 * half:]], dim=-1) if dim % 2 else rotated


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None].float() * 1000.0 * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


class RMSNorm(nn.Module):
    """Root-mean-square norm; ``affine=False`` leaves the scale to adaLN."""

    def __init__(self, dim: int, *, affine: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # PyTorch's fused norm (one kernel, float accumulation) in place of seven passes over the tensor; the same
        # parameters, so checkpoints load unchanged (performance pass, 10 December).
        y = F.rms_norm(x, (x.shape[-1],), eps=self.eps).to(x.dtype)
        return y if self.weight is None else y * self.weight.to(x.dtype)


class SwiGLU(nn.Module):
    """Gated MLP with the parameter count of a 4x GELU MLP (hidden = 8/3 of the width)."""

    def __init__(self, dim: int):
        super().__init__()
        hidden = (dim * 8 // 3 + 7) // 8 * 8
        self.gate_up = nn.Linear(dim, hidden * 2)
        self.down = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, *, qk_norm: bool = False):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(dim // heads) if qk_norm else None
        self.k_norm = RMSNorm(dim // heads) if qk_norm else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, *, rope: bool = False) -> torch.Tensor:
        *batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(*batch, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.unbind(dim=-3)
        q, k, v = (t.transpose(-2, -3) for t in (q, k, v))               # (..., H, L, Dh)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope:
            q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(-2, -3).reshape(*batch, length, dim))


class CrossAttention(nn.Module):
    """Every (frame, joint) token reads the prompt's tokens. ``keep`` (B, L) marks real tokens; a null token (always
    kept) means a fully dropped prompt never leaves a row with nothing to attend to."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.out = nn.Linear(dim, dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)

    def forward(self, x: torch.Tensor, text: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        b, frames, joints, dim = x.shape
        tokens = x.reshape(b, frames * joints, dim)
        q = self.q(tokens).reshape(b, -1, self.heads, dim // self.heads).transpose(1, 2)
        k, v = (t.reshape(b, -1, self.heads, dim // self.heads).transpose(1, 2) for t in self.kv(text).chunk(2, dim=-1))
        q, k = self.q_norm(q), self.k_norm(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :].bool())
        return self.out(y.transpose(1, 2).reshape(b, frames * joints, dim)).reshape(b, frames, joints, dim)


class BlockV2(nn.Module):
    """Spatial and temporal attention (QK-norm), cross-attention to the prompt tokens, SwiGLU; RMSNorm throughout and
    all four sub-layers modulated by adaLN-zero."""

    def __init__(self, dim: int, heads: int, cond_dim: int):
        super().__init__()
        self.norms = nn.ModuleList([RMSNorm(dim, affine=False) for _ in range(4)])
        self.spatial = Attention(dim, heads, qk_norm=True)
        self.temporal = Attention(dim, heads, qk_norm=True)
        self.cross = CrossAttention(dim, heads)
        self.mlp = SwiGLU(dim)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 12))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, cond, spatial_mask, temporal_mask, text, text_keep):
        # Scale-and-shift and the gated residuals each as one fused kernel (torch.addcmul), not two or three passes.
        shift = self.modulation(cond)[:, None, None, :].chunk(12, dim=-1)
        h = torch.addcmul(shift[0], self.norms[0](x), 1 + shift[1])
        x = torch.addcmul(x, shift[2], self.spatial(h, spatial_mask))
        h = torch.addcmul(shift[3], self.norms[1](x), 1 + shift[4])
        x = torch.addcmul(x, shift[5], self.temporal(h.transpose(1, 2), temporal_mask, rope=True).transpose(1, 2))
        h = torch.addcmul(shift[6], self.norms[2](x), 1 + shift[7])
        x = torch.addcmul(x, shift[8], self.cross(h, text, text_keep))
        h = torch.addcmul(shift[9], self.norms[3](x), 1 + shift[10])
        return torch.addcmul(x, shift[11], self.mlp(h))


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
    def __init__(self, dim: int = 384, heads: int = 6, depth: int = 8, *, out_channels: int = CHANNELS, use_text: bool = True,
                 v2: bool = False, paired_props: bool = False, styles: int = 0, actions: int = 0):
        super().__init__()
        if paired_props and not v2:
            raise ValueError("Paired prop conditioning requires T2 v2")
        self.dim, self.heads, self.use_text, self.v2 = dim, heads, use_text, v2
        # v2 also sees the known frames: their clamped values and a 0/1 flag per frame.
        self.input = nn.Linear(CHANNELS * 2 + 1 if v2 else CHANNELS, dim)
        self.skeleton = nn.Sequential(nn.Linear(SKELETON_CHANNELS + TEXT_DIM, dim), nn.GELU(), nn.Linear(dim, dim))
        cond_dim = dim
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.text = nn.Sequential(nn.Linear(TEXT_DIM, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.null_text = nn.Parameter(torch.zeros(dim))
        self.hop_bias = nn.Embedding(MAX_HOPS + 2, heads)
        if v2:
            self.family = nn.Embedding(len(FAMILIES), dim)               # added to the conditioning
            nn.init.normal_(self.family.weight, std=0.02)
            self.loop_flag = nn.Parameter(torch.zeros(dim))              # added to the conditioning on loop windows
            self.token_proj = nn.Sequential(nn.LayerNorm(TEXT_DIM), nn.Linear(TEXT_DIM, dim))
            self.null_token = nn.Parameter(torch.zeros(dim))             # first prompt token; always attendable
            # Held items (plan "Characters from words"): each item's kind and hand, summed into the conditioning;
            # index 0 is no item and adds nothing.
            self.prop_category = nn.Embedding(len(PROP_CATEGORIES), dim, padding_idx=0)
            self.prop_hand = nn.Embedding(len(PROP_HANDS), dim, padding_idx=0)
            for table in (self.prop_category, self.prop_hand):
                nn.init.normal_(table.weight, std=0.02)
                with torch.no_grad():
                    table.weight[0].zero_()
        self.blocks = nn.ModuleList([(BlockV2 if v2 else Block)(dim, heads, cond_dim) for _ in range(depth)])
        self.final_norm = RMSNorm(dim, affine=False) if v2 else nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 2))
        self.output = nn.Linear(dim, out_channels)
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        # The style input (plan R2, 11 December; ``styles.py``): index 0 is no style and adds nothing. Built last and
        # only when asked, so a model without it keeps its layers and random stream.
        self.style = None
        if styles:
            with torch.random.fork_rng(devices=[]):
                self.style = nn.Embedding(styles, dim, padding_idx=0)
                nn.init.normal_(self.style.weight, std=0.02)
                with torch.no_grad():
                    self.style.weight[0].zero_()
        # The action input (``actions.py``): index 0 is no action. It starts at zero: tuned from a model without it, nothing changes at
        # first. The critic's ``actions`` are outputs; these are an input.
        self.action = None
        if actions:
            self.action = nn.Embedding(actions, dim, padding_idx=0, _weight=torch.zeros(actions, dim))
        self.prop_pair = None
        if paired_props:
            # Keep the shared layers and random stream identical for matched-seed runs.
            with torch.random.fork_rng(devices=[]):
                self.prop_pair = nn.Embedding(len(PROP_CATEGORIES) * len(PROP_HANDS), dim, padding_idx=0)
                nn.init.normal_(self.prop_pair.weight, std=0.02)
                with torch.no_grad():
                    self.prop_pair.weight[0].zero_()

    def masks(self, graph: torch.Tensor, joint_mask: torch.Tensor, frame_mask: torch.Tensor, frames: int, dtype):
        hops = graph.clamp(max=MAX_HOPS + 1)
        bias = self.hop_bias(hops).permute(0, 3, 1, 2).to(dtype)          # (B, H, J, J)
        key_pad = (1.0 - joint_mask)[:, None, None, :].to(dtype) * -1e4
        spatial = (bias + key_pad)[:, None]                                # (B, 1, H, J, J) over frames
        if frame_mask is None:
            # Every window is full (``data.trim``): no mask, so temporal attention takes PyTorch's flash kernel instead of
            # the masked one. A mask of zeros gives the same numbers and costs more (performance pass, 15 December).
            return spatial, None
        temporal = ((1.0 - frame_mask)[:, None, None, None, :].to(dtype) * -1e4)  # (B, 1, 1, 1, T) over joints, heads
        return spatial, temporal

    def forward(self, x, t, *, skeleton, names, graph, joint_mask, frame_mask, text=None, has_text=None,
                text_tokens=None, text_token_mask=None, family=None, loop=None, known=None, known_x=None,
                prop_category=None, prop_hand=None, style=None, action=None):
        """v1 uses ``text``; v2 also uses ``text_tokens`` (B, L, 512) with ``text_token_mask`` (B, L), ``family`` (B,)
        indices, ``loop`` (B,) flags, ``known`` (B, T) with ``known_x`` (B, T, J, 12), the clamped frames, and the held
        items as ``prop_category`` and ``prop_hand`` (B, MAX_PROPS) indices (0: none)."""
        b, frames, joints, _ = x.shape
        joint_feat = self.skeleton(torch.cat([skeleton, names], dim=-1))  # (B, J, D)
        if self.v2:
            known = torch.zeros(b, frames, device=x.device, dtype=x.dtype) if known is None else known.to(x.dtype)
            known_x = torch.zeros_like(x) if known_x is None else known_x.to(x.dtype)
            x = torch.cat([x, known_x * known[:, :, None, None], known[:, :, None, None].expand(-1, -1, joints, 1)], dim=-1)
        h = self.input(x) + joint_feat[:, None]
        cond = self.time(timestep_embedding(t, self.dim))
        if self.use_text and text is not None:
            text_feat = self.text(text)
            gate = has_text[:, None] if has_text is not None else 1.0
            cond = cond + gate * text_feat + (1 - gate) * self.null_text[None]
        spatial, temporal = self.masks(graph, joint_mask, frame_mask, frames, h.dtype)
        if not self.v2:
            for block in self.blocks:
                h = block(h, cond, spatial, temporal)
        else:
            if family is not None:
                cond = cond + self.family(family)
            if style is not None and self.style is not None:
                cond = cond + self.style(style).to(cond.dtype)
            if action is not None and self.action is not None:
                cond = cond + self.action(action).to(cond.dtype)
            if loop is not None:
                cond = cond + loop[:, None].to(cond.dtype) * self.loop_flag[None]
            if prop_category is not None:
                items = self.prop_category(prop_category) + self.prop_hand(prop_hand)
                if self.prop_pair is not None:
                    pair = (prop_category * len(PROP_HANDS) + prop_hand).masked_fill(prop_category == 0, 0)
                    items = items + self.prop_pair(pair)
                cond = cond + items.sum(dim=1).to(cond.dtype)
            tokens, keep = self._prompt_tokens(b, h.device, text_tokens, text_token_mask, has_text)
            for block in self.blocks:
                h = block(h, cond, spatial, temporal, tokens, keep)
        shift, scale = self.final_mod(cond)[:, None, None, :].chunk(2, dim=-1)
        return self.output(self.final_norm(h) * (1 + scale) + shift)

    def _prompt_tokens(self, b: int, device, text_tokens, text_token_mask, has_text):
        """(B, 1 + L, D) keys for cross-attention and which of them may be read."""
        null = self.null_token[None, None].expand(b, 1, -1)
        always = torch.ones(b, 1, dtype=torch.bool, device=device)
        if text_tokens is None:
            return null, always
        tokens = torch.cat([null, self.token_proj(text_tokens.to(null.dtype))], dim=1)
        keep = text_token_mask.bool()
        if has_text is not None:
            keep = keep & (has_text[:, None] > 0)                          # a dropped prompt leaves only the null token
        return tokens, torch.cat([always, keep], dim=1)


class FlowT2(nn.Module):
    """Rectified-flow generator: predicts the velocity from noise to data, or (``predicts="clean"``) the clean motion
    itself, from which the velocity follows as (clean - x_t) / (1 - t). A velocity target lives in the whole feature space,
    so its small errors show as shake; the clean motion lives where real motion does (interim check, 21 December).

    With ``v2=True`` a batch may also carry ``text_tokens``/``text_token_mask``, ``family``, ``loop`` and ``known``
    (see ``MotionTransformer.forward``). In training the known frames are the clean data: clamped in the noisy input and
    left out of the flow loss, so the model learns to fill the rest; ``loop_loss_weight`` adds the loop seam loss.
    """

    V2_INPUTS = ("text_tokens", "text_token_mask", "family", "loop", "prop_category", "prop_hand", "style", "action")
    PREDICTS = ("velocity", "clean")
    EARLY = 0.2                 # until here the right sentence lowers the error by 28 to 109%, after half way by 3 to 6% (21 December)
    CLEAN_FLOOR = 0.05          # in training the clean estimate's error is divided by no less than this much of 1 - t

    def __init__(self, predicts: str = "velocity", **kwargs):
        super().__init__()
        if predicts not in self.PREDICTS:
            raise ValueError(f"predicts must be one of {self.PREDICTS}")
        self.predicts = predicts
        self.net = MotionTransformer(**kwargs)

    def velocity(self, output: torch.Tensor, xt: torch.Tensor, t: torch.Tensor, floor: float) -> torch.Tensor:
        """The flow's velocity from the network's output at ``xt``: the output itself, or for a clean-motion model the
        way from ``xt`` to the predicted clean motion, over the time left (no less than ``floor``)."""
        if self.predicts == "velocity":
            return output
        return (output - xt) / (1 - t).clamp(min=floor)[:, None, None, None]

    def _v2_inputs(self, batch: dict) -> dict:
        return {k: batch[k] for k in self.V2_INPUTS if k in batch} if self.net.v2 else {}

    def loss(self, batch: dict, *, root_loss_weight: float = 0.0, uniform_timestep_fraction: float = 0.0,
             loop_loss_weight: float = 0.0, contact_loss_weight: float = 0.0, time_mean: float = 0.0,
             time_sd: float = 1.0, acceleration_loss_weight: float = 0.0) -> torch.Tensor:
        """The flow loss on the velocity, whichever of the two the network predicts. ``time_mean`` and ``time_sd``
        place the bell curve the flow's time is drawn from (0 is noise, 1 is data; below zero leans toward noise)."""
        x1 = batch["x"]
        x0 = torch.randn_like(x1)
        uniform = torch.rand(x1.shape[0], device=x1.device)
        t = torch.sigmoid(time_mean + time_sd * torch.randn_like(uniform))
        if uniform_timestep_fraction:
            # Give sampling's noise endpoint coverage alongside logit-normal draws.
            t = torch.where(uniform < uniform_timestep_fraction, uniform / uniform_timestep_fraction, t)
        xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
        target = x1 - x0
        known = batch.get("known") if self.net.v2 else None                  # (B, T), 1 = a frame the caller gives
        extra = self._v2_inputs(batch)
        frame_mask = batch["frame_mask"]
        weight = (batch["joint_mask"][:, None, :, None] * frame_mask[:, :, None, None])
        if known is not None:
            xt = torch.where(known[:, :, None, None] > 0, x1, xt)
            extra.update(known=known, known_x=x1)
            weight = weight * (1 - known)[:, :, None, None]
        output = self.net(xt, t, skeleton=batch["skeleton"], names=batch["names"], graph=batch["graph"],
                          joint_mask=batch["joint_mask"], frame_mask=None if batch.get("whole") else frame_mask,
                          text=batch["text"], has_text=batch["has_text"], **extra)
        if self.predicts == "clean":
            # The velocity's error, (clean - x1) / (1 - t), with the time left held off zero in both terms alike: the
            # best output is then the clean motion at every t. ``prediction`` serves the terms on the clean estimate.
            left = (1 - t).clamp(min=self.CLEAN_FLOOR)[:, None, None, None]
            error = ((output - x1) / left).square()
            prediction, estimate = self.velocity(output, xt, t, 1e-4), output
        else:
            prediction = output
            error = (prediction - target).square()
            estimate = xt + (1 - t)[:, None, None, None] * prediction
        loss = (error * weight).sum() / (weight.sum() * x1.shape[-1]).clamp(min=1)
        if root_loss_weight:
            # Depth is zero at the root, which need not be the first serialized joint.
            root = batch["skeleton"][..., 6] == 0
            root_weight = weight * root[:, None, :, None]
            travel_error = (error[..., 6:9] * root_weight).sum() / (3 * root_weight.sum()).clamp(min=1)
            loss = loss + root_loss_weight * travel_error
        if loop_loss_weight and self.net.v2 and "loop" in batch:
            loss = loss + loop_loss_weight * self.loop_loss(batch, xt, t, prediction, known)
        if contact_loss_weight and "contact" in batch:
            loss = loss + contact_loss_weight * self.contact_loss(batch, t, error, weight)
        if acceleration_loss_weight:
            loss = loss + acceleration_loss_weight * self.acceleration_loss(x1, estimate, weight)
        return loss

    @staticmethod
    def acceleration_loss(x1: torch.Tensor, estimate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The clean-sample estimate changes from frame to frame as the real motion does: the squared difference of
        their second differences over time, where all three frames count. What a per-frame loss cannot see is shake."""
        second = lambda x: x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]                     # noqa: E731
        three = weight[:, 2:] * weight[:, 1:-1] * weight[:, :-2]
        gap = (second(estimate) - second(x1)).square()
        return (gap * three).sum() / (three.sum() * x1.shape[-1]).clamp(min=1)

    @staticmethod
    def contact_loss(batch: dict, t: torch.Tensor, error: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """A foot on the ground stays put: the clean-sample error, x1 - (xt + (1 - t) v) = (1 - t)(v - v_hat), of the
        position and velocity channels of feet and paws on the frames the real motion has them in contact. Generated
        walks slid their feet at 1.5 body heights a second (M4 results, 10 December)."""
        channels = torch.zeros(error.shape[-1], device=error.device, dtype=error.dtype)
        channels[6:12] = 1
        contact = batch["contact"][..., None] * weight * channels                # (B, T, J, C)
        scale = (1 - t).square()[:, None, None, None]
        return (error * scale * contact).sum() / contact.sum().clamp(min=1)

    @staticmethod
    def loop_loss(batch: dict, xt: torch.Tensor, t: torch.Tensor, prediction: torch.Tensor,
                  known: torch.Tensor | None = None) -> torch.Tensor:
        """The first frame must be what the last frame's motion continues to: x[0] = 2 x[T-1] - x[T-2], on the model's
        own clean-sample estimate, for windows flagged as loops. Rotations and positions only: frame 0's velocity is
        zero by construction, and the root's own position is travel, which a looping walk keeps adding to."""
        estimate = xt + (1 - t)[:, None, None, None] * prediction
        if known is not None:
            estimate = torch.where(known[:, :, None, None] > 0, batch["x"], estimate)
        seam = estimate[:, 0] - (2 * estimate[:, -1] - estimate[:, -2])       # (B, J, C)
        root = (batch["skeleton"][..., 6] == 0)[:, :, None]
        channels = torch.zeros_like(seam)
        channels[..., :6] = 1
        channels[..., 6:9] = (~root).to(seam.dtype)
        whole = batch["frame_mask"].min(dim=1).values                       # a padded window has no seam
        weight = batch["loop"][:, None, None] * whole[:, None, None] * batch["joint_mask"][:, :, None] * channels
        return (seam.square() * weight).sum() / weight.sum().clamp(min=1)

    # How T2 is sampled (22 December, 198 tries on the three bodies like the product's, the exam's noise). 40 even steps guided all
    # the way take 80 passes of the network. The sentence decides the action early, so the early steps are the ones to make small, and
    # guidance changes nothing in the second half: 16 steps that begin three times finer, guided to half way, take 28 passes and 40 J a
    # clip in place of 115, answer 147 tries (40 steps 149 and 150) and land nearly as close to an 80-step answer (0.020 body heights,
    # 40 steps 0.015). 20 even steps answer 132.
    STEPS, SHIFT, GUIDED_UNTIL = 16, 3.0, 0.5

    @torch.no_grad()
    def sample(self, batch: dict, *, steps: int = STEPS, cfg: float = 3.0, generator: torch.Generator | None = None,
               shift: float = SHIFT, guided_until: float = GUIDED_UNTIL,
               keep: torch.Tensor | None = None, keep_values: torch.Tensor | None = None,
               noise: torch.Tensor | None = None, early_cfg: float | None = None) -> torch.Tensor:
        """Euler integration with classifier-free guidance; ``keep`` pins entries (in-betweening, editing).
        ``early_cfg`` is the guidance until ``EARLY`` of the way, where the sentence decides the action; ``cfg`` after it, and none
        from ``guided_until`` on. ``shift`` above 1 makes the early steps finer: the first is about ``shift`` times shorter.

        v2 batches may carry ``known`` (B, T) and ``known_x`` (B, T, J, 12): those frames are held at ``known_x`` through
        the whole flow (continuation; a loop's ends), and the model fills the rest."""
        shape = batch["x"].shape if "x" in batch else (batch["skeleton"].shape[0], batch["frame_mask"].shape[1],
                                                        batch["skeleton"].shape[1], CHANNELS)
        # ``noise``: the starting noise, given (a batch of requests, each with its own seed's noise), else drawn.
        x = noise if noise is not None else torch.randn(shape, device=batch["skeleton"].device, generator=generator)
        ones = torch.ones(shape[0], device=x.device)
        extra = self._v2_inputs(batch)
        pinned = batch["known"][:, :, None, None] > 0 if self.net.v2 and "known" in batch else None
        if pinned is not None:
            extra.update(known=batch["known"], known_x=batch["known_x"])
            x = torch.where(pinned, batch["known_x"], x)
        frame_mask = None if bool(batch["frame_mask"].min() >= 1.0) else batch["frame_mask"]     # full windows need no mask
        even = [k / steps for k in range(steps + 1)]
        times = [u / (u + shift * (1.0 - u)) for u in even]
        for k in range(steps):
            now = times[k]
            t = torch.full((shape[0],), now, device=x.device)
            scale = 1.0 if now >= guided_until else early_cfg if early_cfg is not None and now < self.EARLY else cfg
            kwargs = dict(skeleton=batch["skeleton"], names=batch["names"], graph=batch["graph"],
                          joint_mask=batch["joint_mask"], frame_mask=frame_mask, text=batch["text"], **extra)
            # A clean-motion model's last step lands on its own clean estimate (1 - t is never 0 here).
            conditional = self.velocity(self.net(x, t, has_text=ones, **kwargs), x, t, 1e-4)
            if scale != 1.0:
                if "style" in kwargs:                    # guidance moves away from no prompt and no style
                    kwargs = {**kwargs, "style": torch.zeros_like(kwargs["style"])}
                if "action" in kwargs:                   # and from no action
                    kwargs = {**kwargs, "action": torch.zeros_like(kwargs["action"])}
                unconditional = self.velocity(self.net(x, t, has_text=0 * ones, **kwargs), x, t, 1e-4)
                velocity = unconditional + scale * (conditional - unconditional)
            else:
                velocity = conditional
            x = x + velocity * (times[k + 1] - now)
            if pinned is not None:
                x = torch.where(pinned, batch["known_x"], x)
            if keep is not None:
                tt = times[k + 1]
                noise = torch.randn_like(x)
                x = torch.where(keep, (1 - tt) * noise + tt * keep_values, x)
        return x


class Critic(nn.Module):
    """T3: per-frame, per-joint plausibility logits and a clip logit (bad = positive)."""

    def __init__(self, dim: int = 256, heads: int = 4, depth: int = 4, use_text: bool = False,
                 two_outputs: bool = False, actions: int = 0):
        super().__init__()
        # ``use_text`` (T3 v2, plan R6): the caption's pooled embedding conditions the critic, so a clip that does not
        # do what its caption says scores as bad.
        # ``two_outputs`` (plan P5.3, 19 December): one output for physical damage and one for a caption the motion does
        # not show. A single output had to call a clean motion bad when its caption was swapped: trained that way it
        # chose 127 of 142 captions and its physical AUROC fell from 0.94 to 0.86.
        # ``actions`` (20 December): one more output for every listed action, read without the caption, so "does the
        # motion show what was asked" is recognition of the motion. The caption output goes through CLIP's sentence
        # vector, and on the generator's own tries its pick passed 51% where a random try passed 53%.
        self.two_outputs, self.actions = two_outputs, actions
        self.first_action = 2 if two_outputs else 1
        self.net = MotionTransformer(dim=dim, heads=heads, depth=depth, out_channels=self.first_action + actions,
                                     use_text=use_text)
        nn.init.normal_(self.net.output.weight, std=1e-3)

    def parts(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Physical logits per frame and joint (B, T, J), the physical clip logit and the caption clip logit. A critic
        with one output gives it for both."""
        return self.outputs(batch)[:3]

    def outputs(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``parts`` and the action logits (B, actions), or None for a critic without them. The action logits mean
        something only for items read without their caption (``has_text`` 0): with it they could read the answer."""
        x = batch["x"]
        t = torch.ones(x.shape[0], device=x.device)
        text = dict(text=batch["text"], has_text=batch["has_text"]) if self.net.use_text else {}
        logits = self.net(x, t, skeleton=batch["skeleton"], names=batch["names"], graph=batch["graph"],
                          joint_mask=batch["joint_mask"], frame_mask=batch["frame_mask"], **text)            # (B, T, J, C)
        weight = batch["joint_mask"][:, None, :] * batch["frame_mask"][:, :, None]

        def pool(values: torch.Tensor) -> torch.Tensor:
            return (values * weight).sum(dim=(1, 2)) / weight.sum(dim=(1, 2)).clamp(min=1)

        named = None
        if self.actions:
            named = ((logits[..., self.first_action:] * weight[..., None]).sum(dim=(1, 2))
                     / weight.sum(dim=(1, 2)).clamp(min=1)[:, None])
        return logits[..., 0], pool(logits[..., 0]), pool(logits[..., self.first_action - 1]), named

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        logits, physical, caption = self.parts(batch)
        if not self.two_outputs:
            return logits, physical
        # Bad when either output says so: the logit of 1 - (1 - p_physical)(1 - p_caption).
        fine = (F.logsigmoid(-physical.float()) + F.logsigmoid(-caption.float())).clamp(max=-1e-6)
        return logits, torch.log(-torch.expm1(fine)) - fine


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
