"""T2 for people: a sentence to 120 frames of motion on one body (docs/design/useful-models.md, section 2E, step D2).

The skeleton-general model (``model.FlowT2``) sees one token for every joint and frame, and it was taught people by nine hours of
recordings. This one knows a single body, so a frame is one token, and 122 hours of recordings fit into an evening of training. Its
clips go onto a person's own character with ``manifest.retarget_window``, like those of the bodies in a bundle.

A frame is a row of numbers, everything seen from the way the body faces (left on +x, facing -y, metres, 30 frames a second):

    2      travel of the hips, metres a second
    1      height of the hips
    1      turning speed, radians a second
    6 J    the joints' turns in their parents (two columns of the matrix; the hips' own turn without the heading)
    3 J    the joints' places, from the spot on the floor below the hips
    4      contact of left foot, left toe, right foot, right toe

Only the first 4 + 6 J numbers make the clip. The places and contacts are predicted along: they teach the model where hands and
feet are.

    python -m forge_motion.people --checkpoint RUN/ema-060000.pt --cache PREPARED --taught SENTENCES.json --bundle BUNDLE

puts a trained model into a bundle, whose ``Sampler`` then asks it for people."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, matrix_to_quat

FRAMES, FPS, WORDS = 120, 30.0, 28
FEET = ("foot_l", "toe_l", "foot_r", "toe_r")
WEIGHTS, SETTINGS = "people.safetensors", "people.json"


# The body and its frames -----------------------------------------------------------------------------------------------

def turn_matrices(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


class Body:
    """The one skeleton: 23 joints whose rest turns are all zero, parents before children."""

    def __init__(self, spec: ArticulationSpec):
        self.spec = spec
        self.ids = [joint.joint_id for joint in spec.joints]
        self.parts = [joint.semantic for joint in spec.joints]
        self.parents = [self.ids.index(joint.parent_id) if joint.parent_id else -1 for joint in spec.joints]
        self.bones = np.array([joint.translation for joint in spec.joints], np.float32)
        if any(parent >= n for n, parent in enumerate(self.parents)) or self.parents.count(-1) != 1:
            raise ValueError("a body needs one root, and every parent before its children")
        if any(abs(abs(joint.rotation_xyzw[3]) - 1) > 1e-6 for joint in spec.joints):
            raise ValueError("the body's joints must rest without a turn")
        missing = {"thigh_l", "thigh_r", *FEET} - set(self.parts)
        if missing:
            raise ValueError(f"the body has no {', '.join(sorted(missing))}")
        self.channels = 8 + 9 * len(self.ids)

    def places(self, turns: np.ndarray, roots: np.ndarray) -> np.ndarray:
        """(T, J, 4) turns in the parents and (T, 3) offsets of the root -> (T, J, 3) places in the world."""
        local = turn_matrices(turns.astype(np.float32))
        world, at = np.empty_like(local), np.empty((*local.shape[:2], 3), np.float32)
        for n, parent in enumerate(self.parents):
            world[:, n] = local[:, n] if parent < 0 else world[:, parent] @ local[:, n]
            at[:, n] = self.bones[n] + roots if parent < 0 else at[:, parent] + world[:, parent] @ self.bones[n]
        return at

    def frames(self, turns: np.ndarray, roots: np.ndarray) -> np.ndarray:
        """A recording on this body as the model's frames (T, channels)."""
        at = self.places(turns, roots)
        part = {name: n for n, name in enumerate(self.parts) if name}
        across = at[:, part["thigh_l"], :2] - at[:, part["thigh_r"], :2]
        angle = np.unwrap(np.arctan2(across[:, 1], across[:, 0]))
        heading = np.convolve(np.pad(angle, 4, mode="edge"), np.ones(9) / 9, mode="valid")        # the hips sway: over nine frames
        back = _about_z(-heading)
        hips = at[:, 0]
        step = np.diff(hips, axis=0, prepend=2 * hips[:1] - hips[1:2])
        travel = np.einsum("tij,tj->ti", back, step)[:, :2] * FPS
        spin = np.diff(heading, prepend=2 * heading[:1] - heading[1:2]) * FPS
        local = turn_matrices(turns.astype(np.float32))
        local[:, 0] = back @ local[:, 0]
        seen = np.einsum("tij,tkj->tki", back, at - np.pad(hips[:, :2], ((0, 0), (0, 1)))[:, None])
        feet = [part[name] for name in FEET]
        speed = np.linalg.norm(np.diff(at[:, feet], axis=0, prepend=at[:1, feet]), axis=-1) * FPS
        down = (speed < 0.25) & (at[:, feet, 2] < np.array([0.16, 0.06, 0.16, 0.06]))
        rows = len(at)
        return np.concatenate([travel, hips[:, 2:3], spin[:, None], local[..., :2].swapaxes(2, 3).reshape(rows, -1),
                               seen.reshape(rows, -1), down], 1).astype(np.float32)

    def clip(self, frames: np.ndarray, name: str = "people", source: str = "forge-t2-people") -> MotionClip:
        """The model's frames (T, channels) as a clip on this body, from the origin and facing forward."""
        frames = np.asarray(frames, np.float64)
        rows, joints = len(frames), len(self.ids)
        pair = frames[:, 4:4 + 6 * joints].reshape(rows, joints, 2, 3)
        first = pair[:, :, 0] / np.linalg.norm(pair[:, :, 0], axis=-1, keepdims=True)
        second = pair[:, :, 1] - (first * pair[:, :, 1]).sum(-1, keepdims=True) * first
        second /= np.linalg.norm(second, axis=-1, keepdims=True)
        local = np.stack([first, second, np.cross(first, second)], -1)
        heading = np.cumsum(frames[:, 3]) / FPS
        ahead = _about_z(heading - heading[0])
        local[:, 0] = ahead @ local[:, 0]
        travel = np.cumsum(np.einsum("tij,tj->ti", ahead[:, :2, :2], frames[:, :2]) / FPS, 0)
        roots = np.concatenate([travel - travel[0], frames[:, 2:3]], 1) - np.array([0.0, 0.0, self.bones[0][2]])
        return MotionClip(fps=FPS, joint_ids=list(self.ids), rotations=matrix_to_quat(local), root_translation=roots, name=name, source=source)


def _about_z(angle: np.ndarray) -> np.ndarray:
    turn = np.zeros((len(angle), 3, 3))
    turn[:, 0, 0] = turn[:, 1, 1] = np.cos(angle)
    turn[:, 1, 0] = np.sin(angle)
    turn[:, 0, 1] = -turn[:, 1, 0]
    turn[:, 2, 2] = 1
    return turn


# The network -----------------------------------------------------------------------------------------------------------

def _rotate(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        wide = 8 * dim // 3
        self.h = heads
        self.n1, self.n2, self.n3 = (nn.LayerNorm(dim, elementwise_affine=own) for own in (False, True, False))
        self.qkv, self.o1 = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.q, self.kv, self.o2 = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.up, self.down = nn.Linear(dim, 2 * wide), nn.Linear(wide, dim)
        self.shift = nn.Parameter(torch.zeros(6, dim))
        nn.init.zeros_(self.o2.weight)
        nn.init.zeros_(self.o2.bias)

    def forward(self, x, level, text, mask, rotation):
        batch, frames, dim = x.shape

        def split(v):
            return v.view(batch, -1, self.h, dim // self.h).transpose(1, 2)

        a1, b1, g1, a2, b2, g2 = (level + self.shift).unbind(1)
        q, k, v = map(split, self.qkv(self.n1(x) * (1 + b1[:, None]) + a1[:, None]).chunk(3, -1))
        q, k = _rotate(F.normalize(q, dim=-1) * 8, *rotation), _rotate(F.normalize(k, dim=-1), *rotation)
        x = x + g1[:, None] * self.o1(F.scaled_dot_product_attention(q, k, v, scale=1.0).transpose(1, 2).reshape(batch, frames, dim))
        k, v = map(split, self.kv(text).chunk(2, -1))
        said = F.scaled_dot_product_attention(split(self.q(self.n2(x))), k, v, attn_mask=mask[:, None, None])
        x = x + self.o2(said.transpose(1, 2).reshape(batch, frames, dim))
        p, r = self.up(self.n3(x) * (1 + b2[:, None]) + a2[:, None]).chunk(2, -1)
        return x + g2[:, None] * self.down(F.silu(p) * r)


class PeopleNet(nn.Module):
    """A transformer over frames that predicts the clean clip. The words come in as CLIP's state for each token, with the token's
    number in the model's own table as the last value (0: not in the table)."""

    def __init__(self, channels: int, dim: int = 512, depth: int = 12, heads: int = 8, words: int = 512, longest: int = 400):
        super().__init__()
        self.d = dim
        self.inp, self.place = nn.Linear(channels, dim), nn.Parameter(torch.randn(1, longest, dim) * .02)
        self.text, self.own = nn.Linear(words, dim), nn.Embedding(2048, dim)
        nn.init.normal_(self.own.weight, std=.5)
        self.register_buffer("wmean", torch.zeros(words))
        self.register_buffer("wstd", torch.ones(words))
        self.pool, self.none = nn.Linear(dim, dim), nn.Parameter(torch.randn(1, 1, dim) * .02)
        self.time = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.last, self.lm, self.out = nn.LayerNorm(dim, elementwise_affine=False), nn.Linear(dim, 2 * dim), nn.Linear(dim, channels)
        size = dim // heads
        angle = torch.arange(longest)[:, None] / 10000 ** (torch.arange(0, size, 2) / size)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        for layer in (self.mod[1], self.lm, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t, words, mask, drop=None):
        batch, frames, _ = x.shape
        own = self.own(words[..., -1].long())
        if self.training:                                   # now and then CLIP's states alone, so that a word outside the table still says something
            own = own * (torch.rand(batch, 1, 1, device=x.device) > .15)
        text = self.text((words[..., :-1] - self.wmean) / self.wstd) + own            # raw, a few huge numbers of CLIP's hide the rest
        if drop is not None:
            text = torch.where(drop[:, None, None], self.none.expand_as(text), text)
            mask = mask | drop[:, None]
        rate = torch.exp(-math.log(10000) * torch.arange(128, device=x.device) / 128)
        angle = t[:, None] * 1000 * rate
        pooled = (text * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        c = self.time(torch.cat([angle.cos(), angle.sin()], -1)) + self.pool(pooled)
        level = self.mod(c).view(batch, 6, self.d)
        h, rotation = self.inp(x) + self.place[:, :frames], (self.cos[:frames], self.sin[:frames])
        for block in self.blocks:
            h = block(h, level, text, mask, rotation)
        a, b = self.lm(F.silu(c)).chunk(2, -1)
        return self.out(self.last(h) * (1 + b[:, None]) + a[:, None])


def levels(count: int, device="cpu") -> torch.Tensor:
    """How much of the clip shows through the noise (0: nothing) in each training sample.

    The frames of a clip repeat one another, so its course (down or up, left or right) is settled below 0.1. The usual draw puts 2% of
    the samples there: the start noise decided whether a person sat down or stood up, whatever the sentence said (25 December: 36 of
    56 tries as asked; 48 with this draw, everything else the same)."""
    low = torch.sigmoid(torch.randn(count, device=device) * 1.2 - 2.2)
    high = torch.sigmoid(torch.randn(count, device=device) - .2)
    return torch.where(torch.rand(count, device=device) < .55, low, high)


def importance(t: torch.Tensor) -> torch.Tensor:
    """The weight of a training sample at level ``t``: the error in the direction of flow, with a floor under the early levels."""
    return (1 / (1 - t).clamp(min=.1) ** 2).clamp(max=25) / 4 + .5 * (1 - t) ** 4


@torch.no_grad()
def sample(net: PeopleNet, words, mask, seeds, *, frames: int = FRAMES, steps: int = 24, cfg: float = 2.0, early: float = 0.2) -> torch.Tensor:
    """Clips for the words, in the net's own units. The first steps are the smallest. ``cfg``, how hard the words pull, holds between
    ``early`` and 0.85: before that it doubles every turn."""
    device, channels = words.device, net.inp.in_features
    x = torch.stack([torch.randn(frames, channels, generator=torch.Generator().manual_seed(int(seed))) for seed in seeds]).to(device)
    count = len(x)
    times = torch.linspace(0, 1, steps + 1, device=device) ** 2
    unsaid = torch.arange(2 * count, device=device) >= count
    for now, then in zip(times[:-1], times[1:]):
        both = net(x.repeat(2, 1, 1), now.expand(2 * count), words.repeat(2, 1, 1), mask.repeat(2, 1), unsaid).float()
        said, plain = both.chunk(2)
        clean = plain + cfg * (said - plain) if early <= now < .85 else said
        x = x + (then - now) * (clean - x) / (1 - now)
    return x


# The model in a bundle -------------------------------------------------------------------------------------------------

def numbered(states: np.ndarray, tokens: np.ndarray, table: dict[int, int]) -> np.ndarray:
    """CLIP's states (N, L, 512) with each token's number in the model's own table as value 513."""
    own = np.vectorize(lambda token: table.get(int(token), 0), otypes=[np.float32])(tokens[:, :states.shape[1]])
    return np.concatenate([states.astype(np.float32), own[..., None]], -1)


class People:
    def __init__(self, net: PeopleNet, body: Body, table: dict[int, int], mean: np.ndarray, std: np.ndarray, taught: dict | None = None,
                 device: str = "cpu"):
        if not len(mean) == len(std) == body.channels == net.inp.in_features:
            raise ValueError("the net, the body and the numbers' scales do not belong together")
        self.net, self.body, self.table, self.mean, self.std = net.to(device).eval(), body, table, mean, std
        self.taught, self.device = taught or {}, device
        self._read: dict[str, tuple[np.ndarray, int, np.ndarray]] = {}                    # a sentence's states, their count and its tokens

    def save(self, folder: Path) -> None:
        from safetensors.torch import save_file

        state = {name: value.detach().cpu().contiguous() for name, value in self.net.state_dict().items()}
        state |= {"frame.mean": torch.from_numpy(self.mean).contiguous(), "frame.std": torch.from_numpy(self.std).contiguous()}
        save_file(state, folder / WEIGHTS)
        size = {"dim": self.net.d, "depth": len(self.net.blocks), "heads": self.net.blocks[0].h}
        parameters = sum(value.numel() for value in self.net.parameters())
        (folder / SETTINGS).write_text(json.dumps({"format": 1, **size, "parameters": parameters, "taught": self.taught,
                                                   "table": {str(token): n for token, n in self.table.items()}}, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def of_run(cls, checkpoint: Path, cache: Path, body: ArticulationSpec, taught: dict, device: str = "cpu") -> People:
        """A checkpoint of training with what its prepared data say: ``vocab.json``, ``mean.npy`` and ``std.npy``."""
        saved, own = torch.load(checkpoint, map_location="cpu", weights_only=True), Body(body)
        net = PeopleNet(own.channels, saved["d"], saved["depth"], saved["heads"])
        net.load_state_dict(saved["ema"])
        table = {int(token): n for token, n in json.loads((cache / "vocab.json").read_text(encoding="utf-8")).items()}
        return cls(net, own, table, np.load(cache / "mean.npy"), np.load(cache / "std.npy"), taught, device)

    @classmethod
    def beside(cls, folder: Path, body: ArticulationSpec | None, device: str = "cpu") -> People | None:
        """The people's model of a bundle, or None where the bundle has none."""
        if not (folder / SETTINGS).exists():
            return None
        if body is None:
            raise ValueError("a bundle with a people's model needs its body.json")
        from safetensors.torch import load_file

        known = json.loads((folder / SETTINGS).read_text(encoding="utf-8"))
        if known.get("format") != 1:
            raise ValueError("Unsupported people's model")
        state, own = load_file(folder / WEIGHTS), Body(body)
        mean, std = (state.pop(f"frame.{name}").numpy() for name in ("mean", "std"))
        net = PeopleNet(own.channels, known["dim"], known["depth"], known["heads"])
        net.load_state_dict(state)
        return cls(net, own, {int(token): n for token, n in known["table"].items()}, mean, std, known["taught"], device)

    def clips(self, prompts: list[str], seeds: list[int], **how) -> list[MotionClip]:
        from .data import clip_tokens, embed_text_tokens

        new = [prompt for prompt in dict.fromkeys(prompts) if prompt not in self._read]
        if new:                                             # a request asks one sentence eight times: CLIP is loaded and run once for it
            states, lengths = embed_text_tokens(new, self.device)
            for k, (prompt, tokens) in enumerate(zip(new, clip_tokens(new))):
                self._read[prompt] = (states[k, :int(lengths[k])], int(lengths[k]), tokens)
        longest = min(max(self._read[prompt][1] for prompt in prompts), WORDS)
        states = np.zeros((len(prompts), longest, 512), np.float16)
        for k, prompt in enumerate(prompts):
            own = self._read[prompt][0][:longest]
            states[k, :len(own)] = own
        lengths = np.array([self._read[prompt][1] for prompt in prompts], np.int64)
        tokens = np.stack([self._read[prompt][2] for prompt in prompts])
        words = torch.from_numpy(numbered(states, tokens, self.table)).to(self.device)
        count = torch.from_numpy(np.minimum(lengths, WORDS)).to(self.device)
        mask = torch.arange(words.shape[1], device=self.device)[None] < count[:, None]
        made = sample(self.net, words, mask, seeds, **how).cpu().numpy() * self.std + self.mean
        return [self.body.clip(frames, name=prompt) for frames, prompt in zip(made, prompts)]


def main() -> None:
    parser = argparse.ArgumentParser(description="put a trained people's model into a bundle")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="the folder of prepared data the run was trained on")
    parser.add_argument("--taught", type=Path, required=True, help='the sentences to ask it: {"wave": {"A person waves.": 1.0}}')
    parser.add_argument("--bundle", type=Path, required=True, help="a bundle with a body.json; an older people's model in it is replaced")
    args = parser.parse_args()
    body = ArticulationSpec.model_validate_json((args.bundle / "body.json").read_text(encoding="utf-8"))
    People.of_run(args.checkpoint, args.cache, body, json.loads(args.taught.read_text(encoding="utf-8"))).save(args.bundle)
    print(f"{args.checkpoint.name} is in {args.bundle}")


if __name__ == "__main__":
    main()
