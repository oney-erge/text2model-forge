"""Trains the people's model (``people.PeopleNet``) on prepared recordings.

    python -m forge_motion.people_train --cache PREPARED --run RUN --until 30000 [--resume] [--compile]

The prepared folder holds

    frames-*.npy        rows of numbers as ``Body.frames`` writes them, one recording after another (the files are read in the order of their names)
    lessons.json        [[first row, kind of motion, [sentences], source], ...]; a lesson is the 120 rows from its first row
    shares.json         {kind of motion: how often it is drawn}, so that a rare motion is not drowned by walks
    text.npz            texts, CLIP's states of every token (N, 28, 512), CLIP's token numbers (N, 77) and each sentence's length
    vocab.json          {CLIP's token number: number in the model's own table}
    mean.npy, std.npy   the scale of each of the numbers

All of it lies on the card, so a step waits for nothing. Half of the lessons are shown in the mirror, with "left" and "right" changed
in their sentence. A file named PAUSE in the run's folder stops the training at the next 50 steps, and ``--resume`` goes on from there.
The learning rate is level for 60% of the steps and goes down after that. ``--without SOURCE`` keeps the lessons of a source, such as
one performer, out of the training: the error on them tells when the model begins to learn the recordings by heart."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from text2model_forge.articulation.contracts import ArticulationSpec

from .people import FEET, FRAMES, Body, PeopleNet, importance, levels, numbered

LOOK, SAVE = 250, 2500


def mirror(body: Body) -> tuple[torch.Tensor, torch.Tensor]:
    """Order and sign of a frame's numbers that show the motion in a mirror: ``frames[..., order] * sign``."""
    joints = len(body.parts)
    other = [body.parts.index(part[:-1] + {"l": "r", "r": "l"}[part[-1]]) if part and part[-2:] in ("_l", "_r") else n
             for n, part in enumerate(body.parts)]
    order, sign = torch.arange(body.channels), torch.ones(body.channels)
    sign[0] = sign[3] = -1                                                              # the way to the side, and the turning
    turns, places = 4, 4 + 6 * joints
    for n, m in enumerate(other):
        order[turns + 6 * n:turns + 6 * n + 6] = torch.arange(turns + 6 * m, turns + 6 * m + 6)
        sign[turns + 6 * n:turns + 6 * n + 6] = torch.tensor([1., -1, -1, -1, 1, 1])
        order[places + 3 * n:places + 3 * n + 3] = torch.arange(places + 3 * m, places + 3 * m + 3)
        sign[places + 3 * n] = -1
    order[-len(FEET):] = body.channels - len(FEET) + torch.tensor([2, 3, 0, 1])
    return order, sign


def other_side(text: str) -> str:
    return text.replace("left", "\0").replace("right", "left").replace("\0", "right")


class Lessons:
    """The prepared folder on the card, and batches drawn from it."""

    def __init__(self, cache: Path, body: Body, device: str, without: set[str] = frozenset()):
        def read(name):
            return json.loads((cache / name).read_text(encoding="utf-8"))

        rows = [row for row in read("lessons.json") if row[3] not in without]
        shares, files = read("shares.json"), sorted(cache.glob("frames-*.npy"))
        if not rows or not files:
            raise ValueError(f"{cache} has no lessons to learn from")
        parts = [np.load(file, mmap_mode="r") for file in files]
        length = sum(map(len, parts))
        if max(row[0] for row in rows) + FRAMES > length:
            raise ValueError("a lesson runs past the end of the recordings")
        self.frames = torch.empty((length, body.channels), dtype=torch.half, device=device)
        at = 0
        for part in parts:
            for start in range(0, len(part), 500_000):
                piece = torch.from_numpy(np.array(part[start:start + 500_000], np.float16))
                self.frames[at:at + len(piece)] = piece.to(device)
                at += len(piece)
        with np.load(cache / "text.npz") as saved:
            texts, states, tokens, lengths = ([str(text) for text in saved["texts"]], saved["states"], saved["tokens"], saved["lengths"])
        table = {int(token): n for token, n in read("vocab.json").items()}
        self.words = torch.from_numpy(numbered(states, tokens, table)).to(device)
        self.lengths = torch.from_numpy(lengths.astype(np.int64)).to(device)
        known = {text: n for n, text in enumerate(texts)}
        unknown = {text for row in rows for text in row[2]} - set(known)
        if unknown:
            raise ValueError(f"{len(unknown)} sentences have no words in text.npz, e.g. {sorted(unknown)[0]!r}")
        self.said = torch.zeros((len(rows), max(len(row[2]) for row in rows)), dtype=torch.long)
        for n, row in enumerate(rows):
            self.said[n, :len(row[2])] = torch.tensor([known[text] for text in row[2]])
        self.said, self.count = self.said.to(device), torch.tensor([len(row[2]) for row in rows], device=device)
        self.start = torch.tensor([row[0] for row in rows], device=device)
        kinds = Counter(row[1] for row in rows)
        chance = torch.tensor([shares[row[1]] / kinds[row[1]] for row in rows], dtype=torch.double)
        self.chance = (chance / chance.sum()).cumsum(0).to(device)
        swapped = [known.get(other_side(text)) for text in texts]                     # a sentence whose mirror is unknown stays as it is
        self.other = torch.tensor([n if m is None else m for n, m in enumerate(swapped)], device=device)
        self.turnable = torch.tensor([m is not None for m in swapped], device=device)
        self.order, self.sign = (value.to(device) for value in mirror(body))
        self.mean, self.std = (torch.from_numpy(np.load(cache / f"{name}.npy")).to(device) for name in ("mean", "std"))
        filled = torch.arange(self.words.shape[1], device=device)[None] < self.lengths[:, None]
        used = self.words[..., :-1][filled]
        self.word_mean, self.word_std = used.mean(0), used.std(0) + 1e-3
        self.size, self.kinds, self.device = len(rows), len(kinds), device
        self.offsets = torch.arange(FRAMES, device=device)

    def draw(self, count: int):
        device = self.device
        row = torch.searchsorted(self.chance, torch.rand(count, device=device, dtype=torch.double)).clamp(max=self.size - 1)
        said = self.said[row, (torch.rand(count, device=device) ** 1.3 * self.count[row]).long()]             # the plainest sentence comes first
        frames = self.frames[self.start[row][:, None] + self.offsets].float()
        turned = (torch.rand(count, device=device) < .5) & self.turnable[said]
        frames = torch.where(turned[:, None, None], frames[..., self.order] * self.sign, frames)
        said = torch.where(turned, self.other[said], said)
        mask = torch.arange(self.words.shape[1], device=device)[None] < self.lengths[said][:, None]
        return (frames - self.mean) / self.std, self.words[said], mask


def rate(step: int, steps: int, top: float) -> float:
    late = max(0., step / steps - .6) / .4
    return top * min(1, (step + 1) / 1000) * (.5 * (1 + math.cos(math.pi * min(1, late))) * .95 + .05)


def train(cache: Path, run: Path, body: Body, *, until: int, size: dict, batch: int = 512, parts: int = 2, top: float = 4e-4, device: str = "cuda",
          resume: bool = False, faster: bool = False, without: set[str] = frozenset(), seed: int = 0) -> int:
    """Trains to step ``until`` and returns the step reached. ``parts``: each step is made in so many pieces, for less memory."""
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    lessons = Lessons(cache, body, device, without)
    net, kept = (PeopleNet(body.channels, **size).to(device) for _ in range(2))
    net.wmean.copy_(lessons.word_mean)
    net.wstd.copy_(lessons.word_std)
    kept.load_state_dict(net.state_dict())
    tool, step = torch.optim.AdamW(net.parameters(), top, betas=(.9, .98), weight_decay=.01, fused=device == "cuda"), 0
    if resume:
        saved = torch.load(run / "last.pt", map_location=device, weights_only=True)
        net.load_state_dict(saved["net"])
        kept.load_state_dict(saved["ema"])
        tool.load_state_dict(saved["opt"])
        step = saved["step"]
    shape = {"d": size["dim"], "depth": size["depth"], "heads": size["heads"]}

    def save() -> None:
        torch.save({"net": net.state_dict(), "ema": kept.state_dict(), "opt": tool.state_dict(), "step": step, **shape}, run / "saving.pt")
        os.replace(run / "saving.pt", run / "last.pt")                                  # a stop while writing leaves the older file whole

    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters, {lessons.size} lessons of {lessons.kinds} kinds, from step {step}", flush=True)
    forward = torch.compile(net) if faster else net
    weight = torch.ones(body.channels, device=device)
    weight[:4], weight[4 + 6 * len(body.parts):-len(FEET)] = 4, 1.5
    first, began, sums = step, time.time(), torch.zeros(2, device=device)
    while step < until:
        for group in tool.param_groups:
            group["lr"] = rate(step, until, top)
        for _ in range(parts):
            clean, words, mask = lessons.draw(batch // parts)
            t = levels(len(clean), device)
            noisy = torch.lerp(torch.randn_like(clean), clean, t[:, None, None])
            with torch.autocast(device, torch.bfloat16):
                made = forward(noisy, t, words, mask, torch.rand(len(clean), device=device) < .1)
            made, much = made.float(), importance(t)
            error = (made - clean) ** 2
            slip = ((made[:, 1:] - made[:, :-1]) - (clean[:, 1:] - clean[:, :-1])) ** 2                      # from frame to frame: no shaking
            loss = ((error * weight).mean((1, 2)) * much).mean() + 2 * ((slip * weight).mean((1, 2)) * much).mean()
            (loss / parts).backward()
            sums += torch.stack([loss.detach(), error.mean().detach()]) / parts
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        tool.step()
        tool.zero_grad(set_to_none=True)
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(list(kept.parameters()), list(net.parameters()), 1 - min(.9995, (step + 1) / (step + 10)))
        if step % LOOK == 0:
            loss_now, error_now = (sums / LOOK).tolist()
            sums.zero_()
            speed = (step - first) / (time.time() - began)
            print(f"{step} loss {loss_now:.4f} error {error_now:.4f}, {speed:.1f} steps/s, {(until - step) / speed / 60:.0f} min left", flush=True)
            if not math.isfinite(loss_now):
                raise RuntimeError("the loss is not a number")
        if step % SAVE == 0 or step == until:
            save()
            torch.save({"ema": kept.state_dict(), "step": step, **shape}, run / f"ema-{step:06d}.pt")
        elif step % 50 == 0 and (run / "PAUSE").exists():
            save()
            print("paused at", step, flush=True)
            break
    return step


def main() -> None:
    parser = argparse.ArgumentParser(description="train the people's model")
    parser.add_argument("--cache", type=Path, required=True, help="the prepared folder")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True, help="body.json, the skeleton the recordings lie on")
    parser.add_argument("--until", type=int, default=30000, help="the last step")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--without", action="append", default=[], help="a source whose lessons are kept out (more than once)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    body = Body(ArticulationSpec.model_validate_json(args.body.read_text(encoding="utf-8")))
    train(args.cache, args.run, body, until=args.until, size={"dim": args.dim, "depth": args.depth, "heads": args.heads}, batch=args.batch,
          resume=args.resume, faster=args.compile, without=set(args.without))


if __name__ == "__main__":
    main()
