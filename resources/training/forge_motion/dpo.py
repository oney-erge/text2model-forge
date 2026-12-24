"""R7: post-training T2 by preference (docs/plan.md, "Next: trained models on Hugging Face"; 11 December).

    python -m forge_motion.dpo pairs --run T2_RUN --critic T3_RUN --out PAIRS [--prompts 800] [--samples 4]
    python -m forge_motion.dpo train --run T2_RUN --pairs PAIRS --out DPO_RUN [--steps 3000]
    python -m forge_motion.dpo compare --base T2_RUN --tuned DPO_RUN --critic T3_RUN [--prompts 200]

Pairs. T2 samples each chosen training prompt on its own training rig several times (the exam's settings: 120 frames,
guidance 3). Each sample is scored by the action's rule (``exam_rules.score``), the critic (``t3_d3.Scorer``) and, for
a forward walk, its crab angle (``deliver.align_travel``). The best and the worst make a pair when the gap is clear: the
best passes its rule and the worst fails it, or the critic separates them by a logit. Exam prompts and exam rigs are
never used: the training rows' captions on their own rigs only, so the exam stays a test.

Training. DPO for rectified flow (Diffusion-DPO's loss with the flow target): with the same noise and time for both,
the tuned model must lower its error on the preferred sample relative to a frozen copy of the start more than on the
other. A plain flow loss on real training windows is kept beside it, so the model does not drift from the data.

Compare. On validation prompts (never trained on, never paired), the tuned and the base model sample with the same
seeds; the tuned one wins a prompt when its sample scores better. R7's line: a win rate of 60% or more, and no exam case
lost (the exam is run on the tuned model as on any run).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

FRAMES = 120
CFG = 3.0


def _prompts(cache: Path, split: str, n: int, rng: np.random.Generator) -> list[dict]:
    """Up to ``n`` rows of ``split``, spread evenly over actions; each with its rig's spec."""
    from text2model_forge.articulation.contracts import ArticulationSpec
    from .manifest import _action

    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    by_action: dict[str, list[dict]] = {}
    for clip in index["clips"]:
        if clip.get("split") == split and clip.get("caption"):
            by_action.setdefault(_action(clip), []).append(clip)
    per = max(1, n // max(len(by_action), 1))
    chosen = []
    for action, clips in sorted(by_action.items()):
        for i in rng.choice(len(clips), min(per, len(clips)), replace=False):
            chosen.append(clips[int(i)])
    specs: dict[str, ArticulationSpec] = {}
    out = []
    for clip in chosen[:n]:
        key = clip["skeleton"]
        if key not in specs:
            with np.load(cache / index["skeletons"][key]["file"], allow_pickle=False) as data:
                specs[key] = ArticulationSpec.model_validate_json(str(data["spec_json"]))
        out.append({"spec": specs[key], "skeleton": key, "prompt": clip["caption"], "action": _action(clip),
                    "family": clip.get("family") or specs[key].family, "loop": bool(clip.get("loop")),
                    "props": clip.get("props") or None})
    return out


def quality(spec, family: str, action: str, clip, critic_logit: float) -> tuple[float, bool | None]:
    """One sample's score (higher is better) and its rule verdict: the rule counts most, then the critic, then a forward
    walk's crab angle (degrees off its facing)."""
    from .deliver import align_travel
    from .exam_rules import score

    verdict = score(spec, family, action, clip)["pass"]
    tie_break = -float(critic_logit)
    if action == "walk_forward":
        tie_break -= abs(align_travel(spec, clip)[1]) / 10.0
    value = (2.0 if verdict else 0.0 if verdict is None else -2.0) + float(np.tanh(tie_break / 4.0))
    return value, verdict


def _sample(model, meta, stats, rows: list[dict], seeds: list[int], device: str, text_cache: dict) -> list[list]:
    from .features import features_to_clip
    from .train import generate_batch

    requests = [dict(spec=r["spec"], prompt=r["prompt"], seed=s, loop=r["loop"], props=r["props"]) for r in rows for s in seeds]
    features = generate_batch(model, meta, stats, requests, frames=FRAMES, cfg=CFG, device=device, text_cache=text_cache)
    out, k = [], 0
    for r in rows:
        group = []
        for _ in seeds:
            group.append((features[k], features_to_clip(r["spec"], features[k], name=r["prompt"])))
            k += 1
        out.append(group)
    return out


def make_pairs(run: Path, critic: Path, out: Path, *, prompts: int = 800, samples: int = 4, seed: int = 0,
               device: str = "cuda", log=print) -> dict:
    from .t3_d3 import Scorer
    from .train import load_generator

    out.mkdir(parents=True, exist_ok=True)
    model, meta, stats, path = load_generator(run, "best", device)
    scorer = Scorer(critic, device)
    rng = np.random.default_rng(seed)
    rows = _prompts(Path(meta["cache"]), "train", prompts, rng)
    text_cache: dict = {}
    pairs, kept, started = [], 0, time.time()
    for start in range(0, len(rows), 50):
        chunk = rows[start:start + 50]
        groups = _sample(model, meta, stats, chunk, [int(rng.integers(1, 2 ** 30)) for _ in range(samples)], device,
                         text_cache)
        logits = scorer([(r["spec"], clip, r["prompt"]) for r, group in zip(chunk, groups) for _, clip in group])
        k = 0
        for r, group in zip(chunk, groups):
            scored = []
            for features, clip in group:
                value, verdict = quality(r["spec"], r["family"], r["action"], clip, float(logits[k]))
                scored.append((value, verdict, float(logits[k]), features))
                k += 1
            scored.sort(key=lambda s: s[0], reverse=True)
            best, worst = scored[0], scored[-1]
            clear = (best[1] is True and worst[1] is False) or (best[1] is not False and worst[2] - best[2] >= 1.0)
            if not clear:
                continue
            name = f"pair_{len(pairs):05d}.npz"
            np.savez_compressed(out / name, preferred=best[3].astype(np.float32), other=worst[3].astype(np.float32),
                                spec_json=np.array(r["spec"].model_dump_json()))
            pairs.append({"file": name, "prompt": r["prompt"], "action": r["action"], "family": r["family"],
                          "loop": r["loop"], "props": r["props"], "preferred": {"value": best[0], "rule": best[1],
                                                                               "critic": best[2]},
                          "other": {"value": worst[0], "rule": worst[1], "critic": worst[2]}})
            kept += 1
        log(f"pairs: {start + len(chunk)}/{len(rows)} prompts, {kept} pairs ({time.time() - started:.0f} s)")
    summary = {"run": str(run), "checkpoint": path.name, "critic": str(critic), "prompts": len(rows), "samples": samples,
               "pairs": len(pairs), "by_action": {}}
    for p in pairs:
        summary["by_action"][p["action"]] = summary["by_action"].get(p["action"], 0) + 1
    (out / "pairs.json").write_text(json.dumps({"summary": summary, "pairs": pairs}, indent=1), encoding="utf-8")
    return summary


def _inputs(model, meta, stats, spec, prompt: str, loop: bool, props, text_cache: dict, device: str) -> dict:
    from .train import _prompt_inputs, _request_batch

    _prompt_inputs(model, meta, [(spec, prompt)], device, text_cache)
    return _request_batch(model, meta, stats, spec, prompt, frames=FRAMES, text_cache=text_cache, prop_joints=None,
                          loop=loop, prefix=None, props=props)


def _normalized(features: np.ndarray, root: int, meta: dict, stats: dict, family: str) -> np.ndarray:
    from .data import as_mode, normalize

    return normalize(as_mode(np.asarray(features, np.float32), root, meta.get("root_mode", "world")), stats, root, family)


def train_dpo(run: Path, pairs_dir: Path, out: Path, *, steps: int = 3000, lr: float = 1e-5, beta: float = 500.0,
              sft_weight: float = 1.0, accumulate: int = 8, device: str = "cuda", seed: int = 0, log=print) -> dict:
    import torch

    from text2model_forge.articulation.contracts import ArticulationSpec

    from .data import WindowDataset, collate
    from .train import _to_device, load_generator

    out.mkdir(parents=True, exist_ok=True)
    policy, meta, stats, path = load_generator(run, "best", device)
    reference = copy.deepcopy(policy).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    policy.train()
    ema = copy.deepcopy(policy).eval()
    data = json.loads((pairs_dir / "pairs.json").read_text(encoding="utf-8"))["pairs"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    options = dict(v2=bool(meta.get("v2")), root_mode=meta.get("root_mode", "world"))
    if meta.get("styles"):
        options.update(styles=meta["styles"])
    real = WindowDataset(Path(meta["cache"]), split="train", **options)
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    text_cache: dict = {}
    specs: dict[str, ArticulationSpec] = {}
    started, history = time.time(), []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        margins = []
        for _ in range(accumulate):
            pair = data[int(rng.integers(len(data)))]
            with np.load(pairs_dir / pair["file"], allow_pickle=False) as z:
                key = str(z["spec_json"])
                spec = specs.setdefault(key, ArticulationSpec.model_validate_json(key))
                preferred, other = z["preferred"], z["other"]
            inputs = _inputs(policy, meta, stats, spec, pair["prompt"], pair["loop"], pair["props"], text_cache, device)
            root = inputs.pop("_root")
            xw = _normalized(preferred, root, meta, stats, spec.family)[None]
            xl = _normalized(other, root, meta, stats, spec.family)[None]
            batch = _to_device({**inputs, "x": np.concatenate([xw, xl])} | {k: np.concatenate([v, v]) for k, v in inputs.items()},
                               device)
            x1 = batch["x"]
            x0 = torch.randn_like(x1[:1]).expand_as(x1)
            t = torch.sigmoid(torch.randn(1, device=device)).expand(2)
            xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
            target = x1 - x0
            kwargs = {k: batch[k] for k in ("skeleton", "names", "graph", "joint_mask", "frame_mask", "text", "has_text")}
            kwargs.update({k: batch[k] for k in policy.V2_INPUTS if k in batch})
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                mine = (policy.net(xt, t, **kwargs).float() - target).square().mean(dim=(1, 2, 3))
                with torch.no_grad():
                    ref = (reference.net(xt, t, **kwargs).float() - target).square().mean(dim=(1, 2, 3))
            margin = (mine[0] - ref[0]) - (mine[1] - ref[1])
            loss = -torch.nn.functional.logsigmoid(-beta * margin) / accumulate
            loss.backward()
            margins.append(float(margin.detach()))
        if sft_weight:
            # Real windows within T2's own token budget (frames x the batch's most joints x items <= max_tokens) and in
            # bf16 as T2 trains: a fixed 8 windows of up to 64 joints in fp32 ran out of memory (11 December).
            budget = int(meta.get("training", {}).get("max_tokens") or 24_000)
            items, widest = [], 0
            while len(items) < 8:
                item = real.__getitem__(int(rng.integers(0, len(real))), rng)
                wider = max(widest, item["x"].shape[1])
                if items and (len(items) + 1) * item["x"].shape[0] * wider > budget:
                    break
                items.append(item)
                widest = wider
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                sft = policy.loss(_to_device(collate(items), device))
            (sft_weight * sft).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for e, p in zip(ema.parameters(), policy.parameters()):
                e.mul_(0.995).add_(p.detach(), alpha=0.005)
        history.append(float(np.mean(margins)))
        if step % 100 == 0:
            log(f"dpo step {step}: margin {np.mean(history[-100:]):+.5f} "
                f"(preferred error falls relative to the other while negative), "
                f"{(time.time() - started) / step:.2f} s/step")
    new_meta = {**meta, "dpo": {"from": str(run), "checkpoint": path.name, "pairs": str(pairs_dir), "steps": steps,
                                "lr": lr, "beta": beta, "sft_weight": sft_weight, "accumulate": accumulate}}
    (out / "meta.json").write_text(json.dumps(new_meta, indent=1), encoding="utf-8")
    state = {"ema": ema.state_dict(), "meta": new_meta, "step": steps}
    torch.save(state, out / "best.pt")
    torch.save(state, out / f"ema_{steps:07d}.pt")
    return {"steps": steps, "final_margin": float(np.mean(history[-100:]))}


def compare(base: Path, tuned: Path, critic: Path, *, prompts: int = 200, samples: int = 2, seed: int = 1,
            device: str = "cuda") -> dict:
    """Tuned against base on validation prompts with the same seeds: the share of prompts the tuned model wins."""
    from .t3_d3 import Scorer
    from .train import load_generator

    scorer = Scorer(critic, device)
    base_model, base_meta, base_stats, _ = load_generator(base, "best", device)
    tuned_model, tuned_meta, tuned_stats, _ = load_generator(tuned, "best", device)
    rng = np.random.default_rng(seed)
    rows = _prompts(Path(base_meta["cache"]), "val", prompts, rng)
    seeds = [int(rng.integers(1, 2 ** 30)) for _ in range(samples)]
    results = {}
    for name, (model, meta, stats) in {"base": (base_model, base_meta, base_stats),
                                       "tuned": (tuned_model, tuned_meta, tuned_stats)}.items():
        groups = _sample(model, meta, stats, rows, seeds, device, {})
        logits = scorer([(r["spec"], clip, r["prompt"]) for r, g in zip(rows, groups) for _, clip in g])
        values, rules, k = [], [], 0
        for r, g in zip(rows, groups):
            mine = []
            for _, clip in g:
                value, verdict = quality(r["spec"], r["family"], r["action"], clip, float(logits[k]))
                mine.append(value)
                rules.append(verdict)
                k += 1
            values.append(float(np.mean(mine)))
        results[name] = {"values": values, "rule_pass": float(np.mean([v for v in rules if v is not None]))}
    wins = np.array(results["tuned"]["values"]) > np.array(results["base"]["values"])
    ties = np.array(results["tuned"]["values"]) == np.array(results["base"]["values"])
    out = {"prompts": len(rows), "samples": samples, "judge": "rule-and-training-critic",
           "tuned_win_rate": float(wins.mean()), "ties": float(ties.mean()),
           "rule_pass": {k: v["rule_pass"] for k, v in results.items()}}
    out["line_win_rate_ge_0.60"] = out["tuned_win_rate"] >= 0.60
    (Path(tuned) / "dpo_compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def blind_board(base: Path, tuned: Path, exam: Path, out: Path, *, count: int = 40, seed: int = 42,
                device: str = "cuda") -> None:
    """Render paired samples on the approved open prompts, with the answer key beside the board."""
    import html
    import gc

    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.learn.previews import motion_gif

    from .baseline import load_exam_set
    from .train import load_generator

    if count < 1:
        raise ValueError("At least one pair is needed")
    _, rig_paths, refused = load_exam_set(exam)
    if refused:
        raise ValueError(f"Benchmark rig hash mismatch: {refused}")
    spec = {name: ArticulationSpec.model_validate_json(path.read_text(encoding="utf-8"))
            for name, path in rig_paths.items()}
    data = json.loads((exam / "open_prompts_v1.json").read_text(encoding="utf-8"))
    if not data["approved"]:
        raise ValueError("Use the approved open-prompt set")
    rng = np.random.default_rng(seed)
    by_family: dict[str, list[dict]] = {}
    for p in data["prompts"]:
        by_family.setdefault(p["family"], []).append(p)
    for group in by_family.values():
        rng.shuffle(group)
    rows = []
    for i in range(max(map(len, by_family.values()))):
        for group in by_family.values():
            if i < len(group):
                p = group[i]
                rig = str(rng.choice(p["rigs"]))
                rows.append({"id": p["id"], "spec": spec[rig], "rig": rig, "prompt": p["text"],
                             "loop": False, "props": None})
    rows = rows[:count]
    display_seed = int(rng.integers(1, 2**30))
    tuned_side = dict(zip((p["id"] for p in rows), rng.choice(("a", "b"), len(rows)).tolist(), strict=True))
    out.mkdir(parents=True, exist_ok=True)
    for name, run in (("base", base), ("tuned", tuned)):
        model, meta, stats, _ = load_generator(run, "best", device)
        cache: dict = {}
        for start in range(0, len(rows), 16):
            chunk = rows[start:start + 16]
            groups = _sample(model, meta, stats, chunk, [display_seed], device, cache)
            for p, sample in zip(chunk, groups, strict=True):
                side = tuned_side[p["id"]]
                if name == "base":
                    side = "a" if side == "b" else "b"
                motion_gif((p["spec"], sample[0][1]), out / f"{p['id']}-{side}.gif", target_fps=8, size_px=240)
        del model
        gc.collect()
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Motion preference review</title>',
             '<h1>Motion preference review</h1><p>For each prompt, choose the clip that better follows the request and '
             'moves naturally. Choose tie when the clips are equally good or equally poor.</p>',
             '<form id="votes">']
    for p in rows:
        case = html.escape(p["id"])
        parts.append(f'<fieldset><legend>{case} · {html.escape(p["prompt"])} · {html.escape(p["rig"])}</legend>')
        for side in ("a", "b"):
            parts.append(f'<label><input type="radio" name="{case}" value="{side}">{side.upper()} '
                         f'<img loading="lazy" alt="Clip {side.upper()}" src="{case}-{side}.gif"></label>')
        parts.append(f'<label><input type="radio" name="{case}" value="tie">Tie</label></fieldset>')
    parts.extend(['<button type="button" id="save">Download votes</button></form>',
                  '<script>document.querySelector("#save").onclick=()=>{const votes=Object.fromEntries(new FormData('
                  'document.querySelector("#votes")));const a=document.createElement("a");'
                  'a.href=URL.createObjectURL(new Blob([JSON.stringify(votes,null,2)],{type:"application/json"}));'
                  'a.download="motion-votes.json";a.click();URL.revokeObjectURL(a.href)}</script></html>'])
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")
    out.with_name(out.name + "-answer-key.json").write_text(
        json.dumps({"base": str(base), "tuned": str(tuned), "sample_seed": display_seed, "tuned_side": tuned_side},
                   indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.dpo")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--critic", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prompts", type=int, default=800)
    p.add_argument("--samples", type=int, default=4)
    t = sub.add_parser("train")
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--pairs", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--beta", type=float, default=500.0)
    t.add_argument("--lr", type=float, default=1e-5)
    c = sub.add_parser("compare")
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--tuned", type=Path, required=True)
    c.add_argument("--critic", type=Path, required=True)
    c.add_argument("--prompts", type=int, default=200)
    for command in (p, t, c):
        command.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "pairs":
        print(json.dumps(make_pairs(args.run, args.critic, args.out, prompts=args.prompts, samples=args.samples,
                                    device=args.device), indent=1))
    elif args.command == "train":
        log_path = args.out / "dpo.log"
        args.out.mkdir(parents=True, exist_ok=True)

        def log(line: str) -> None:
            stamped = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}"
            print(stamped, flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(stamped + "\n")

        print(json.dumps(train_dpo(args.run, args.pairs, args.out, steps=args.steps, beta=args.beta, lr=args.lr,
                                   device=args.device, log=log)))
    else:
        print(json.dumps(compare(args.base, args.tuned, args.critic, prompts=args.prompts, device=args.device), indent=1))


if __name__ == "__main__":
    main()
