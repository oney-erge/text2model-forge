"""Train and sample Forge's motion models (T2 generator, T3 critic).

    python -m forge_motion.train cache-manifest --dataset DATASET_RUN --cache CACHE   # curated data (preferred)
    python -m forge_motion.train cache   --uniml3d DATA/uniml3d --cache CACHE --datasets objaverse  # research only
    python -m forge_motion.train t2      --cache CACHE --out RUN [--steps 200000] [--resume]
    python -m forge_motion.train t3-data --cache CACHE --per-clip 3
    python -m forge_motion.train t3      --cache CACHE --out RUN
    python -m forge_motion.train sample  --run RUN --spec SPEC.json --prompt "A person walks forward." --out CLIP.npz

The one-command runner for a whole milestone is ``python -m forge_motion.go`` (``go.py``).

Unattended-friendly: checkpoints every ``--save-every`` steps with optimizer, EMA and RNG state,
``--resume`` continues from the latest, and an existing ``PAUSE`` file in the run directory pauses
training until it is removed (so the owner can game on the GPU). Before any wait the trainer saves
a checkpoint. It also waits while another process holds the card, while the GPU is hotter than
``--max-temp`` or while the disk is nearly full, caps its own memory (``--memory-cap-gib``) so an
oversized batch fails with out-of-memory instead of spilling into system RAM, and on out-of-memory
halves its token budget and carries on. Each checkpoint records its training sources and their
combined licence (``text2model_forge.learn.sources``), taken from the cache.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from text2model_forge.learn.sources import weights_licence

from text2model_forge.learn.motion_features import from_heading

from .data import (WindowDataset, add_token_states, as_mode, build_cache, collate, compute_stats, denormalize,
                   embed_cache, embed_text_tokens, load_stats, manifest_split, normalize, skeleton_root, trim)
from .families import family_index, prop_tokens
from .features import CHANNELS
from .model import Critic, FlowT2, count_parameters


def _to_device(batch: dict, device: str) -> dict:
    return {k: v if isinstance(v, bool) else torch.as_tensor(v).to(device, non_blocking=True) for k, v in batch.items()}


def _bucketed_batches(dataset: WindowDataset, batch_size: int, rng: np.random.Generator, *,
                      max_tokens: int | None = None, sampling: np.ndarray | None = None):
    """Batches of clips with similar joint counts, so padding stays small.

    With ``max_tokens``, a batch also stops growing once ``clips x window x joints`` would exceed
    it, so a batch of 128-joint skeletons is smaller than one of 22-joint humanoids and peak
    memory stays bounded (spatial attention memory grows with joints squared).

    A single clip left over at the end joins the batch before it. torch.compile treats a size-1
    dimension as a special case, so a batch of one recompiled the model and left the GPU idle for
    about 100 s (M4 run 1, step 3143, 10 December).
    """
    used = getattr(dataset, "joints_used", None)       # v2 joint dropout caps a big skeleton's tokens while training
    joints = np.array([used(c) if used else dataset.skeletons[c["skeleton"]]["joints"] for c in dataset.clips])
    indices = np.arange(len(joints)) if sampling is None else rng.choice(len(joints), len(joints), p=sampling)
    order = indices[np.argsort(joints[indices] + rng.random(len(indices)) * 4)]
    window = getattr(dataset, "window", 60)
    batches, current = [], []
    for index in order:
        largest = max([joints[i] for i in current] + [joints[index]])
        if current and (len(current) >= batch_size or
                        (max_tokens is not None and (len(current) + 1) * window * largest > max_tokens)):
            batches.append(np.asarray(current))
            current = []
        current.append(index)
    if len(current) == 1 and batches:
        batches[-1] = np.append(batches[-1], current)
    elif current:
        batches.append(np.asarray(current))
    rng.shuffle(batches)
    return batches


class _Prefetcher:
    """Batches built on a background thread while the GPU trains on the one before (performance pass, 9 December).

    The thread draws the same batches, in the same order and with the same random draws, as the loop did inline, so a
    run trains exactly as before: only the waiting is gone. Each batch carries the generator's state after it was drawn;
    a checkpoint saves the state of the last batch trained on, so a resume continues as it did."""

    def __init__(self, dataset, batch_size: int, rng: np.random.Generator, *, kind: str, max_tokens: int | None,
                 sampling: np.ndarray | None, pin: bool, depth: int = 4):
        import queue
        import threading

        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._args = (dataset, batch_size, rng, kind, max_tokens, sampling, pin)
        self._thread = threading.Thread(target=self._run, name="batch-prefetch", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import queue

        dataset, batch_size, rng, kind, max_tokens, sampling, pin = self._args
        try:
            while not self._stop.is_set():
                for batch_index in _bucketed_batches(dataset, batch_size, rng, max_tokens=max_tokens, sampling=sampling):
                    items = [dataset.__getitem__(int(i), rng) for i in batch_index]
                    batch = {k: v if isinstance(v, bool) else torch.as_tensor(v) for k, v in
                             (trim(collate(items)) if kind == "t2" else collate_corruptions(items)).items()}
                    if pin:
                        batch = {k: v if isinstance(v, bool) else v.pin_memory() for k, v in batch.items()}
                    entry = (batch, copy.deepcopy(rng.bit_generator.state), None)
                    while not self._stop.is_set():
                        try:
                            self._queue.put(entry, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    if self._stop.is_set():
                        return
        except BaseException as error:                                    # surfaced in the training loop
            self._queue.put((None, None, error))

    def next(self) -> tuple[dict, dict]:
        batch, state, error = self._queue.get()
        if error is not None:
            raise error
        return batch, state

    def close(self) -> None:
        import queue

        self._stop.set()
        while self._thread.is_alive():
            try:
                self._queue.get(timeout=0.1)
            except queue.Empty:
                pass
        self._thread.join()


# ---------------------------------------------------------------------------------------------
# Guardrails


def gpu_free_gib(device: str = "cuda") -> float:
    """Memory free for this process: the device's free memory plus what this process's own caching
    allocator already holds (counting our own cache as 'held by another process' deadlocked T3)."""
    free, _ = torch.cuda.mem_get_info(torch.device(device))
    return (free + torch.cuda.memory_reserved(torch.device(device))) / 2**30


def _read_gpu() -> tuple[float | None, float | None]:
    """(temperature in C, power draw in W) from nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        temperature, power = (float(v) for v in out.stdout.strip().splitlines()[0].split(","))
        return temperature, power
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None


def _read_temperature() -> float | None:
    return _read_gpu()[0]


_TEMPERATURE: dict = {}


def _gpu_probe(refresh_s: float) -> dict:
    """One background reader of the GPU's temperature and power (``refresh_s`` apart, the shortest any caller asked)."""
    import collections
    import threading

    _TEMPERATURE["interval"] = min(refresh_s, _TEMPERATURE.get("interval", refresh_s))
    if "thread" not in _TEMPERATURE:
        _TEMPERATURE["value"] = _read_temperature()
        _TEMPERATURE["power"] = collections.deque(maxlen=600)

        def poll() -> None:
            while True:
                time.sleep(_TEMPERATURE["interval"])
                temperature, power = _read_gpu()
                _TEMPERATURE["value"] = temperature
                if power is not None:
                    _TEMPERATURE["power"].append((time.monotonic(), power))

        _TEMPERATURE["thread"] = threading.Thread(target=poll, name="gpu-temperature", daemon=True)
        _TEMPERATURE["thread"].start()
    return _TEMPERATURE


def gpu_temperature(refresh_s: float = 15.0) -> float | None:
    """The GPU's temperature: read once now, then kept fresh every ``refresh_s`` by a background thread. Starting
    nvidia-smi from the loop every 50 steps held the training loop 0.1-0.2 s each time on Windows, about 2 minutes of
    idle GPU a run (performance pass, 10 December)."""
    return _gpu_probe(refresh_s)["value"]


def gpu_power_mean(window_s: float = 20.0) -> float | None:
    """The mean power draw over the last ``window_s`` (None until there are readings)."""
    now = time.monotonic()
    readings = [w for t, w in list(_gpu_probe(2.0).get("power", ())) if now - t <= window_s]
    return sum(readings) / len(readings) if readings else None


class PowerHold:
    """Keeps the run's power near ``target_w`` with a short GPU idle after a step when it runs over: the GPU safety
    guard pauses a run for a minute when its 5-minute mean passes 450 W, and the M4 step drew about 460 W (benchmark,
    10 December). A few milliseconds a step cost less than a minute in six. The most was 30 ms until 19 December, when a
    compiled T2 step held 453-468 W at that limit for half an hour."""

    def __init__(self, target_w: float, step_ms: float = 0.5, most_ms: float = 80.0):
        self.target, self.step, self.most, self.pause_ms = target_w, step_ms, most_ms, 0.0

    def update(self, mean_w: float | None) -> float:
        if mean_w is not None:
            if mean_w > self.target:
                # Far over the target it ramps faster: at one step a reading, a run starting 100 W over averaged more
                # than the guard's limit for its first minutes (19 December).
                far = max(1.0, (mean_w - self.target - 40.0) / 8.0)
                self.pause_ms = min(self.pause_ms + self.step * far, self.most)
            elif mean_w < self.target - 10:
                self.pause_ms = max(self.pause_ms - self.step, 0.0)
        return self.pause_ms


def power_note(mean_w: float | None, hold_ms: float) -> str:
    """The log line's power part. There is no reading in the first seconds after a start: a resume that logged within
    36 steps formatted ``None`` and ended the run (17 December)."""
    watts = "no reading yet" if mean_w is None else f"{mean_w:.0f} W"
    return f" power {watts}, hold {hold_ms:.0f} ms"


def rest_between_batches(log=print) -> float:
    """Sampling's safe point, between two batches. It waits while the machine's hold file exists (``FORGE_HOLD_FILE``,
    the GPU guard's pause) and while the mean power of the last minute is above ``FORGE_POWER_TARGET_W``. Only a
    training queue sets them, so a user's request never waits here. Returns the seconds waited.

    Until 20 December only the trainers had a hold. The critic's sample maker drew 565 W for 25 minutes against a limit
    of 450 W and ignored the guard's pause, and every exam sampled the same way."""
    held = os.environ.get("FORGE_HOLD_FILE")
    target = float(os.environ.get("FORGE_POWER_TARGET_W") or 0.0)
    if not held and not target:
        return 0.0
    started, announced = time.monotonic(), False
    while True:
        if held and Path(held).exists():
            if not announced:
                log(f"sampling waits: held by {held}")
                announced = True
        elif not target or (gpu_power_mean(60.0) or 0.0) <= target:
            break
        time.sleep(1.0)
    return time.monotonic() - started


def keep_awake(enable: bool = True) -> None:
    """Stop Windows from sleeping while training runs (sleep killed a run on 5 October)."""
    if sys.platform == "win32":
        flags = 0x80000000 | (0x00000001 if enable else 0)          # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def cap_memory(cap_gib: float, device: str = "cuda") -> None:
    """Make PyTorch raise out-of-memory above ``cap_gib`` instead of letting Windows page to RAM."""
    if cap_gib and torch.cuda.is_available() and device.startswith("cuda"):
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        total = torch.cuda.get_device_properties(index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(cap_gib * 2**30 / total, 0.95), index)


def _wait_reason(run: Path, *, min_free_gib: float, max_temp: float, min_disk_gib: float, device: str) -> str | None:
    if (run / "PAUSE").exists():
        return "paused: remove PAUSE to continue"
    # A file of the machine's that asks running jobs to wait (a power or temperature guard's), named by the caller.
    held = os.environ.get("FORGE_HOLD_FILE")
    if held and Path(held).exists():
        return f"waiting: held by {held}"
    if min_free_gib and torch.cuda.is_available() and gpu_free_gib(device) < min_free_gib:
        return f"waiting: under {min_free_gib:.0f} GiB free on the GPU (another process holds it)"
    if max_temp:
        temperature = gpu_temperature()
        if temperature is not None and temperature >= max_temp:
            return f"waiting: GPU at {temperature:.0f} C (limit {max_temp:.0f})"
    if min_disk_gib and shutil.disk_usage(run).free / 2**30 < min_disk_gib:
        return f"waiting: under {min_disk_gib:.0f} GiB free on the disk"
    return None


def _wait_if_paused(run: Path, log, *, min_free_gib: float = 0.0, device: str = "cuda", max_temp: float = 0.0,
                    min_disk_gib: float = 0.0, before_wait=None) -> None:
    """Hold while a PAUSE file exists, the card lacks ``min_free_gib`` free, it is too hot or the disk is full.

    On Windows an oversubscribed card does not fail: it pages to system memory and crawls (a
    300-step run took 130 minutes beside a 29 GB model server). Waiting is better.
    ``before_wait`` runs once before the first wait (the trainer saves a checkpoint there).
    """
    announced = None
    while True:
        reason = _wait_reason(run, min_free_gib=min_free_gib, max_temp=max_temp, min_disk_gib=min_disk_gib,
                              device=device)
        if reason is None:
            if announced:
                log("resuming")
            return
        if announced is None and before_wait is not None:
            before_wait()
        if reason != announced:
            log(reason)
            announced = reason
        time.sleep(15)


def _learning_rate(step: int, steps: int, lr: float, warmup_steps: int, schedule: str = "cosine",
                   decay_fraction: float = 0.15) -> float:
    """Warm up to the base rate, then cosine decay, or warmup-stable-decay (WSD).

    WSD holds the base rate until the last ``decay_fraction`` of the steps and decays linearly to
    zero there, so a run can be paused, extended (raise ``--steps`` and ``--resume``) or stopped
    early without a distorted schedule.
    """
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if schedule == "wsd":
        decay_start = int(steps * (1 - decay_fraction))
        if step < decay_start:
            return lr
        return lr * max(0.0, (steps - step) / max(steps - decay_start, 1))
    progress = (step - warmup_steps) / (steps - warmup_steps)
    return lr * 0.5 * (1 + math.cos(math.pi * progress))


def _licence(cache: Path, kind: str, procedural_pilot: bool) -> dict:
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    if procedural_pilot:
        if kind != "t2" or {c.get("dataset") for c in index["clips"]} != {"forge-procedural-fixture"}:
            raise ValueError("a procedural pilot must start fresh on Forge motion fixtures only")
        return {"use": "research", "sources": {"forge-procedural-fixture": "Forge procedural test motions"}}
    if isinstance(index.get("licence"), dict):
        return index["licence"]
    return weights_licence(["uniml3d"])


@torch.no_grad()
def validation_loss(model: FlowT2, dataset: WindowDataset, device: str, *, batch_size: int = 16,
                    root_loss_weight: float = 0.0, uniform_timestep_fraction: float = 0.0, seed: int = 1234,
                    loop_loss_weight: float = 0.0, picks: np.ndarray | None = None) -> float | None:
    """Flow loss on held-out windows with fixed noise, so checkpoints compare fairly: every window, or ``picks``
    (``validation_sample``)."""
    if not len(dataset):
        return None
    chosen = np.arange(len(dataset)) if picks is None else np.asarray(picks)
    rng = np.random.default_rng(seed)
    total, count = 0.0, 0
    devices = [torch.device(device).index or 0] if device.startswith("cuda") and torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        starts = list(range(0, len(chosen), batch_size))
        if len(starts) > 1 and len(chosen) - starts[-1] == 1:
            starts.pop()                                                    # no batch of one: it recompiles a compiled model
        for start, end in zip(starts, starts[1:] + [len(chosen)]):
            items = [dataset.__getitem__(int(i), rng) for i in chosen[start:end]]
            batch = _to_device(trim(collate(items)), device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                loss = model.loss(batch, root_loss_weight=root_loss_weight,
                                  uniform_timestep_fraction=uniform_timestep_fraction, loop_loss_weight=loop_loss_weight)
            total = total + loss.detach().float() * len(items)            # one sync at the end, not one per batch
            count += len(items)
    return float(total) / count


def validation_sample(dataset: WindowDataset, size: int, seed: int = 99) -> np.ndarray | None:
    """A fixed sample of the validation windows, the same number from each family and action while they last, ordered by joint
    count so a batch pads little. None: use them all.

    Scoring all 6,569 windows took 22 s every 2,500 steps, 7 of a run's 49 minutes, and two thirds of them were one source's
    walks. A thousand spread over the cells say more about the model and take 3 s (performance pass, 15 December)."""
    if not size or len(dataset) <= size:
        return None
    from .manifest import _action

    rng = np.random.default_rng(seed)
    cells: dict[tuple, list[int]] = {}
    for i, clip in enumerate(dataset.clips):
        cells.setdefault((clip.get("family"), _action(clip)), []).append(i)
    queues = [list(rng.permutation(v)) for _, v in sorted(cells.items(), key=lambda kv: str(kv[0]))]
    picked: list[int] = []
    while len(picked) < size and any(queues):
        for queue in queues:
            if queue and len(picked) < size:
                picked.append(int(queue.pop()))
    return np.array(sorted(picked, key=lambda i: (dataset.joints_used(dataset.clips[i]), i)))


def balanced_probabilities(clips: list[dict], in_place_share: float = 0.0, *, cell_power: float = 0.0,
                           people_share: float = 0.0, show_more: dict[str, float] | None = None) -> np.ndarray:
    """Each clip's chance to be drawn. The release gives every body and action the same share. ``cell_power`` gives a cell
    (its number of performances) ** power instead: equal shares showed 3 falls 730 times each and most of 14,598 people
    clips not once in a whole run (16 December). ``people_share`` is the share of all draws that show a person. ``show_more``: people's
    actions that are drawn this many times as often as the others would leave them (their own share of the people's draws rises)."""
    from .manifest import _action

    weights = np.array([c.get("sampling_weight") for c in clips], dtype=np.float64)
    if not len(weights) or not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("The release cache has missing or invalid training weights")
    if in_place_share:
        if not 0 < in_place_share < 1:
            raise ValueError("The in-place share must be between zero and one")
        in_place = np.array([_action(c) == "walk_in_place" for c in clips])
        if not in_place.any() or in_place.all():
            raise ValueError("An in-place sampling share requires both in-place and other motions")
        weights[in_place] *= in_place_share / weights[in_place].sum()
        weights[~in_place] *= (1 - in_place_share) / weights[~in_place].sum()
    if cell_power or people_share or show_more:
        if not 0 <= cell_power <= 1 or not 0 <= people_share < 1:
            raise ValueError("The cell power must be 0 to 1 and the people share 0 to below 1")
        cells = np.array([f"{c.get('family')}/{_action(c)}" for c in clips])
        donors = np.array([str(c.get("performance_id")) for c in clips])
        if cell_power:
            for cell in np.unique(cells):
                mine = cells == cell
                weights[mine] *= len(np.unique(donors[mine])) ** cell_power / weights[mine].sum()
        for action, times in (show_more or {}).items():
            mine = cells == f"humanoid/{action}"
            if not mine.any() or not times > 0:
                raise ValueError(f"No people's window shows {action!r}, or its factor is not above 0")
            weights[mine] *= times
        people = np.array([c.get("family") == "humanoid" for c in clips])
        if people_share and people.any() and not people.all():
            weights[people] *= people_share / weights[people].sum()
            weights[~people] *= (1 - people_share) / weights[~people].sum()
    return weights / weights.sum()


def train(kind: str, cache: Path, run: Path, *, steps: int, batch_size: int, lr: float, save_every: int,
          resume: bool, dim: int, depth: int, heads: int, device: str = "cuda", workers: int = 0,
          warmup_steps: int | None = None, log_every: int = 100, max_tokens: int | None = 120_000,
          min_free_gib: float = 0.0, root_loss_weight: float = 0.0, procedural_pilot: bool = False,
          uniform_timestep_fraction: float = 0.0, schedule: str = "cosine", eval_every: int | None = None,
          require_manifest_split: bool = False, memory_cap_gib: float = 0.0, max_temp: float = 0.0,
          min_disk_gib: float = 0.0, on_checkpoint=None, seed: int = 0, init_from: Path | None = None,
          v2: bool = False, loop_loss_weight: float = 0.0, joint_budget: int = 64,
          known_probability: float = 0.3, persona_probability: float | None = None,
          prop_dropout: float | None = None, balanced_sampling: bool = False, paired_props: bool = False,
          pause_file: Path | None = None, compile_model: bool = False, power_target_w: float | None = None,
          contact_loss_weight: float = 0.0, root_mode: str = "world", style_tokens: bool = False,
          style_dropout: float = 0.3, in_place_share: float = 0.0, validation_windows: int = 0,
          cell_power: float = 0.0, people_share: float = 0.0, predicts: str = "velocity", time_mean: float = 0.0,
          time_sd: float = 1.0, acceleration_loss_weight: float = 0.0, action_tokens: bool = False,
          show_more: dict[str, float] | None = None) -> dict:
    """Train T2 or T3. Returns a summary (steps, best validation loss and step, last checkpoint).

    ``on_checkpoint(step, path)`` runs after each saved checkpoint (the runner hangs the exam there).
    ``init_from`` starts a fresh run from another run's EMA weights (same size); the result inherits
    that run's licence when it is more restrictive. ``v2`` trains T2 v2 (``model.py``): prompt tokens, family token,
    loop flag, known-frame prefixes (``known_probability`` of training windows), joint dropout above ``joint_budget``
    joints and, with ``loop_loss_weight`` > 0, the loop seam loss. T2 only.

    ``persona_probability`` (a persona caption replaces a row's own: "An ogre lumbers forward.") and ``prop_dropout``
    (held items hidden from a training item; 1.0 trains without them) are M4's ablations; None keeps the defaults.

    ``pause_file``: when it exists, the run saves its state and returns ``{"paused": True}``, freeing the GPU (the
    run's own PAUSE file waits in place, holding it); ``resume=True`` continues it. ``compile_model`` trains through
    ``torch.compile`` (Triton), with the same parameters and checkpoints. ``power_target_w`` holds the power draw near
    that value (``PowerHold``).
    """
    if v2 and kind != "t2":
        raise ValueError("v2 is the generator's design; T3 has no v2")
    if paired_props and not v2:
        raise ValueError("Paired prop conditioning requires T2 v2")
    if loop_loss_weight and not v2:
        raise ValueError("the loop loss needs v2")
    if not math.isfinite(loop_loss_weight) or loop_loss_weight < 0:
        raise ValueError("loop loss weight must be finite and nonnegative")
    if min(steps, batch_size, save_every, log_every) < 1:
        raise ValueError("steps, batch size, save interval, and log interval must be positive")
    warmup_steps = min(2000, steps // 20) if warmup_steps is None else warmup_steps
    if not 0 <= warmup_steps < steps:
        raise ValueError("warmup steps must be nonnegative and below total steps")
    if not math.isfinite(root_loss_weight) or root_loss_weight < 0:
        raise ValueError("root loss weight must be finite and nonnegative")
    if not 0 <= uniform_timestep_fraction <= 1:
        raise ValueError("uniform timestep fraction must be between zero and one")
    if schedule not in ("cosine", "wsd"):
        raise ValueError("schedule must be cosine or wsd")
    index = json.loads((Path(cache) / "index.json").read_text(encoding="utf-8"))
    if require_manifest_split and not manifest_split(index):
        raise ValueError("this run requires a cache built by cache-manifest (dataset splits), not a random split")
    licence = _licence(Path(cache), kind, procedural_pilot)
    if procedural_pilot and resume:
        raise ValueError("a procedural pilot must start fresh on Forge motion fixtures only")
    run.mkdir(parents=True, exist_ok=True)
    log_file = (run / "train.log").open("a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cap_memory(memory_cap_gib, device)
    keep_awake(True)
    torch.manual_seed(seed)
    if kind == "t2":
        v2_options = dict(v2=v2, joint_budget=joint_budget, known_probability=known_probability, root_mode=root_mode)
        # Plan R2 (11 December): heading-frame features have their own statistics, made once per cache; the style
        # input reads a vocabulary of the train rows' styles (``styles.py``).
        ensure_stats(Path(cache), root_mode, index)
        action_vocab = None
        if action_tokens:
            if not v2:
                raise ValueError("the action input needs T2 v2")
            from .actions import DROPOUT, vocabulary as action_vocabulary

            action_vocab = action_vocabulary([c for c in index["clips"] if c.get("split", "train") == "train"])
            v2_options.update(actions=action_vocab, action_dropout=DROPOUT)
        style_vocab = None
        if style_tokens:
            if not v2:
                raise ValueError("the style input needs T2 v2")
            from .styles import vocabulary

            style_vocab = vocabulary([c for c in index["clips"] if c.get("split", "train") == "train"])
            v2_options.update(styles=style_vocab, style_dropout=style_dropout)
        if persona_probability is not None:
            v2_options["persona_probability"] = persona_probability
        if prop_dropout is not None:
            v2_options["prop_dropout"] = prop_dropout
        # The contact term (model.contact_loss) needs each item's ground contacts; validation stays the plain flow loss,
        # so runs with and without it compare on one number.
        dataset = WindowDataset(cache, split="train", contacts=contact_loss_weight > 0, **v2_options)
        model = FlowT2(dim=dim, depth=depth, heads=heads, v2=v2, paired_props=paired_props,
                       styles=len(style_vocab) if style_vocab else 0, predicts=predicts,
                       actions=len(action_vocab) if action_vocab else 0).to(device)
        validation = WindowDataset(cache, split="val", **v2_options) if manifest_split(index) else None
    else:
        dataset = CorruptionDataset(cache)
        model = Critic(dim=dim, depth=depth, heads=heads).to(device)
        validation = None
    ema = copy.deepcopy(model).eval()
    if compile_model:
        model.net.compile(dynamic=True)                     # in place: parameter names and checkpoints are unchanged
    # One fused kernel per step on CUDA instead of a launch per tensor (performance pass, 9 December).
    fused = {"fused": True} if device.startswith("cuda") and torch.cuda.is_available() else {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.99), **fused)
    step = 0
    best = {"loss": None, "step": None}
    latest = run / "latest.pt"
    sampling = None
    if in_place_share and not balanced_sampling:
        raise ValueError("An in-place sampling share requires balanced sampling")
    if balanced_sampling:
        if kind != "t2" or not index.get("release_cache"):
            raise ValueError("Balanced sampling requires a T2 release cache")
        sampling = balanced_probabilities(dataset.clips, in_place_share, cell_power=cell_power, people_share=people_share, show_more=show_more)
    rng = np.random.default_rng(seed)
    if resume and latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        previous_meta = state.get("meta", {})
        previous_training = previous_meta.get("training", {})
        if (previous_training.get("balanced_sampling", False) != balanced_sampling
                or previous_training.get("in_place_share", 0.0) != in_place_share
                or previous_training.get("cell_power", 0.0) != cell_power
                or previous_training.get("people_share", 0.0) != people_share
                or (previous_training.get("show_more") or {}) != (show_more or {})):
            raise ValueError("Resume must use the checkpoint's sampling policy")
        if previous_meta.get("release_cache") != index.get("release_cache"):
            raise ValueError("Resume must use the checkpoint's release cache")
        if previous_meta.get("paired_props", False) != paired_props:
            raise ValueError("Resume must use the checkpoint's prop conditioning")
        if (previous_training.get("root_loss_weight", 0.0) != root_loss_weight or
                previous_training.get("uniform_timestep_fraction", 0.0) != uniform_timestep_fraction or
                previous_training.get("loop_loss_weight", 0.0) != loop_loss_weight or
                bool(state.get("meta", {}).get("v2", False)) != v2):
            raise ValueError("resume must use the checkpoint's root loss weight, timestep mix, loop loss and v2 setting")
        if bool(previous_meta.get("action_input")) != action_tokens:
            raise ValueError("resume must use the checkpoint's action input")
        if (previous_meta.get("predicts", "velocity") != predicts or previous_training.get("time_mean", 0.0) != time_mean
                or previous_training.get("time_sd", 1.0) != time_sd
                or previous_training.get("acceleration_loss_weight", 0.0) != acceleration_loss_weight):
            raise ValueError("resume must use the checkpoint's prediction target, time draw and acceleration loss")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        best = state.get("best", best)
        if "numpy_rng" in state:
            rng.bit_generator.state = state["numpy_rng"]
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"].cpu())
        if "cuda_rng" in state and device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=device)
        log(f"resumed at step {step}")
    elif init_from is not None:
        state = torch.load(init_from, map_location=device, weights_only=True)
        weights = state["ema"]
        if paired_props and state.get("meta", {}).get("v2") and "net.prop_pair.weight" not in weights:
            weights = {**weights, "net.prop_pair.weight": torch.zeros_like(model.net.prop_pair.weight)}
        if action_tokens and "net.action.weight" not in weights:        # a new input, starting at zero
            weights = {**weights, "net.action.weight": torch.zeros_like(model.net.action.weight)}
        model.load_state_dict(weights)
        ema.load_state_dict(weights)
        parent = state.get("meta", {}).get("licence", {"use": "research", "sources": {"unknown": str(init_from)}})
        if parent.get("use") != licence.get("use") and "research" in (parent.get("use"), licence.get("use")):
            licence = {"use": "research", "sources": {**licence.get("sources", {}), **parent.get("sources", {})}}
        log(f"initialised from {init_from} (licence now {licence['use']})")
    meta = {"kind": kind, "dim": dim, "depth": depth, "heads": heads, "v2": v2, "parameters": count_parameters(model),
            "paired_props": paired_props, "root_mode": root_mode if kind == "t2" else "world", "fps": 30.0,
            "predicts": predicts if kind == "t2" else None,
            "styles": style_vocab if kind == "t2" else None, "action_input": action_vocab if kind == "t2" else None,
            "cache": str(Path(cache).resolve()), "licence": licence, "window": getattr(dataset, "window", 60),
            "split_source": index.get("split_source", "random-skeleton"),
            "manifest_sha256": index.get("manifest_sha256"), "splits_sha256": index.get("splits_sha256"),
            "release_cache": index.get("release_cache"),
            "joint_text": index.get("joint_text", "description"), "init_from": str(init_from) if init_from else None,
            "training": {"steps": steps, "batch_size": batch_size, "lr": lr, "warmup_steps": warmup_steps, "seed": seed,
                         "schedule": schedule, "save_every": save_every, "log_every": log_every,
                         "balanced_sampling": balanced_sampling, "in_place_share": in_place_share,
                         "cell_power": cell_power, "people_share": people_share, "show_more": show_more or {},
                         "prop_dropout": prop_dropout,
                         "root_loss_weight": root_loss_weight, "procedural_pilot": procedural_pilot,
                         "uniform_timestep_fraction": uniform_timestep_fraction, "max_tokens": max_tokens,
                         "loop_loss_weight": loop_loss_weight, "contact_loss_weight": contact_loss_weight,
                         "time_mean": time_mean, "time_sd": time_sd, "acceleration_loss_weight": acceleration_loss_weight,
                         "joint_budget": joint_budget if v2 else None, "validation_windows": validation_windows,
                         "known_probability": known_probability if v2 else None}}
    (run / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"{kind}: {meta['parameters'] / 1e6:.1f}M parameters, {len(dataset)} training items"
        + (f", {len(validation)} validation items" if validation is not None else ""))
    log(f"steps {steps}, batch {batch_size}, base lr {lr:.2e}, warmup {warmup_steps} steps, {schedule} schedule, "
        f"licence {licence.get('use')}")
    eval_every = eval_every or save_every
    last_saved = step

    def save(reason: str = "") -> Path:
        nonlocal last_saved
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                 "step": step, "meta": meta, "best": best, "numpy_rng": batch_rng_state,
                 "torch_rng": torch.get_rng_state()}
        if device.startswith("cuda"):
            state["cuda_rng"] = torch.cuda.get_rng_state(device=device)
        torch.save(state, run / "latest.tmp")
        os.replace(run / "latest.tmp", latest)
        path = run / f"ema_{step:07d}.pt"
        torch.save({"ema": ema.state_dict(), "step": step, "meta": meta}, run / "ema.tmp")
        os.replace(run / "ema.tmp", path)
        last_saved = step
        log(f"saved step {step}{' (' + reason + ')' if reason else ''}")
        return path

    def save_before_wait() -> None:
        if step > last_saved:
            save("before waiting")

    initial_step = step
    started = time.monotonic()
    picks = validation_sample(validation, validation_windows) if validation is not None else None
    if picks is not None:
        log(f"validating on {len(picks)} of {len(validation)} windows, spread over families and actions")
    if torch.cuda.is_available() and min_free_gib:
        log(f"GPU free {gpu_free_gib(device):.1f} GiB (needs {min_free_gib:.0f})")
    guard = dict(min_free_gib=min_free_gib, device=device, max_temp=max_temp, min_disk_gib=min_disk_gib)
    pin = device.startswith("cuda") and torch.cuda.is_available()
    ema_parameters, model_parameters = list(ema.parameters()), list(model.parameters())
    batch_rng_state = copy.deepcopy(rng.bit_generator.state)
    prefetcher = None
    hold = PowerHold(power_target_w) if power_target_w and pin else None
    while step < steps:
        if prefetcher is None:
            rng.bit_generator.state = copy.deepcopy(batch_rng_state)         # draw on from the last batch trained on
            prefetcher = _Prefetcher(dataset, batch_size, rng, kind=kind, max_tokens=max_tokens, sampling=sampling,
                                     pin=pin)
        while step < steps:
            if pause_file is not None and Path(pause_file).exists():
                if step > last_saved:
                    save("paused")
                prefetcher.close()
                keep_awake(False)
                log(f"paused at step {step} ({pause_file}); resume continues from here")
                return {"steps": step, "best": best, "latest": str(latest), "paused": True}
            if step % 50 == 0 or (run / "PAUSE").exists():
                _wait_if_paused(run, log, before_wait=save_before_wait, **guard)
            host_batch, batch_rng_state = prefetcher.next()
            batch = {k: v if isinstance(v, bool) else v.to(device, non_blocking=True) for k, v in host_batch.items()}
            current_lr = _learning_rate(step, steps, lr, warmup_steps, schedule)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    if kind == "t2":
                        loss = model.loss(batch, root_loss_weight=root_loss_weight,
                                          uniform_timestep_fraction=uniform_timestep_fraction,
                                          loop_loss_weight=loop_loss_weight, contact_loss_weight=contact_loss_weight,
                                          time_mean=time_mean, time_sd=time_sd,
                                          acceleration_loss_weight=acceleration_loss_weight)
                    else:
                        logits, pooled = model(batch)
                        weight = batch["joint_mask"][:, None, :] * batch["frame_mask"][:, :, None]
                        dense = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), batch["bad"], reduction="none")
                        loss = (dense * weight).sum() / weight.sum().clamp(min=1) + \
                            torch.nn.functional.binary_cross_entropy_with_logits(pooled.float(), batch["clip_bad"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                del batch
                torch.cuda.empty_cache()
                if max_tokens is None or max_tokens < 2_000:
                    raise
                max_tokens //= 2
                meta["training"]["max_tokens"] = max_tokens
                log(f"out of memory: halved the token budget to {max_tokens} and continuing")
                prefetcher.close()
                prefetcher = None
                break                                                     # re-batch with the smaller budget
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                decay = min(0.999, (1 + step) / (10 + step))
                torch._foreach_lerp_(ema_parameters, model_parameters, 1 - decay)   # one call, not one per tensor
            step += 1
            if hold is not None and step % 10 == 0:
                # Ten steps' idle at once: stopping the CPU every step lost the overlap of Python queueing the next step
                # while the GPU runs this one (70 ms a step against 56). The hold is adjusted every 50 steps from a
                # 60-second mean: adjusted every 10 from a 20-second one, it swung between 0 and 14 ms and held the
                # draw near 395 W, well under its 440 W target (run 1 of M4, 10 December).
                pause_ms = hold.update(gpu_power_mean(60.0)) if step % 50 == 0 else hold.pause_ms
                if pause_ms:
                    torch.cuda.synchronize()
                    time.sleep(10 * pause_ms / 1000)
            if step % log_every == 0 or step >= steps:
                batch_loss = loss.item()
                seconds_per_step = (time.monotonic() - started) / (step - initial_step)
                power = power_note(gpu_power_mean(), hold.pause_ms) if hold is not None else ""
                log(f"step {step} loss {batch_loss:.4f} lr {current_lr:.2e} "
                    f"{seconds_per_step:.3f} s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB{power}")
            if validation is not None and (step % eval_every == 0 or step >= steps):
                value = validation_loss(ema, validation, device, root_loss_weight=root_loss_weight,
                                        uniform_timestep_fraction=uniform_timestep_fraction,
                                        loop_loss_weight=loop_loss_weight, picks=picks)
                improved = best["loss"] is None or value < best["loss"]
                if improved:
                    best = {"loss": value, "step": step}
                    torch.save({"ema": ema.state_dict(), "step": step, "meta": meta}, run / "best.tmp")
                    os.replace(run / "best.tmp", run / "best.pt")
                log(f"step {step} validation loss {value:.4f}{' (best)' if improved else ''}")
            if step % save_every == 0 or step >= steps:
                path = save()
                if on_checkpoint is not None:
                    on_checkpoint(step, path)
            if step >= steps:
                break
    if prefetcher is not None:
        prefetcher.close()
    keep_awake(False)
    log("training complete")
    return {"steps": step, "best": best, "latest": str(latest)}


# ---------------------------------------------------------------------------------------------
# T3 data: corruptions of cached clips


class CorruptionDataset:
    def __init__(self, cache: Path, split: str | None = "train"):
        self.cache = Path(cache)
        index = json.loads((self.cache / "t3_index.json").read_text(encoding="utf-8"))
        self.items = [item for item in index["items"] if split is None or item.get("split", "train") == split]
        base = WindowDataset(cache, split="train", text_dropout=0.0)
        self.base = base
        self.skeletons = base.skeletons
        self.clips = [{"skeleton": item["skeleton"]} for item in self.items]
        self.window = base.window

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int, rng: np.random.Generator | None = None) -> dict:
        rng = rng or np.random.default_rng()
        item = self.items[i]
        with np.load(self.cache / item["file"], allow_pickle=False) as data:
            x, bad_frames, bad_joints = data["x"].astype(np.float32), data["bad_frames"], data["bad_joints"]
        frames = x.shape[0]
        start = int(rng.integers(0, max(frames - self.window, 0) + 1))
        x = x[start:start + self.window]
        bad_frames = bad_frames[start:start + self.window]
        valid = x.shape[0]
        if valid < self.window:
            x = np.concatenate([x, np.repeat(x[-1:], self.window - valid, axis=0)])
            bad_frames = np.concatenate([bad_frames, np.zeros(self.window - valid, bool)])
        skeleton = self.base.skeleton(item["skeleton"])
        bad = (bad_frames[:, None] & bad_joints[None, :]).astype(np.float32) if item["kind"] != "clean" else \
            np.zeros((self.window, x.shape[1]), np.float32)
        return {"x": normalize(x, self.base.stats, skeleton["root"]), "skeleton": skeleton["skeleton"],
                "graph": skeleton["graph"], "names": skeleton["names"], "text": np.zeros(512, np.float32), "has_text": 0.0,
                "frame_mask": (np.arange(self.window) < valid).astype(np.float32), "bad": bad,
                "clip_bad": float(item["kind"] != "clean")}


def collate_corruptions(items: list[dict]) -> dict:
    out = collate(items)
    joints = out["x"].shape[2]
    bad = np.zeros((len(items), items[0]["bad"].shape[0], joints), np.float32)
    for b, item in enumerate(items):
        bad[b, :, :item["bad"].shape[1]] = item["bad"]
    out["bad"] = bad
    out["clip_bad"] = np.array([i["clip_bad"] for i in items], np.float32)
    return out


def build_t3_data(cache: Path, *, per_clip: int = 3, limit: int = 6000, seed: int = 0, log=print) -> None:
    """Clean clips and corrupted copies. Each item keeps its clip's split in a manifest cache."""
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.learn.corruptions import corrupt

    from .features import clip_features, features_to_clip

    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    kinds = ("jitter", "limit_violation", "crushed_amplitude", "frozen_limb", "foot_skate", "pop")
    specs: dict[str, ArticulationSpec] = {}
    items = []
    out = cache / "t3"
    out.mkdir(exist_ok=True)
    picks = rng.choice(len(index["clips"]), size=min(limit, len(index["clips"])), replace=False)
    for n, i in enumerate(picks):
        clip_entry = index["clips"][int(i)]
        key = clip_entry["skeleton"]
        if key not in specs:
            with np.load(cache / index["skeletons"][key]["file"], allow_pickle=False) as data:
                specs[key] = ArticulationSpec.model_validate_json(str(data["spec_json"]))
        spec = specs[key]
        split = clip_entry.get("split", "train")
        features = np.load(cache / clip_entry["file"]).astype(np.float32)
        clip = features_to_clip(spec, features)
        stem = f"{int(i):06d}"
        np.savez_compressed(out / f"{stem}_clean.npz", x=features.astype(np.float16),
                            bad_frames=np.zeros(len(features), bool), bad_joints=np.zeros(features.shape[1], bool))
        items.append({"file": f"t3/{stem}_clean.npz", "skeleton": key, "kind": "clean", "split": split})
        for k in range(per_clip):
            kind = kinds[int(rng.integers(len(kinds)))]
            corrupted = corrupt(clip, spec, kind, rng)
            np.savez_compressed(out / f"{stem}_{k}_{kind}.npz", x=clip_features(spec, corrupted.clip).astype(np.float16),
                                bad_frames=corrupted.bad_frames, bad_joints=corrupted.bad_joints)
            items.append({"file": f"t3/{stem}_{k}_{kind}.npz", "skeleton": key, "kind": kind, "split": split})
        if (n + 1) % 200 == 0:
            log(f"t3 data: {n + 1} clips")
    (cache / "t3_index.json").write_text(json.dumps({"items": items}, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# Sampling on any ArticulationSpec


def resolve_checkpoint(run: Path, checkpoint: str | None = None) -> Path:
    """``None`` or ``latest``: the newest EMA checkpoint; ``best``: lowest validation loss; else a file name or path."""
    if checkpoint in (None, "latest"):
        checkpoints = sorted(run.glob("ema_*.pt"))
        if not checkpoints:
            raise FileNotFoundError(f"no EMA checkpoint in {run}")
        return checkpoints[-1]
    if checkpoint == "best":
        return run / "best.pt" if (run / "best.pt").exists() else resolve_checkpoint(run)
    path = Path(checkpoint)
    return path if path.is_absolute() else run / path


def joint_texts(spec, meta: dict) -> list[str]:
    """The joint text a run was trained with (vocabulary descriptions for manifest caches)."""
    if meta.get("joint_text") == "vocabulary-v1":
        from .manifest import joint_text

        return [joint_text(j) for j in spec.joints]
    return [(j.description or j.semantic or j.joint_id).split(" (")[0] for j in spec.joints]


def ensure_stats(cache: Path, root_mode: str, index: dict) -> None:
    """The cache's statistics for ``root_mode``, made like its world ones (same root and family options) if missing."""
    from .data import compute_stats, stats_file

    if (cache / stats_file(root_mode)).exists():
        return
    with np.load(cache / "stats.npz") as data:
        separate = "root_mean" in data.files
        family = any(k.startswith("root_mean__") for k in data.files)
        window = int(data["window"]) if "window" in data.files else int(index.get("window", 60))
    compute_stats(cache, window=window, separate_root=separate, family_root=family, root_mode=root_mode)


def load_generator(run: Path, checkpoint: str | None = None, device: str = "cuda") -> tuple[FlowT2, dict, dict, Path]:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    path = resolve_checkpoint(run, checkpoint)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = FlowT2(dim=meta["dim"], depth=meta["depth"], heads=meta["heads"], v2=bool(meta.get("v2", False)),
                   paired_props=bool(meta.get("paired_props", False)), styles=len(meta.get("styles") or []),
                   predicts=meta.get("predicts") or "velocity", actions=len(meta.get("action_input") or [])).to(device)
    model.load_state_dict(state["ema"])
    model.eval()
    return model, meta, load_stats(Path(meta["cache"]), meta.get("root_mode", "world")), path


def _prompt_inputs(model: FlowT2, meta: dict, specs_prompts: list[tuple], device: str, text_cache: dict) -> None:
    """Embed every joint name and prompt the requests need (once, shared through ``text_cache``)."""
    from .data import embed_texts

    names = {n for spec, _ in specs_prompts for n in joint_texts(spec, meta)}
    prompts = {p for _, p in specs_prompts}
    missing = sorted((names | prompts) - set(text_cache))
    if missing:
        text_cache.update(zip(missing, embed_texts(missing, device)))
    if bool(getattr(model.net, "v2", False)):
        new = sorted({p for p in prompts if ("tokens", p) not in text_cache})
        if new:
            states, lengths = embed_text_tokens(new, device)
            text_cache.update({("tokens", p): (states[i], int(lengths[i])) for i, p in enumerate(new)})


def _request_batch(model: FlowT2, meta: dict, stats: dict, spec, prompt: str, *, frames: int, text_cache: dict,
                   prop_joints: list[str] | None, loop: bool, prefix: np.ndarray | None, props: list[dict] | None,
                   style: str | None = None, action: str | None = None) -> dict:
    """One request's model inputs, a batch of one (numpy). A rig with a control bone above the pelvis is sampled without it
    (every human training clip has the pelvis on top); ``features_to_clip`` puts the bone back."""
    from text2model_forge.learn.motion_features import without_control_root

    from .features import graph_distances, skeleton_features

    spec = without_control_root(spec)
    names = joint_texts(spec, meta)
    flags = np.array([1.0 if prop_joints and j.joint_id in prop_joints else 0.0 for j in spec.joints])
    if meta.get("training", {}).get("prop_dropout") == 1.0:
        props = None
    skeleton = skeleton_features(spec, prop_flags=flags)
    root = skeleton_root(skeleton)
    batch = {"skeleton": skeleton[None], "graph": graph_distances(spec)[None],
             "names": np.stack([text_cache[n] for n in names])[None],
             "joint_mask": np.ones((1, len(spec.joints)), np.float32),
             "frame_mask": np.ones((1, frames), np.float32), "text": text_cache[prompt][None],
             "has_text": np.ones(1, np.float32)}
    if bool(getattr(model.net, "v2", False)):
        states, length = text_cache[("tokens", prompt)]
        batch.update(text_tokens=states.astype(np.float32)[None],
                     text_token_mask=(np.arange(len(states)) < length).astype(np.float32)[None],
                     family=np.array([family_index(spec.family)], np.int64), loop=np.array([float(loop)], np.float32))
        categories, hands = prop_tokens(props)                   # what the asset holds (the Character Card's items)
        batch.update(prop_category=np.array([categories], np.int64), prop_hand=np.array([hands], np.int64))
        if meta.get("styles"):
            from .styles import index_of, prompt_style

            wanted = style if style is not None else prompt_style(prompt, spec.family or "humanoid")
            batch["style"] = np.array([index_of(meta["styles"], wanted)], np.int64)
        if meta.get("action_input"):
            from .actions import index_of as action_index

            batch["action"] = np.array([action_index(meta["action_input"], action)], np.int64)
        if prefix is not None:
            known = np.zeros((1, frames), np.float32)
            known[0, :len(prefix)] = 1.0
            known_x = np.zeros((1, frames, len(spec.joints), CHANNELS), np.float32)
            given = as_mode(np.asarray(prefix, np.float32), root, meta.get("root_mode", "world"))
            known_x[0, :len(prefix)] = normalize(given, stats, root, spec.family)
            batch.update(known=known, known_x=known_x)
    batch["_root"] = root
    return batch


def generate(model: FlowT2, meta: dict, stats: dict, spec, prompts: list[str], *, frames: int = 60, cfg: float = 3.0,
             steps: int | None = None, seed: int = 0, device: str = "cuda", prop_joints: list[str] | None = None,
             text_cache: dict | None = None, loop: bool = False, prefix: np.ndarray | None = None,
             props: list[dict] | None = None) -> list[np.ndarray]:
    """Features (frames, J, 12) for each prompt on ``spec``, one seed.

    For a v2 model (``meta["v2"]``) the prompt's token states, the spec's family and ``loop`` condition the sample, and
    ``prefix`` (k, J, 12) raw features, the first k frames, are held while the rest is generated (continuation)."""
    requests = [dict(spec=spec, prompt=p, seed=seed, loop=loop, prefix=prefix, props=props, prop_joints=prop_joints)
                for p in prompts]
    return generate_batch(model, meta, stats, requests, frames=frames, cfg=cfg, steps=steps, device=device,
                          text_cache=text_cache)


def generate_batch(model: FlowT2, meta: dict, stats: dict, requests: list[dict], *, frames: int = 60, cfg: float = 3.0,
                   steps: int | None = None, device: str = "cuda", text_cache: dict | None = None,
                   max_batch: int = 64, early_cfg: float | None = None) -> list[np.ndarray]:
    """Features (frames, J, 12) for each request (``spec``, ``prompt``, ``seed``, optional ``loop``, ``prefix``,
    ``props``, ``prop_joints``), sampled together: requests on one rig with the same inputs' shape share a batch, and
    each starts from the noise its own seed gives a sample of one. Sampling one prompt at a time ran 80 batch-one forward
    passes per clip, so the launch overhead, not the GPU, set the exam's pace (performance pass, 9 December)."""
    text_cache = {} if text_cache is None else text_cache
    _prompt_inputs(model, meta, [(r["spec"], r["prompt"]) for r in requests], device, text_cache)
    built = [_request_batch(model, meta, stats, r["spec"], r["prompt"], frames=frames, text_cache=text_cache,
                            prop_joints=r.get("prop_joints"), loop=bool(r.get("loop", False)), prefix=r.get("prefix"),
                            props=r.get("props"), style=r.get("style"), action=r.get("action")) for r in requests]
    groups: dict[tuple, list[int]] = {}
    for n, (request, inputs) in enumerate(zip(requests, built)):
        key = tuple(sorted((k, v.shape) for k, v in inputs.items() if k != "_root"))   # items are independent
        groups.setdefault(key, []).append(n)
    results: list[np.ndarray | None] = [None] * len(requests)
    for members in groups.values():
        for chunk in (members[i:i + max_batch] for i in range(0, len(members), max_batch)):
            batch = _to_device({k: np.concatenate([built[n][k] for n in chunk]) for k in built[chunk[0]] if k != "_root"},
                               device)
            shape = (1, frames, batch["skeleton"].shape[1], CHANNELS)
            noise = torch.cat([torch.randn(shape, device=device,
                                           generator=torch.Generator(device=device).manual_seed(requests[n]["seed"]))
                               for n in chunk])
            rest_between_batches()
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                x = model.sample(batch, cfg=cfg, noise=noise, early_cfg=early_cfg, **({} if steps is None else {"steps": steps}))
            x = x.float().cpu().numpy()
            for row, n in enumerate(chunk):
                spec = requests[n]["spec"]
                features = denormalize(x[row], stats, built[n]["_root"], spec.family)
                if meta.get("root_mode", "world") != "world":            # callers always get world features
                    features = from_heading(features, built[n]["_root"], float(meta.get("fps", 30.0)))
                results[n] = features
    return results


def sample(run: Path, spec_json: Path, prompt: str, out: Path, *, frames: int = 60, cfg: float = 3.0, steps: int | None = None,
           seed: int = 0, device: str = "cuda", prop_joints: list[str] | None = None, checkpoint: str | None = None,
           loop: bool = False) -> dict:
    from text2model_forge.articulation.contracts import ArticulationSpec

    from .features import features_to_clip

    model, meta, stats, path = load_generator(run, checkpoint, device)
    spec = ArticulationSpec.model_validate_json(spec_json.read_text(encoding="utf-8"))
    features = generate(model, meta, stats, spec, [prompt], frames=frames, cfg=cfg, steps=steps, seed=seed,
                        device=device, prop_joints=prop_joints, loop=loop)[0]
    clip = features_to_clip(spec, features, name=prompt[:60], source=f"forge-t2:{path.name}",
                            licence=meta["licence"]["use"])
    clip.save(out)
    return {"clip": str(out), "checkpoint": path.name, "frames": clip.frames}


def _training_arguments(command: argparse.ArgumentParser, name: str) -> None:
    command.add_argument("--cache", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--steps", type=int, default=200000 if name == "t2" else 40000)
    command.add_argument("--batch", type=int, default=8 if name == "t2" else 32)
    command.add_argument("--lr", type=float, default=2e-4)
    command.add_argument("--warmup-steps", type=int, help="steps to reach the base LR (default: 5%% of total, capped at 2000)")
    command.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine")
    command.add_argument("--save-every", type=int, default=2000)
    command.add_argument("--eval-every", type=int, help="validation-loss interval (manifest caches; default: save interval)")
    command.add_argument("--log-every", type=int, default=100)
    command.add_argument("--resume", action="store_true")
    command.add_argument("--max-tokens", type=int, default=120_000,
                         help="cap on clips x frames x joints per batch (bounds peak memory)")
    command.add_argument("--min-free-gib", type=float, default=12.0,
                         help="wait while the GPU has less free memory than this (shared card)")
    command.add_argument("--memory-cap-gib", type=float, default=26.0,
                         help="PyTorch memory cap; above it the trainer gets out-of-memory instead of spilling to RAM")
    command.add_argument("--max-temp", type=float, default=83.0, help="wait while the GPU is at or above this (C)")
    command.add_argument("--min-disk-gib", type=float, default=50.0, help="wait while free disk is below this")
    command.add_argument("--require-manifest-split", action="store_true",
                         help="refuse any cache not built by cache-manifest")
    command.add_argument("--dim", type=int, default=384 if name == "t2" else 256)
    command.add_argument("--depth", type=int, default=8 if name == "t2" else 4)
    command.add_argument("--heads", type=int, default=6 if name == "t2" else 4)
    if name == "t2":
        command.add_argument("--root-loss-weight", type=float, default=0.0,
                             help="weight of the separate root translation loss")
        command.add_argument("--uniform-timestep-fraction", type=float, default=0.0,
                             help="fraction of flow timesteps sampled uniformly instead of logit-normal")
        command.add_argument("--predict", choices=("velocity", "clean"), default="velocity",
                             help="what the network outputs: the flow's velocity, or the clean motion")
        command.add_argument("--time-mean", type=float, default=0.0, help="centre of the bell curve of flow times (logit)")
        command.add_argument("--time-sd", type=float, default=1.0, help="width of the bell curve of flow times (logit)")
        command.add_argument("--accel-loss", type=float, default=0.0,
                             help="weight of the frame-to-frame acceleration term on the clean-sample estimate")
        command.add_argument("--v2", action="store_true",
                             help="T2 v2: prompt tokens, family token, loop flag, known frames, joint dropout "
                                  "(needs `embed-tokens` on the cache)")
        command.add_argument("--loop-loss-weight", type=float, default=0.0, help="v2: weight of the loop seam loss")
        command.add_argument("--joint-budget", type=int, default=64, help="v2: joints a training item keeps")
        command.add_argument("--persona-probability", type=float,
                             help="how often a persona caption replaces a row's own (default 0.5; 0 trains without)")
        command.add_argument("--prop-dropout", type=float,
                             help="v2: how often a training item's held items are hidden (default 0.3; 1 trains without)")
        command.add_argument("--paired-props", action="store_true", help="v2: learn a separate token for each category and hand pair")
        command.add_argument("--known-probability", type=float, default=0.3,
                             help="v2: share of training windows given a known first part to continue from")


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.train")
    commands = parser.add_subparsers(dest="command", required=True)
    manifest_cmd = commands.add_parser("cache-manifest", help="build a cache from a ready_for_training dataset (CPU)")
    manifest_cmd.add_argument("--dataset", type=Path, required=True)
    manifest_cmd.add_argument("--cache", type=Path, required=True)
    manifest_cmd.add_argument("--actions", help="comma-separated subset of the dataset's actions")
    manifest_cmd.add_argument("--retarget-per-window", type=int, default=2,
                              help="Forge humanoid copies per window (0 keeps only the dataset's own skeletons)")
    manifest_cmd.add_argument("--no-native", action="store_true", help="keep only the Forge-rig copies")
    manifest_cmd.add_argument("--separate-root-stats", action="store_true")
    manifest_cmd.add_argument("--family-root-stats", action="store_true",
                              help="T2 v2: root statistics per skeleton family (implies --separate-root-stats)")
    manifest_cmd.add_argument("--text-tokens", action="store_true", help="T2 v2: also cache CLIP's per-token prompt states")
    manifest_cmd.add_argument("--screen", action="store_true",
                              help="drop rows whose own motion fails the exam check for their label (counted)")
    tokens_cmd = commands.add_parser("embed-tokens", help="add CLIP's per-token prompt states to an existing cache (T2 v2)")
    tokens_cmd.add_argument("--cache", type=Path, required=True)
    cache_cmd = commands.add_parser("cache", help="research cache from UniML3D with a random skeleton split")
    cache_cmd.add_argument("--uniml3d", type=Path, required=True)
    cache_cmd.add_argument("--cache", type=Path, required=True)
    cache_cmd.add_argument("--datasets", required=True, help="comma-separated UniML3D subsets, e.g. objaverse")
    cache_cmd.add_argument("--limit", type=int)
    for name in ("t2", "t3"):
        _training_arguments(commands.add_parser(name), name)
    t1_data = commands.add_parser("t1-data", help="convert Articulation-XL2.0 into T1 records (CPU)")
    t1_data.add_argument("--axl", type=Path, required=True)
    t1_data.add_argument("--out", type=Path, required=True)
    t1_data.add_argument("--limit", type=int)
    t1_cmd = commands.add_parser("t1", help="train the anatomy model")
    t1_cmd.add_argument("--data", type=Path, required=True)
    t1_cmd.add_argument("--out", type=Path, required=True)
    t1_cmd.add_argument("--steps", type=int, default=60000)
    t1_cmd.add_argument("--batch", type=int, default=8)
    t1_cmd.add_argument("--device", default="cuda")
    t1_cmd.add_argument("--min-free-gib", type=float, default=12.0)
    t3_data = commands.add_parser("t3-data")
    t3_data.add_argument("--cache", type=Path, required=True)
    t3_data.add_argument("--per-clip", type=int, default=3)
    t3_data.add_argument("--limit", type=int, default=6000)
    sample_cmd = commands.add_parser("sample")
    sample_cmd.add_argument("--run", type=Path, required=True)
    sample_cmd.add_argument("--spec", type=Path, required=True)
    sample_cmd.add_argument("--prompt", required=True)
    sample_cmd.add_argument("--out", type=Path, required=True)
    sample_cmd.add_argument("--checkpoint", help="latest (default), best, or an ema_*.pt file")
    sample_cmd.add_argument("--frames", type=int, default=60)
    sample_cmd.add_argument("--cfg", type=float, default=3.0)
    sample_cmd.add_argument("--seed", type=int, default=0)
    sample_cmd.add_argument("--prop-joint", action="append", default=[])
    sample_cmd.add_argument("--loop", action="store_true", help="v2 models: ask for a window that closes into a loop")
    args = parser.parse_args()
    if args.command == "cache-manifest":
        from .manifest import build_cache_from_manifest

        actions = [a.strip() for a in args.actions.split(",")] if args.actions else None
        build_cache_from_manifest(args.dataset, args.cache, actions=actions,
                                  retarget_per_window=args.retarget_per_window, native=not args.no_native,
                                  screen=args.screen)
        compute_stats(args.cache, separate_root=args.separate_root_stats, family_root=args.family_root_stats)
        embed_cache(args.cache, tokens=args.text_tokens)
    elif args.command == "embed-tokens":
        add_token_states(args.cache)
    elif args.command == "cache":
        index = build_cache(args.uniml3d, args.cache, datasets=tuple(d.strip() for d in args.datasets.split(",")),
                            limit=args.limit)
        print(f"cached {len(index['clips'])} clips, skipped {index['skipped']}")
        compute_stats(args.cache)
        embed_cache(args.cache)
    elif args.command in {"t2", "t3"}:
        train(args.command, args.cache, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
              save_every=args.save_every, resume=args.resume, dim=args.dim, depth=args.depth, heads=args.heads,
              warmup_steps=args.warmup_steps, log_every=args.log_every, max_tokens=args.max_tokens,
              min_free_gib=args.min_free_gib, root_loss_weight=getattr(args, "root_loss_weight", 0.0),
              uniform_timestep_fraction=getattr(args, "uniform_timestep_fraction", 0.0), schedule=args.schedule,
              eval_every=args.eval_every, require_manifest_split=args.require_manifest_split,
              memory_cap_gib=args.memory_cap_gib, max_temp=args.max_temp, min_disk_gib=args.min_disk_gib,
              v2=getattr(args, "v2", False), loop_loss_weight=getattr(args, "loop_loss_weight", 0.0),
              joint_budget=getattr(args, "joint_budget", 64), known_probability=getattr(args, "known_probability", 0.3),
              persona_probability=getattr(args, "persona_probability", None), prop_dropout=getattr(args, "prop_dropout", None),
              paired_props=getattr(args, "paired_props", False), predicts=getattr(args, "predict", "velocity"),
              time_mean=getattr(args, "time_mean", 0.0), time_sd=getattr(args, "time_sd", 1.0),
              acceleration_loss_weight=getattr(args, "accel_loss", 0.0))
    elif args.command == "t1-data":
        from text2model_forge.learn.anatomy_data import convert_articulation_xl

        print(convert_articulation_xl(args.axl, args.out, limit=args.limit))
    elif args.command == "t1":
        from .t1 import train_t1

        train_t1(args.data, args.out, steps=args.steps, batch_size=args.batch, device=args.device, min_free_gib=args.min_free_gib)
    elif args.command == "t3-data":
        build_t3_data(args.cache, per_clip=args.per_clip, limit=args.limit)
    else:
        print(json.dumps(sample(args.run, args.spec, args.prompt, args.out, frames=args.frames, cfg=args.cfg, seed=args.seed,
                                prop_joints=args.prop_joint, checkpoint=args.checkpoint, loop=args.loop)))


if __name__ == "__main__":
    main()
