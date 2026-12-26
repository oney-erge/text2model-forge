"""A running trainer waits for the machine's hold file, and sheds power faster when far over its target."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

import forge_motion.train as T  # noqa: E402
from forge_motion.train import PowerHold, _wait_reason  # noqa: E402

FREE = dict(min_free_gib=0.0, max_temp=0.0, min_disk_gib=0.0, device="cpu")


def test_a_running_job_waits_while_the_machines_hold_file_exists(tmp_path, monkeypatch) -> None:
    # 19 December: the GPU guard wrote its PAUSE while a T2 run was going; only new processes waited for it.
    held = tmp_path / "guard" / "PAUSE"
    held.parent.mkdir()
    monkeypatch.setenv("FORGE_HOLD_FILE", str(held))
    assert _wait_reason(tmp_path, **FREE) is None
    held.write_text("gpu-guard: mean power 453 W over 298 s", encoding="utf-8")
    assert "held by" in _wait_reason(tmp_path, **FREE)
    monkeypatch.delenv("FORGE_HOLD_FILE")
    assert _wait_reason(tmp_path, **FREE) is None


def test_the_power_hold_reaches_a_long_idle_within_a_few_readings_when_far_over() -> None:
    near, far = PowerHold(440.0), PowerHold(440.0)
    assert [near.update(470.0) for _ in range(2)] == [0.5, 1.0]
    assert [far.update(540.0) for _ in range(4)][-1] >= 14.0


def test_the_power_hold_can_idle_long_enough_to_reach_its_target() -> None:
    # 19 December: at its old limit of 30 ms a step, a compiled T2 run stayed at 453-468 W against a 440 W target.
    hold = PowerHold(440.0)
    assert max(hold.update(470.0) for _ in range(400)) == 80.0


def test_sampling_does_not_wait_when_the_machine_asks_for_nothing(monkeypatch) -> None:
    monkeypatch.delenv("FORGE_HOLD_FILE", raising=False)
    monkeypatch.delenv("FORGE_POWER_TARGET_W", raising=False)
    monkeypatch.setattr(T.time, "sleep", lambda s: pytest.fail("a user's request waited"))
    monkeypatch.setattr(T, "gpu_power_mean", lambda window: pytest.fail("the product started a power reader"))
    assert T.rest_between_batches() == 0.0


def test_sampling_waits_for_the_hold_file_and_for_the_power_to_come_down(tmp_path, monkeypatch) -> None:
    # 20 December: the critic's sample maker drew 565 W for 25 minutes and ignored the guard's pause.
    held = tmp_path / "PAUSE"
    held.write_text("gpu-guard: mean power 458 W over 270 s", encoding="utf-8")
    monkeypatch.setenv("FORGE_HOLD_FILE", str(held))
    monkeypatch.setenv("FORGE_POWER_TARGET_W", "425")
    readings = [560.0, 500.0, 440.0, 420.0]
    naps: list[str] = []

    def nap(seconds: float) -> None:
        naps.append("held" if held.exists() else "power")
        if len(naps) == 2:
            held.unlink()                                   # the guard lifts its pause
        elif not held.exists():
            readings.pop(0)

    monkeypatch.setattr(T.time, "sleep", nap)
    monkeypatch.setattr(T, "gpu_power_mean", lambda window: readings[0])
    said: list[str] = []
    T.rest_between_batches(log=said.append)
    assert naps == ["held", "held", "power", "power", "power"] and readings == [420.0]
    assert len(said) == 1 and "held by" in said[0]


def test_every_sampled_batch_starts_at_the_safe_point(monkeypatch) -> None:
    import types

    import numpy as np

    rests: list[int] = []
    monkeypatch.setattr(T, "rest_between_batches", lambda: rests.append(1))
    monkeypatch.setattr(T, "_prompt_inputs", lambda *a, **k: None)
    monkeypatch.setattr(T, "_request_batch", lambda *a, **k: {"skeleton": np.zeros((1, 3, 4), np.float32), "_root": 0})
    monkeypatch.setattr(T, "denormalize", lambda x, stats, root, family: x)
    model = types.SimpleNamespace(sample=lambda batch, cfg, noise, early_cfg=None: noise)
    spec = types.SimpleNamespace(family="humanoid")
    requests = [dict(spec=spec, prompt="a walk", seed=n) for n in range(5)]
    out = T.generate_batch(model, {"root_mode": "world"}, {}, requests, frames=4, device="cpu", max_batch=2)
    assert len(out) == 5 and len(rests) == 3
