"""A running trainer waits for the machine's hold file, and sheds power faster when far over its target."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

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
