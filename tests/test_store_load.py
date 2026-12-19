"""A run being saved is never reported as unknown."""
from __future__ import annotations

import threading
import time

from text2model_forge.studio_store import StudioStore


def test_load_waits_for_a_save_in_progress_instead_of_calling_the_run_unknown(tmp_path) -> None:
    store = StudioStore(tmp_path)
    store.create("swap-v1", "A wooden stool.")
    path = store.run_root("swap-v1") / "run.json"
    result: list = []

    def load() -> None:
        try:
            result.append(store.load("swap-v1").run_id)
        except FileNotFoundError as exc:
            result.append(exc)

    with store._lock:                                  # save() holds this while it swaps the file in
        aside = path.with_suffix(".aside")
        path.rename(aside)
        reader = threading.Thread(target=load)
        reader.start()
        time.sleep(0.2)
        aside.rename(path)
    reader.join(5)
    assert result == ["swap-v1"]
