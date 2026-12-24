"""Where one curation run reads and writes (``docs/data-curation-plan.md`` section 2)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunPaths:
    """A dataset's run directory, and the run whose ``sources/`` holds its downloads.

    D1.1 writes to ``train/t2-loco-data-v1.1`` and reads D1's downloads from ``train/t2-loco-data-v1``
    (plan 7A: reuse by path, copy nothing). A run with its own downloads passes the same directory twice.
    """

    run_root: Path
    source_root: Path

    @classmethod
    def of(cls, run_root: Path | str, source_root: Path | str | None = None) -> RunPaths:
        run = Path(run_root).resolve()
        return cls(run, Path(source_root).resolve() if source_root is not None else run)

    @property
    def converted(self) -> Path:
        return self.run_root / "converted"

    @property
    def windows(self) -> Path:
        return self.run_root / "windows"

    @property
    def manifest(self) -> Path:
        return self.run_root / "manifest.jsonl"

    @property
    def sources(self) -> Path:
        return self.source_root / "sources"

    @staticmethod
    def require(run_root: Path | None) -> None:
        if run_root is None:
            raise SystemExit("curation is not configured: call text2model_forge.learn.curation.configure(run_dir)")
