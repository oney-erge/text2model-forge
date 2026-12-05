from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..schemas import StrictModel
from .sources import SOURCES

Bucket = Literal["commercial", "research", "excluded"]

_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class SourceFileSpec:
    path: Path | str
    url: str


class SourceFileRecord(StrictModel):
    url: str
    path: str
    retrieved_at: str
    bytes: int
    sha256: str


class SourceRecord(StrictModel):
    source_id: str
    files: list[SourceFileRecord] = Field(default_factory=list)
    terms_url: str = ""
    terms_quote: str = ""
    licence: str
    bucket: Bucket
    attribution: str = ""
    notes: str = ""


@dataclass(frozen=True)
class CmuTrialRecord:
    subject: str
    trial: str
    description: str
    frame_rate: float


@dataclass(frozen=True)
class AccadTakeRecord:
    source_zip: str
    filename: str
    take_id: str
    performer_id: str
    action_description: str


_CMU_SUBJECT_RE = re.compile(r"Subject\s*#\s*(\d+)(?:\s*\(([^)]*)\))?", re.IGNORECASE)
_CMU_ROW_RE = re.compile(r"<TR[^>]*>(.*?)</TR>", re.IGNORECASE | re.DOTALL)
_CMU_CELL_RE = re.compile(r"<TD[^>]*>(.*?)</TD>", re.IGNORECASE | re.DOTALL)
_NUMERIC_RE = re.compile(r"\d+(?:\.\d+)?")


def _plain_text(value: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def parse_cmu_trial_index(path: Path | str) -> list[CmuTrialRecord]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    subjects = [
        (int(match.group(1)), (match.group(2) or "").strip(), match.start())
        for match in _CMU_SUBJECT_RE.finditer(text)
    ]
    records: list[CmuTrialRecord] = []

    for index, (subject_number, subject_label, start) in enumerate(subjects):
        end = subjects[index + 1][2] if index + 1 < len(subjects) else len(text)
        for row in _CMU_ROW_RE.finditer(text[start:end]):
            cells = [_plain_text(cell) for cell in _CMU_CELL_RE.findall(row.group(1))]
            if len(cells) < 8 or not cells[1].isdigit():
                continue
            numeric = [cell for cell in cells if _NUMERIC_RE.fullmatch(cell)]
            if not numeric:
                continue
            description = cells[2] if len(cells) > 2 else ""
            if not description and subject_label:
                description = subject_label
            records.append(
                CmuTrialRecord(
                    subject=f"{subject_number:02d}",
                    trial=f"{int(cells[1]):02d}",
                    description=description,
                    frame_rate=float(numeric[-1]),
                )
            )

    return records


def write_cmu_trial_index_csv(path: Path | str, records: Iterable[CmuTrialRecord]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "trial", "description", "frame_rate"])
        for record in records:
            writer.writerow([record.subject, record.trial, record.description, record.frame_rate])


def _action_description(name: str) -> str:
    spaced = re.sub(r"(?<!^)(?=[A-Z])", " ", name).replace("_", " ")
    return " ".join(spaced.split()).strip()


def parse_accad_bvh_takes(source_dir: Path | str) -> list[AccadTakeRecord]:
    root = Path(source_dir)
    records: list[AccadTakeRecord] = []
    for archive in sorted(root.glob("*_bvh.zip")):
        with zipfile.ZipFile(archive) as archive_file:
            for member in archive_file.namelist():
                path = Path(member)
                if path.suffix.lower() != ".bvh":
                    continue
                stem = path.stem
                match = re.match(r"(Female\d+|Male\d+|Camper\d+)", stem, re.IGNORECASE)
                performer = match.group(0) if match else ""
                remainder = stem[len(performer) + 1:] if performer and len(stem) > len(performer) else stem
                records.append(
                    AccadTakeRecord(
                        source_zip=archive.name,
                        filename=path.name,
                        take_id=stem,
                        performer_id=performer.lower(),
                        action_description=_action_description(remainder),
                    )
                )
    return records


def write_accad_takes_csv(path: Path | str, records: Iterable[AccadTakeRecord]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_zip", "filename", "take_id", "performer_id", "action_description"])
        for record in records:
            writer.writerow([
                record.source_zip,
                record.filename,
                record.take_id,
                record.performer_id,
                record.action_description,
            ])


def write_forge_source(
    source_dir: Path | str,
    source_id: str,
    files: Iterable[SourceFileSpec | tuple[Path | str, str]],
    *,
    terms_quote: str | None = None,
    terms_url: str | None = None,
    licence: str | None = None,
    bucket: Bucket | None = None,
    attribution: str | None = None,
    notes: str | None = None,
) -> SourceRecord:
    registry = SOURCES.get(source_id)
    if registry is None:
        raise ValueError(f"unregistered source: {source_id}")

    file_records: list[SourceFileRecord] = []
    for file in files:
        spec = file if isinstance(file, SourceFileSpec) else SourceFileSpec(file[0], file[1])
        path = Path(spec.path)
        if not path.is_file():
            raise FileNotFoundError(f"source file does not exist: {path}")
        retrieved_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        file_records.append(
            SourceFileRecord(
                url=spec.url,
                path=str(path),
                retrieved_at=retrieved_at,
                bytes=path.stat().st_size,
                sha256=_sha256(path),
            )
        )

    record = SourceRecord(
        source_id=source_id,
        files=file_records,
        terms_url=terms_url if terms_url is not None else registry.terms_url,
        terms_quote=terms_quote if terms_quote is not None else registry.licence,
        licence=licence if licence is not None else registry.licence,
        bucket=bucket if bucket is not None else registry.use,
        attribution=attribution if attribution is not None else registry.attribution,
        notes=notes if notes is not None else registry.notes,
    )
    output_path = Path(source_dir) / "FORGE_SOURCE.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return record
