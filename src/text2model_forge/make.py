"""``text2model-forge make``: one line from a brief (or an image) to a finished, reviewable asset bundle.

It creates a run with the same settings Studio would, drives it on the calling thread, shows live progress, and
stops at any gate the autonomy level reserves for a person: asking at the terminal when there is one, otherwise
exiting with a code that says so. A run is always resumable (``make --resume RUN_ID``) and always opens in Studio.
"""
from __future__ import annotations

import secrets
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence, Any, Callable, TextIO

from .autonomy import release_status
from .requirements import summarize
from .export_bundle import NothingToExport, export_bundle
from .settings import resolve_settings, studio_overrides
from .studio_models import StudioRun, StudioStageState
from .studio_pipeline import StudioCoordinator
from .studio_store import StudioStore

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_SETUP = 2
EXIT_NEEDS_HUMAN = 3

# The brief for a picture given without words, so every interface starts the same project from it.
DEFAULT_IMAGE_BRIEF = "Recreate the main subject of the reference image as a game-ready 3D asset, keeping its design."


def new_run_id() -> str:
    return f"asset-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def build_overrides(
    *,
    profile: str,
    autonomy: int | None,
    optimizer: bool | None,
    animate: list[str] | None,
    intended_use: str | None,
    must_have: str | None,
    extra: dict[str, Any] | None = None,
    motions: list[str] | None = None,
    geometry: str | None = None,
    rig: str | None = None,
    motion_model: str | None = None,
    sprites: bool = False,
) -> dict[str, Any]:
    """The settings Studio's New Project form would build, plus the options ``make`` adds on top. ``geometry`` is this
    run's image-to-3D backend (a worker of this machine, e.g. ``trellis2.4b``); the machine's default is not changed."""
    overrides = studio_overrides(resolve_settings(profile=profile))
    overrides["profile"] = profile
    if autonomy is not None:
        overrides["autonomy"] = {**overrides.get("autonomy", {}), "level": autonomy}
    if optimizer is not None:
        overrides["optimizer"] = {**overrides.get("optimizer", {}), "enabled": optimizer}
    features = [must_have.strip()] if must_have and must_have.strip() else []
    if animate:
        features.append("Animation clips required: " + ", ".join(animate) + ".")
    overrides["must_have_features"] = " ".join(features) or None
    if motions:
        overrides["motion_requests"] = [m.strip() for m in motions if m and m.strip()]
    overrides["intended_use"] = intended_use or None
    overrides.update(extra or {})
    if geometry:
        parameters = {stage: dict(values) for stage, values in (overrides.get("stage_parameters") or {}).items()}
        parameters["D2"] = {**parameters.get("D2", {}), "backend": geometry, "worker_id": geometry}
        overrides["stage_parameters"] = parameters
    if rig:                                   # where the rig's joints come from: "proportions" or a learned rigger
        parameters = {stage: dict(values) for stage, values in (overrides.get("stage_parameters") or {}).items()}
        parameters["D4"] = {**parameters.get("D4", {}), "landmarks": rig}
        overrides["stage_parameters"] = parameters
    if motion_model:                          # a trained T2 run folder: its samples join the library and captured motion
        parameters = {stage: dict(values) for stage, values in (overrides.get("stage_parameters") or {}).items()}
        parameters["D7"] = {**parameters.get("D7", {}), "motion_model_run": str(motion_model)}
        overrides["stage_parameters"] = parameters
    # A character is delivered as its GLB. Directional sprite sheets are a second product and the slowest step of a make
    # (46 seconds to 6 minutes, 18 December): only on request.
    parameters = {stage: dict(values) for stage, values in (overrides.get("stage_parameters") or {}).items()}
    parameters["D9"] = {**parameters.get("D9", {}), "sprites": "on" if sprites else "off"}
    overrides["stage_parameters"] = parameters
    return overrides


@dataclass
class MakeResult:
    run_id: str
    exit_code: int
    state: str
    stage: str
    message: str
    bundle: Path | None = None
    glb: Path | None = None


class ProgressPrinter:
    """Live one-line progress on a terminal; one line per change when output is piped."""

    def __init__(self, stream: TextIO, store: StudioStore, run_id: str) -> None:
        self.stream = stream
        self.store = store
        self.run_id = run_id
        self.tty = bool(getattr(stream, "isatty", lambda: False)())
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="make-progress", daemon=True)
        self._last = ""
        self._started = time.monotonic()
        self._line_open = False
        self._width = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._finish_line()

    def _finish_line(self) -> None:
        if self._line_open:
            self.stream.write("\n")
            self.stream.flush()
            self._line_open = False

    def _loop(self) -> None:
        while not self._stop.wait(0.4):
            try:
                self.render(self.store.load(self.run_id))
            except Exception:
                continue

    @staticmethod
    def overall(run: StudioRun) -> tuple[int, int]:
        applicable = [stage for stage in run.stages if stage.applicable]
        done = sum(1 for stage in applicable if stage.state in {"approved", "skipped"})
        return done, len(applicable)

    def render(self, run: StudioRun) -> None:
        stage = run.stage(run.current_stage)
        done, total = self.overall(run)
        elapsed = int(time.monotonic() - self._started)
        width = 24
        fraction = (done + (stage.progress if stage.state == "running" else 0)) / max(1, total)
        filled = max(0, min(width, int(fraction * width)))
        bar = "#" * filled + "-" * (width - filled)
        attempt = f" attempt {stage.iteration}" if stage.iteration > 1 else ""
        gpu = f" | GPU {stage.gpu_used_gb:.1f}/{stage.gpu_total_gb:.0f} GB" if stage.gpu_total_gb and stage.state == "running" else ""
        detail = stage.message[:70]
        line = f"[{bar}] {int(fraction * 100):3d}% {stage.stage_id} {stage.label}{attempt} ({stage.state}) {detail}{gpu} {elapsed // 60}:{elapsed % 60:02d}"
        if self.tty:
            # A carriage return plus padding rather than an ANSI erase: legacy Windows consoles print the escape raw.
            text = line[:150]
            self.stream.write("\r" + text.ljust(max(len(text), self._width)))
            self._width = len(text)
            self.stream.flush()
            self._line_open = True
        elif (stage.stage_id, stage.state, stage.iteration, detail) != self._last:
            self.stream.write(line + "\n")
            self.stream.flush()
        self._last = (stage.stage_id, stage.state, stage.iteration, detail)  # type: ignore[assignment]

    def note(self, text: str) -> None:
        self._finish_line()
        self.stream.write(text + "\n")
        self.stream.flush()


def _waiting_stage(run: StudioRun) -> StudioStageState | None:
    return next((stage for stage in run.stages if stage.state == "awaiting_review"), None)


def describe_gate(run: StudioRun, stage: StudioStageState, store: StudioStore) -> str:
    lines = [f"{stage.stage_id} {stage.label} is waiting for you ({run.autonomy.level_name} autonomy)."]
    review = stage.qwen_reviews[-1] if stage.qwen_reviews else None
    if review is not None:
        lines.append(f"  AI judge ({review.confidence:.2f} confidence): {review.summary}")
        for issue in review.issues[:3]:
            lines.append(f"    - {issue}")
    recommended = review.recommended_evidence_id if review else None
    for item in stage.evidence:
        if item.metrics.get("selectable") is True:
            mark = "  <- recommended" if item.evidence_id == recommended else ""
            try:
                where = store.artifact_path(run.run_id, item.relative_path)
            except FileNotFoundError:
                where = item.relative_path
            lines.append(f"  {item.evidence_id}: {where}{mark}")
    for proposal in stage.optimizer_proposals[-1:]:
        lines.append(f"  Optimizer would try {proposal.get('operation_id')}: {proposal.get('diagnosis', '')[:120]}")
    return "\n".join(lines)


def prompt_for_gate(
    run: StudioRun, stage: StudioStageState, store: StudioStore, *, ask: Callable[[str], str], tell: Callable[[str], None]
) -> bool:
    """Ask at the terminal. Returns True if a decision was recorded, False to leave the gate for Studio."""
    tell(describe_gate(run, stage, store))
    review = stage.qwen_reviews[-1] if stage.qwen_reviews else None
    recommended = review.recommended_evidence_id if review else None
    selectable = [item.evidence_id for item in stage.evidence if item.metrics.get("selectable") is True]
    can_approve = recommended in selectable or len(selectable) == 1
    options = ("[a]pprove" if can_approve else "") + "  [r]eject with a comment  [s]kip to Studio  [q]uit"
    while True:
        answer = ask(f"{options}\n> ").strip().lower()
        if answer in {"a", "approve"} and can_approve:
            evidence_id = recommended if recommended in selectable else selectable[0]
            store.decide(run.run_id, stage.stage_id, "approve", "Approved from the terminal.", evidence_id)
            return True
        if answer in {"r", "reject"}:
            comment = ask("What should change? ").strip()
            if comment:
                store.decide(run.run_id, stage.stage_id, "reject", comment, None)
                return True
            tell("A rejection needs a comment so the next attempt knows what to improve.")
            continue
        if answer in {"s", "skip", "q", "quit"}:
            return False
        tell("Please answer a, r, s or q.")


def make_asset(
    *,
    store: StudioStore,
    coordinator: StudioCoordinator,
    description: str | None = None,
    run_id: str | None = None,
    resume: bool = False,
    max_run_minutes: float | None = None,
    overrides: dict[str, Any] | None = None,
    image: Path | None = None,
    out: Path | None = None,
    stream: TextIO | None = None,
    ask: Callable[[str], str] | None = None,
    interactive: bool | None = None,
) -> MakeResult:
    stream = stream or sys.stderr
    tell = lambda text: (stream.write(text + "\n"), stream.flush())  # noqa: E731
    interactive = (hasattr(sys.stdin, "isatty") and sys.stdin.isatty()) if interactive is None else interactive
    ask = ask or input

    if resume:
        if not run_id:
            raise ValueError("--resume needs a run id")
        run = store.load(run_id)
        if max_run_minutes is not None:
            run = store.set_run_budget(run_id, max_run_minutes)
    else:
        if not description or len(description.strip()) < 20:
            raise ValueError("describe the asset in at least 20 characters")
        overrides = dict(overrides or {})
        missing = coordinator.missing_services(overrides)
        if missing:
            lines = ["Local AI services are not ready:"] + [f"  - {item['name']}: {item['remedy']}" for item in missing]
            return MakeResult("", EXIT_SETUP, "not_started", "", "\n".join(lines))
        run_id = run_id or new_run_id()
        if image is not None:
            if not Path(image).is_file():
                raise FileNotFoundError(f"image not found: {image}")
            overrides["source_image"] = reference_image_name(image)
        run = store.create(run_id, description, overrides)
        if image is not None:
            # Only after create(), which refuses a run folder that already exists.
            store_reference_image(store, run_id, image)
    assert run_id is not None
    tell(f"Run {run_id}  (open it any time:  text2model-forge studio --workspace {store.workspace})")
    printer = ProgressPrinter(stream, store, run_id)
    printer.start()
    try:
        while True:
            coordinator.run_to_stop(run_id)
            run = store.load(run_id)
            if run.state == "awaiting_review":
                stage = _waiting_stage(run)
                if stage is not None and interactive:
                    printer.stop()
                    answered = prompt_for_gate(run, stage, store, ask=ask, tell=tell)
                    printer = ProgressPrinter(stream, store, run_id)
                    printer.start()
                    if answered:
                        continue
                printer.stop()
                where = f"{stage.stage_id} {stage.label}" if stage else run.current_stage
                return MakeResult(
                    run_id, EXIT_NEEDS_HUMAN, run.state, run.current_stage,
                    f"Waiting for a decision at {where}. Decide in Studio, or: text2model-forge studio decide --run-id {run_id} "
                    f"--stage-id {run.current_stage} --decision approve; then: text2model-forge make --resume {run_id}",
                )
            break
    finally:
        printer.stop()

    run = store.load(run_id)
    stage = run.stage(run.current_stage)
    if run.state == "completed":
        return _finish(store, run, out, tell)
    reason = f"{stage.stage_id} failed: {(stage.error or stage.message)[:400]}" if run.state == "failed" else (
        stage.message or f"Stopped at {run.current_stage}."
    )
    bundle, glb, note = _partial_bundle(store, run, out)
    return MakeResult(
        run_id, EXIT_FAILED, run.state, run.current_stage,
        f"{reason}{note}\nThe run is kept: open it in Studio, or continue with: text2model-forge make --resume {run_id}",
        bundle=bundle, glb=glb,
    )


def _partial_bundle(store: StudioStore, run: StudioRun, out: Path | None) -> tuple[Path | None, Path | None, str]:
    """A run that stops before the end still has work worth keeping: write the best geometry and the run report.

    The manifest marks the model ``geometry_only`` (not a delivered asset) and the approval block says why, so a partial
    bundle cannot be mistaken for a finished one.
    """
    if out is None:
        return None, None, ""
    out = Path(out)
    bundle = out.with_suffix(".bundle") if out.suffix.lower() == ".glb" else out
    try:
        manifest = export_bundle(store, run.run_id, bundle)
    except (NothingToExport, FileExistsError, OSError) as exc:
        return None, None, f"\nNo partial bundle was written ({exc})."
    glb = bundle / manifest["model"]["file"]
    if out.suffix.lower() == ".glb":
        out.write_bytes(glb.read_bytes())
        glb = out
    quality = manifest["model"]["quality"]
    return bundle, glb, (
        f"\nPartial bundle ({'geometry only, not a delivered asset' if quality == 'geometry_only' else quality}) with the run report: {bundle}"
    )


def reference_image_name(image: Path) -> str:
    """Where a run keeps the picture it started from, relative to the run folder."""
    return f"source/reference{Path(image).suffix.lower() or '.png'}"


def store_reference_image(store: StudioStore, run_id: str, image: Path) -> None:
    """Copy the user's picture into an existing run so the run is self-contained."""
    target = store.run_root(run_id) / reference_image_name(image)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(Path(image).read_bytes())


def _finish(store: StudioStore, run: StudioRun, out: Path | None, tell: Callable[[str], None]) -> MakeResult:
    status = release_status(run)
    bundle = glb = None
    message = f"Done: {run.title}."
    try:
        if out is not None:
            out = Path(out)
            bundle = out.with_suffix(".bundle") if out.suffix.lower() == ".glb" else out
            manifest = export_bundle(store, run.run_id, bundle)
            if out.suffix.lower() == ".glb":
                out.parent.mkdir(parents=True, exist_ok=True)
                (out).write_bytes((bundle / manifest["model"]["file"]).read_bytes())
                glb = out
            else:
                glb = bundle / manifest["model"]["file"]
            message += f" Bundle: {bundle}"
    except NothingToExport as exc:
        message += f" (nothing to export: {exc})"
    if status["needs_attention_stages"]:
        message += f"\n  Needs attention: {', '.join(status['needs_attention_stages'])} (the AI judge shipped a best-effort result there)."
    asked = summarize(run.requirements, run.stages)
    if asked:
        unmet = [row["requirement"] for row in asked if row["latest"] != "pass"]
        message += f"\n  Your requirements: {len(asked) - len(unmet)} of {len(asked)} confirmed."
        message += f" Not confirmed: {'; '.join(unmet[:6])}." if unmet else ""
    if status["final_approved"] and not status["release_eligible"]:
        reason = str(status["reason"])
        message += f"\n  {reason[:1].upper()}{reason[1:]}: text2model-forge confirm-release {run.run_id} --by \"Your Name\""
    return MakeResult(run.run_id, EXIT_OK, run.state, run.current_stage, message, bundle=bundle, glb=glb)


PROP_ALONE = "the object alone on a plain background, whole object visible, no hand and no person."
# The bone each carried item rides, by the side it is carried on (one table for make, delivery and motion).
from .articulation.sides import PROP_BONES  # noqa: E402


def prop_folder(out: Path | None, workspace: Path, prop_id: str) -> Path:
    """Where a prop made apart is bundled: beside the character's bundle (``<out>-props/``), never inside it. The bundle
    writer owns its folder and refuses one that already holds files; the first knight made with props apart was made to
    the end and then lost his bundle to that (19 December)."""
    return (Path(out).with_name(Path(out).name + "-props") / prop_id) if out else Path(workspace) / "props" / prop_id


# What a weapon or shield can plausibly be made of; a character's cloth or leather is not (a wooden bow "of cloth").
_HARD_MATERIALS = ("steel", "iron", "metal", "bronze", "silver", "gold", "wood", "bone", "stone")


def prop_brief(description: str, materials: Sequence[str] = ()) -> str:
    """What to make for a carried item: its own words without how it is carried ("A longsword held in the right hand."
    -> "A longsword"), its owner's hard material when it names none, then the object alone. A prop whose own brief said
    only "a round shield" was drawn green on the green backdrop (19 December)."""
    import re

    words = re.split(r"\s+(?:held|carried|strapped|gripped|worn|slung|hanging|in (?:the|his|her|its) (?:right|left)|on (?:the|his|her|its) (?:right|left))\b",
                     description.strip().rstrip("."), maxsplit=1, flags=re.I)[0].strip(" ,")
    lower = words.lower()
    if not any(name in lower for name in (*_HARD_MATERIALS, "wooden", "golden")):
        hard = next((item.strip().lower() for item in materials if item.strip().lower() in _HARD_MATERIALS), None)
        if hard:
            words = f"{words} of {hard}"
    return f"{words}, {PROP_ALONE}"


def _wrong_shape(glb: Path | None, description: str) -> str:
    """Why the made prop cannot be its kind, or "" (also when it cannot be measured)."""
    from .articulation import props

    kind = props.kind_of(description)
    if glb is None or kind is None or not Path(glb).is_file():
        return ""
    try:
        vertices = props.read(Path(glb))[0]
        fits, why = props.kind_fit(vertices, kind)
    except Exception:          # a file that cannot be read as a mesh is not measured here; attaching it reports it
        return ""
    return "" if fits else why


def make_props_apart(compile_spec: Callable[[str], Any], make_prop: Callable[[str, str], Path | None], brief: str,
                     run_id: str, tell: Callable[[str], None] | None = None) -> list[dict[str, str]]:
    """``make --props apart``, before the character: the brief's weapons and shields, each made on its own as a static
    asset. ``compile_spec(brief)`` gives the spec (D0's own compiler); ``make_prop(run_id, brief)`` makes one prop and
    returns its GLB, or None. Returns the D9 ``props`` list: {glb, description, bone, mode} for each prop that was made
    and has a bone for its side. The character is then made with ``equipment = apart`` and this list."""
    tell = tell or (lambda text: None)
    spec = compile_spec(brief)
    from .hashing import sha256_file

    made: list[dict[str, str]] = []
    ids: set[str] = set()
    for item in getattr(spec, "equipment", []) or []:
        socket = PROP_BONES.get((item.category, item.side))
        if socket is None:
            if item.category in {"weapon", "shield"}:
                tell(f"Not made apart: {item.description} (no bone for a {item.category} on the {item.side} side)")
            continue
        prop_id = f"{run_id}-prop-{item.equipment_id}".replace("_", "-")[:60]
        if prop_id in ids:
            raise ValueError(f"Duplicate or truncated equipment run ID {prop_id}")
        ids.add(prop_id)
        tell(f"Making {item.description.rstrip('.')} on its own ({prop_id})")
        wanted = prop_brief(item.description, getattr(spec, "materials", ()) or ())
        appearance = getattr(item, "visual_requirements", [])
        if appearance:
            wanted += " Finish from the design includes " + ", ".join(dict.fromkeys(appearance)) + "."
        glb = make_prop(prop_id, wanted)
        wrong = _wrong_shape(glb, item.description)
        if wrong:                                   # made once more; the better of the two is kept, never just the last
            tell(f"The prop {item.equipment_id} is not right ({wrong}); making it again")
            again = make_prop(f"{prop_id}-again"[:64], wanted)
            if again is not None and Path(again).is_file() and not _wrong_shape(again, item.description):
                glb = again
            else:
                tell(f"The prop {item.equipment_id} is still not right; the first one is attached and may look wrong")
        if glb is None or not Path(glb).is_file():
            tell(f"The prop {item.equipment_id} was not made; the character is made without it")
            continue
        made.append({"glb": str(glb), "description": item.description, "bone": socket[0], "mode": socket[1],
                     "equipment_id": item.equipment_id, "sha256": sha256_file(Path(glb))})
    return made

