"""Step 1 for D2.1's new sources (``docs/data-curation-plan.md`` 8.0a): list each source's takes, then convert them.

Sources and how each is read:

- **100STYLE** (CC BY 4.0, Zenodo 8127870): ``100STYLE/<Style>/<Style>_<Move>.bvh``, 60 fps, centimetres, a
  Holden-style skeleton (``NAME_TABLES["holden"]``). ``Frame_Cuts.csv`` trims each take to its clean part, and
  ``Dataset_List.csv`` gives the style's description for ``caption_original``.
- **BVH sets** (Edinburgh locomotion, Adult2Child, the motion-matching data, SAM): every ``.bvh`` under the source
  folder or inside its zips. Units come from ``SOURCE_UNITS`` or, when unknown, from the rest pose's size.
- **HDM05** (CC BY-SA 3.0; ``research`` until the owner's share-alike decision): ``HDM_<actor>.asf`` with
  ``HDM_<actor>_<class or scene>_<fps>.amc``, read with the CMU ASF/AMC reader.
- **AIST++** (annotations CC BY 4.0): ``keypoints3d/*.pkl`` through :mod:`text2model_forge.learn.keypoint_fit`;
  sequences in ``ignore_list.txt`` are skipped.
- **Animated game packs** (Quaternius CC0 and per-item permissive assets): every FBX, glTF or GLB through
  :mod:`text2model_forge.learn.asset_import` and headless Blender, one take per action. A pack needs a
  ``licence.json`` (rule 1.2). Non-humanoids go through :func:`canonicalize_creature`.

Every take is written as D1.1's are (``converted/<source>/<take>.npz``), and every refusal is a
``ConversionResult`` with its reason. Nothing here changes a D1.1 take.

For the reviewer (AGENTS.md, "Who Does What"): the 100STYLE name table, the units table and its size-based
fallback, the creature canonicaliser and the height check are first versions built to 8.0a, to be confirmed on
rendered takes.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, rest_world
from text2model_forge.learn.mocap_formats import MocapMotion, read_amc, read_asf, read_bvh

from . import convert as pc
from .anatomy import family_from_anatomy

# The documented skeletons of new sources -> Forge semantics. None leaves a joint unnamed.
NAME_TABLES: dict[str, dict[str, str | None]] = {
    "holden": {  # 100STYLE: Collar is the clavicle, Shoulder the upper arm, Hip the thigh
        "Hips": "pelvis", "Chest": "spine_01", "Chest2": "spine_02", "Chest3": "chest", "Chest4": None,
        "Neck": "neck", "Head": "head",
        **{f"{side}{name}": f"{semantic}_{s}" for side, s in (("Left", "l"), ("Right", "r")) for name, semantic in (
            ("Collar", "clavicle"), ("Shoulder", "upper_arm"), ("Elbow", "lower_arm"), ("Wrist", "hand"),
            ("Hip", "thigh"), ("Knee", "calf"), ("Ankle", "foot"), ("Toe", "toe"))},
    },
}
# Metres per file unit. "auto" picks the unit that makes the rest pose human-sized (see _auto_units).
SOURCE_UNITS: dict[str, float | str] = {"100style": 0.01, "edinburgh-locomotion": "auto", "adult2child": "auto",
                                        "motion-matching-env": "auto", "sam": "auto", "robomocap": "auto"}
UNIT_CANDIDATES = (0.01, 1.0, 0.001, 0.0254)
HUMAN_SIZE_M = (1.0, 2.4)          # a rest pose's largest extent (height or arm span), for _auto_units
HEIGHT_RATIO = (0.8, 1.25)         # 8.0a step 1: the motion's p95 top height over h, reported outside this range

MOVES_100STYLE = {"BR": "running backwards", "BW": "walking backwards", "FR": "running forwards",
                  "FW": "walking forwards", "ID": "standing idle", "SR": "running sideways",
                  "SW": "walking sideways", "TR1": "changing between walking, running and turning",
                  "TR2": "changing between walking, running and turning", "TR3": "changing between walking, running and turning"}
AIST_GENRES = {"BR": "break", "PO": "pop", "LO": "lock", "MH": "middle hip-hop", "LH": "LA-style hip-hop",
               "HO": "house", "WA": "waack", "KR": "krump", "JS": "street jazz", "JB": "ballet jazz"}
AIST_SITUATIONS = {"sBM": "basic", "sFM": "advanced", "sGR": "group", "sMM": "moving-camera", "sCH": "showcase"}
_HDM = re.compile(r"^HDM_(?P<actor>[a-z]{2})_(?P<body>.+)_(?P<fps>\d+)$", re.IGNORECASE)
_AIST = re.compile(r"^g(?P<genre>[A-Z]{2})_(?P<situation>s[A-Z]{2})_c\w+?_d(?P<dancer>\d+)_m\w+?_ch(?P<choreo>\d+)$")


@dataclass
class TakeRef:
    """One take of a source, before reading: where it is, what it is called and what its text says."""

    source_id: str
    take_id: str
    performer_id: str
    rig_id: str
    caption_original: str
    kind: str                                  # "bvh" | "asf_amc" | "keypoints"
    load: Callable[[], bytes]
    member: str
    fps: float | None = None
    trim: tuple[int, int] | None = None        # source frames [start, stop]
    asf: Callable[[], bytes] | None = None
    asf_member: str = ""
    names: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- reading folders and zips


def _files(root: Path, suffixes: tuple[str, ...]) -> Iterator[tuple[str, Callable[[], bytes]]]:
    """(member, loader) for files under ``root`` and inside its zips; macOS metadata is skipped."""
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        if path.suffix.lower() in suffixes:
            yield path.relative_to(root).as_posix(), path.read_bytes
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                members = [m for m in archive.namelist() if PurePosixPath(m).suffix.lower() in suffixes
                           and "__MACOSX" not in m and not PurePosixPath(m).name.startswith("._")]
            for member in sorted(members):
                yield f"{path.name}!{member}", (lambda p=path, m=member: zipfile.ZipFile(p).read(m))


def _words(stem: str) -> str:
    """'walkRightCircle4StepsRstart_01' -> 'walk right circle 4 steps rstart'; file names as plain words."""
    text = re.sub(r"[_\-.]+", " ", stem)
    text = re.sub(r"(?<=[a-z])(?=[A-Z0-9])|(?<=[0-9])(?=[A-Za-z])", " ", text)
    text = re.sub(r"\s+\d+$", "", text.strip())
    return re.sub(r"\s+", " ", text).lower()


def _csv_rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig", errors="replace"))))


# --------------------------------------------------------------------------- listings


def list_100style(root: Path) -> list[TakeRef]:
    files = dict(_files(root, (".bvh", ".csv")))
    index = {PurePosixPath(m.split("!")[-1]).name: load for m, load in files.items() if m.endswith(".csv")}
    styles = {row["Style Name"]: row for row in _csv_rows(index["Dataset_List.csv"]())} if "Dataset_List.csv" in index else {}
    cuts = {row["STYLE_NAME"]: row for row in _csv_rows(index["Frame_Cuts.csv"]())} if "Frame_Cuts.csv" in index else {}
    refs = []
    for member, load in files.items():
        if not member.endswith(".bvh"):
            continue
        style, _, move = PurePosixPath(member.split("!")[-1]).stem.rpartition("_")
        row, cut = styles.get(style, {}), cuts.get(style, {})
        start, stop = cut.get(f"{move}_START", "N/A"), cut.get(f"{move}_STOP", "N/A")
        trim = (int(start), int(stop)) if start.isdigit() and stop.isdigit() else None
        description = (row.get("Description") or "").strip().rstrip(".")
        caption = f"{_words(style)} style" + (f": {description}" if description else "") + f". {MOVES_100STYLE.get(move, move)}."
        refs.append(TakeRef("100style", f"100style-{style}_{move}", "100style-performer", "100style-performer", caption,
                            "bvh", load, member, trim=trim, names="holden",
                            extra={"style": style, "movement": move, "stochastic": row.get("Stochastic", ""),
                                   "symmetric": row.get("Symmetric", ""), "trimmed": trim is not None}))
    return refs


# The performer, where a set names it in the file and not the folder (6 December: Adult2Child keeps every adult in
# bvh/adult/, so the folder would make all adults one performer and the split rule could send every child to test).
PERFORMER_IN_NAME = {"adult2child": re.compile(r"(?:^|-)((?:adult|child)\d+)(?:-|$)", re.IGNORECASE)}


def list_bvh_folder(root: Path, source_id: str, *, names: str | None = None) -> list[TakeRef]:
    refs = []
    for member, load in _files(root, (".bvh",)):
        path = PurePosixPath(re.sub(r"\.zip!", "/", member, flags=re.IGNORECASE))   # a zip counts as a folder
        performer = path.parent.name if path.parent.name not in ("", ".") else source_id
        pattern = PERFORMER_IN_NAME.get(source_id)
        match = pattern.search(path.stem) if pattern else None
        if match:
            performer = match.group(1).lower()
        take_id = f"{source_id}-{pc._safe_id(str(path.with_suffix('')).replace('/', '-'))}"
        refs.append(TakeRef(source_id, take_id, f"{source_id}-{performer}", f"{source_id}-{performer}",
                            _words(path.stem), "bvh", load, member, names=names, extra={"folder": str(path.parent)}))
    return refs


def list_hdm05(root: Path) -> list[TakeRef]:
    files = list(_files(root, (".amc", ".asf")))
    asfs = {}
    for member, load in files:
        stem = PurePosixPath(member.split("!")[-1]).stem
        if member.lower().endswith(".asf") and (match := re.match(r"^HDM_([a-z]{2})$", stem, re.IGNORECASE)):
            asfs[match.group(1).lower()] = (member, load)
    refs = []
    for member, load in files:
        stem = PurePosixPath(member.split("!")[-1]).stem
        match = _HDM.match(stem) if member.lower().endswith(".amc") else None
        if not match:
            continue
        actor, body = match.group("actor").lower(), match.group("body")
        scene = re.fullmatch(r"\d{2}-\d{2}_\d{2}", body)
        motion_class = None if scene else re.sub(r"_\d{3}$", "", body)
        caption = f"HDM05 scene {body}" if scene else _words(motion_class)
        asf_member, asf_load = asfs.get(actor, ("", None))
        refs.append(TakeRef("hdm05", f"hdm05-{stem}", f"hdm05-{actor}", f"hdm05-{actor}", caption, "asf_amc", load, member,
                            fps=float(match.group("fps")), asf=asf_load, asf_member=asf_member,
                            extra={"actor": actor, "motion_class": motion_class, "scene": body if scene else None}))
    return refs


def list_aistpp(root: Path) -> list[TakeRef]:
    ignored: set[str] = set()
    for _, load in _files(root, (".txt",)):
        text = load().decode("utf-8", errors="replace")
        if "_ch" in text:   # ignore_list.txt: one sequence name per line
            ignored |= {line.strip() for line in text.splitlines() if line.strip()}
    refs = []
    for member, load in _files(root, (".pkl",)):
        stem = PurePosixPath(member.split("!")[-1]).stem
        match = _AIST.match(stem)
        if "keypoints3d" not in member or not match or stem in ignored:
            continue
        genre = AIST_GENRES.get(match.group("genre"), match.group("genre"))
        situation = AIST_SITUATIONS.get(match.group("situation"), "")
        caption = f"a dancer performs {situation + ' ' if situation else ''}{genre} dance moves"
        dancer = f"aistpp-d{match.group('dancer')}"
        refs.append(TakeRef("aistpp", f"aistpp-{stem}", dancer, dancer, caption, "keypoints", load, member, fps=60.0,
                            extra={"genre": genre, "situation": situation}))
    return refs


# SAM (spatial-audio-driven motion; CC BY 4.0): a person reacts to a sound. Takes are named by a 7-digit id:
# digits 0-2 the audio clip (audio.txt gives its sound class), 3 the direction, 4 the speaker, 5 the distance, 6 the
# reaction genre. The caption says the setting; the action comes from measurement (profile_d21, MEASURED_SOURCES).
SAM_SOUND = {
    "aircraft": "an aircraft overhead", "bark": "a dog barking", "bicycle bell": "a bicycle bell", "bird": "a bird singing",
    "call": "someone calling out", "cat": "a cat meowing", "church bell": "a church bell", "cough": "someone coughing",
    "crowd yell": "a crowd yelling", "drum": "a drum", "engine": "an engine running", "explosion": "an explosion",
    "fire alarm": "a fire alarm", "firework": "fireworks", "gunshot": "a gunshot", "insect": "an insect buzzing",
    "instrument": "an instrument playing", "laughter": "laughter", "music": "music playing", "phone ringing": "a phone ringing",
    "shout": "someone shouting", "sing": "someone singing", "siren": "a siren", "speech": "someone speaking",
    "thunder": "thunder", "vehicle": "a vehicle passing", "wind rain": "wind and rain",
}
SAM_DIRECTION = {"0": "in front of them", "1": "to their right", "2": "to their left", "3": "behind them"}
SAM_DISTANCE = {"0": "close by", "1": "far away"}
SAM_REACTION = {"0": " a little", "1": "", "2": " strongly"}        # insensitive, neutral, sensitive
_SAM_ID = re.compile(r"^\d{7}$")
_SAM_AUDIO_LINE = re.compile(r"^(\d{3}) (.+?) (\d+)$")


def sam_classes(audio_text: str) -> dict[str, str]:
    """audio.txt: 'NNN <sound class> <variant>' per line, blank lines between groups -> {clip id: sound class}."""
    return {m.group(1): m.group(2) for m in (_SAM_AUDIO_LINE.match(line.strip()) for line in audio_text.splitlines()) if m}


def sam_subjects(text: str) -> dict[str, str]:
    """subject_ids.txt: 'subject_N' headers, each followed by that performer's take ids -> {take id: performer}."""
    out, current = {}, None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("subject_"):
            current = line
        elif current and _SAM_ID.match(line):
            out[line] = f"sam-{current}"
    return out


def sam_caption(take_id: str, classes: dict[str, str]) -> str:
    """'a person reacts strongly to a dog barking behind them, far away' from a take's 7-digit id."""
    sound = classes.get(take_id[:3])
    phrase = SAM_SOUND.get(sound, f"the sound of {sound}") if sound else "a sound"
    return (f"a person reacts{SAM_REACTION.get(take_id[6], '')} to {phrase} {SAM_DIRECTION.get(take_id[3], 'nearby')}, "
            f"{SAM_DISTANCE.get(take_id[5], 'nearby')}")


def list_sam(root: Path) -> list[TakeRef]:
    classes, subjects, ignored = {}, {}, set()
    for member, load in _files(root, (".txt",)):
        name, text = PurePosixPath(member.split("!")[-1]).name, load().decode("utf-8", errors="replace")
        if name == "audio.txt":
            classes = sam_classes(text)
        elif name == "subject_ids.txt":
            subjects = sam_subjects(text)
        elif name == "ignore_list.txt":
            ignored = {line.strip() for line in text.splitlines() if _SAM_ID.match(line.strip())}
    refs, skipped, no_performer = [], 0, 0
    for member, load in _files(root, (".bvh",)):
        stem = PurePosixPath(member.split("!")[-1]).stem
        if not _SAM_ID.match(stem):
            continue
        if stem in ignored:            # the dataset's own list of takes with questionable motion or audio
            skipped += 1
            continue
        performer = subjects.get(stem)
        if performer is None:          # a take with no performer would be a group of its own, and could leak into test
            no_performer += 1
            continue
        refs.append(TakeRef("sam", f"sam-{stem}", performer, performer, sam_caption(stem, classes), "bvh", load, member,
                            extra={"audio_clip": stem[:3], "sound": classes.get(stem[:3], ""), "direction": SAM_DIRECTION.get(stem[3], ""),
                                   "distance": SAM_DISTANCE.get(stem[5], "")}))
    print(f"sam: {len(refs)} takes listed, {skipped} skipped (the dataset's ignore list), {no_performer} skipped (no performer in subject_ids.txt)")
    return refs


ROBOMOCAP_FPS = 120.0


def list_robomocap(root: Path) -> list[TakeRef]:
    """RoboMoCap (CC BY 4.0, registry 7 December): one take per valid episode of a session.

    Each session folder holds ``raw/mocap/Body0.bvh`` (Nokov, 120 fps), ``annotations.json`` (the task instruction and
    its episodes, in seconds on the session's mocap clock) and ``meta.json`` (the participant). Only the BVH is read:
    never the SMPL-X or MANO fits, whose body models bar training. The instruction is the caption the reading step
    labels; the participant is the performer (the split group)."""
    refs, skipped = [], {"no_bvh": 0, "invalid_episode": 0}
    for annotations in sorted(Path(root).rglob("annotations.json")):
        session = annotations.parent
        bvh = session / "raw" / "mocap" / "Body0.bvh"
        if not bvh.exists():
            skipped["no_bvh"] += 1
            continue
        note = json.loads(annotations.read_text(encoding="utf-8"))
        meta = json.loads((session / "meta.json").read_text(encoding="utf-8")) if (session / "meta.json").exists() else {}
        performer = pc._safe_id(str(meta.get("participant") or "unknown"))
        session_id = pc._safe_id(str(meta.get("session_id") or session.name))
        primitive = str(note.get("primitive") or meta.get("primitive") or "")
        for k, episode in enumerate(note.get("episodes", [])):
            if episode.get("quality", "valid") != "valid" or episode.get("t_end", 0) <= episode.get("t_start", 0):
                skipped["invalid_episode"] += 1
                continue
            instruction = re.sub(r"\s+", " ", str(episode.get("instruction") or note.get("instruction") or "")).strip()
            trim = (int(round(float(episode["t_start"]) * ROBOMOCAP_FPS)), int(round(float(episode["t_end"]) * ROBOMOCAP_FPS)))
            refs.append(TakeRef("robomocap", f"robomocap-{session_id}-{k}", f"robomocap-{performer}",
                                f"robomocap-{performer}", instruction[:400], "bvh",
                                bvh.read_bytes, bvh.relative_to(root).as_posix(), fps=ROBOMOCAP_FPS, trim=trim,
                                extra={"primitive": primitive, "session": session_id, "episode": episode.get("id")}))
    print(f"robomocap: {len(refs)} episodes listed; skipped {skipped}")
    return refs


LISTINGS: dict[str, Callable[[Path], list[TakeRef]]] = {
    "robomocap": list_robomocap,
    "100style": list_100style,
    "hdm05": list_hdm05,
    "aistpp": list_aistpp,
    "edinburgh-locomotion": lambda root: list_bvh_folder(root, "edinburgh-locomotion"),
    "adult2child": lambda root: list_bvh_folder(root, "adult2child"),
    # Same joint naming as 100STYLE's Holden skeleton (reviewer, 6 December: checked on DataEMM's a1_1.bvh).
    "motion-matching-env": lambda root: list_bvh_folder(root, "motion-matching-env", names="holden"),
    "sam": list_sam,
}


# --------------------------------------------------------------------------- reading and canonicalising


def _auto_units(path: Path) -> float | None:
    """Metres per unit: the candidate that makes the rest pose's largest extent human-sized, if exactly one does."""
    spec = read_bvh(path, scale=1.0).spec
    extent = float(np.ptp(joint_positions(rest_world(spec)), axis=0).max())
    fits = [unit for unit in UNIT_CANDIDATES if HUMAN_SIZE_M[0] <= extent * unit <= HUMAN_SIZE_M[1]]
    return fits[0] if len(fits) == 1 else None


def _trimmed(motion: MocapMotion, trim: tuple[int, int] | None) -> MocapMotion:
    if trim is None:
        return motion
    start, stop = max(0, trim[0]), min(motion.clip.frames - 1, trim[1])
    if stop - start < 2:
        raise ValueError(f"the cut {trim} leaves no motion in {motion.clip.frames} frames")
    clip = motion.clip
    cut = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[start:stop + 1],
                     root_translation=clip.root_translation[start:stop + 1],
                     translations=None if clip.translations is None else clip.translations[start:stop + 1],
                     name=clip.name, source=clip.source, licence=clip.licence)
    return MocapMotion(spec=motion.spec, clip=cut, coordinate_system=motion.coordinate_system,
                       joint_ids_by_source_name=motion.joint_ids_by_source_name)


def height_check(spec: ArticulationSpec, clip: MotionClip, h: float) -> dict[str, Any]:
    """8.0a step 1: the motion's p95 top height against h; the take is reported, not refused, outside the range."""
    top = joint_positions(clip_world(spec, clip))[:, :, 2].max(axis=1)
    ratio = float(np.percentile(top, 95) / max(h, 1e-9))
    return {"p95_top_over_h": ratio, "height_check": "ok" if HEIGHT_RATIO[0] <= ratio <= HEIGHT_RATIO[1] else "out_of_range"}


def _z_up_world_to_y_up(motion: MocapMotion) -> MocapMotion:
    """A BVH recorded in a Z-up world, turned back to BVH's Y-up; the motion unchanged if it was not one.

    Two kinds exist (reviewer, 6 December):
    - a Y-up skeleton with a +90 degree X tilt baked into the root, so the body stands along +Z (6 of Adult2Child's 17
      performers, whose bodies the gate saw upside down): the root's world rotation and translation turn by -90
      degrees about X, and child joints, which are local, do not change;
    - a skeleton that is itself Z-up, its offsets along Z (SAM): every offset turns, and every joint's rotation is
      conjugated by the same turn, so the rest pose and the motion both stand along Y. Turning the root alone left
      SAM's rest pose lying flat, and the anatomy check called all 3,009 SAM skeletons quadrupeds."""
    from text2model_forge.articulation.motion import clip_world, quat_multiply, rest_world

    clip, spec = motion.clip, motion.spec
    # Namespaced names ("Subject007:Head") reach here as "Subject007_Head".
    names = [re.split(r"[:_|]", j.joint_id)[-1].lower() for j in spec.joints]
    head = next((n for n, name in enumerate(names) if name == "head"), None)
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    if head is None or clip.frames == 0:
        return motion
    world = clip_world(spec, clip)[:: max(1, clip.frames // 120), :, :3, 3]
    up = world[:, head] - world[:, root]
    # A vote over frames, not the mean vector: a performer who bends or ducks for much of a take moves the mean head
    # forward, and the old rule (mean z above twice the mean |y|) left 7 such SAM takes lying on their side, the 7 the
    # gate then saw inverted (reviewer, 6 December: sam-0040200 is upright along Z in 82% of frames, along Y in none).
    along_z = float(np.mean(up[:, 2] > np.abs(up[:, 1])))
    along_y = float(np.mean(up[:, 1] > np.abs(up[:, 2])))
    if not (along_z >= 0.5 and along_z > along_y):
        return motion
    half = np.sqrt(0.5)
    turn, back = np.array([-half, 0.0, 0.0, half]), np.array([half, 0.0, 0.0, half])   # -90 and +90 degrees about X
    x, y, z = clip.root_translation.T.copy()
    clip.root_translation[:] = np.stack([x, z, -y], axis=1)      # (x, y, z) -> (x, z, -y)
    rest = rest_world(spec)[:, :3, 3]
    rest_up = rest[head] - rest[root]
    if rest_up[2] > abs(rest_up[1]):                              # the skeleton itself stands along Z
        clip.rotations[:] = quat_multiply(quat_multiply(np.broadcast_to(turn, clip.rotations.shape), clip.rotations),
                                          np.broadcast_to(back, clip.rotations.shape))
        joints = []
        for joint in spec.joints:
            tx, ty, tz = joint.translation
            rest_rotation = quat_multiply(quat_multiply(turn, np.asarray(joint.rotation_xyzw, dtype=np.float64)), back)
            joints.append(joint.model_copy(update={"translation": (tx, tz, -ty),
                                                   "rotation_xyzw": tuple(float(v) for v in rest_rotation)}))
        return dataclasses.replace(motion, spec=spec.model_copy(update={"joints": joints}))
    k = clip.joint_ids.index(spec.joints[root].joint_id)
    clip.rotations[:, k] = quat_multiply(np.broadcast_to(turn, clip.rotations[:, k].shape), clip.rotations[:, k])
    return motion


def _read(ref: TakeRef, tmp: Path) -> tuple[MocapMotion, float, str]:
    """The take's motion, metres per unit and its up axis."""
    data = ref.load()
    path = tmp / f"{pc._safe_id(ref.take_id)}{'.bvh' if ref.kind == 'bvh' else '.amc' if ref.kind == 'asf_amc' else '.pkl'}"
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    if ref.kind == "bvh":
        unit = SOURCE_UNITS.get(ref.source_id, "auto")
        unit = _auto_units(path) if unit == "auto" else float(unit)
        if unit is None:
            raise ValueError("units: no candidate unit makes the rest pose human-sized")
        motion = read_bvh(path, source_sha256=digest, scale=unit, source=ref.source_id, clip_name=ref.take_id)
        return _z_up_world_to_y_up(motion), unit, "y"
    if ref.kind == "asf_amc":
        if ref.asf is None:
            raise FileNotFoundError(f"no ASF for {ref.take_id}")
        asf_bytes = ref.asf()
        asf_path = tmp / "rig.asf"
        asf_path.write_bytes(asf_bytes)
        rig = read_asf(asf_path, source_sha256=hashlib.sha256(asf_bytes).hexdigest())
        motion = read_amc(path, rig, float(ref.fps or 120.0), source_sha256=digest, source=ref.source_id, clip_name=ref.take_id)
        return motion, float(rig.scale), "y"
    from text2model_forge.learn import keypoint_fit

    keypoints = keypoint_fit.canonicalize(keypoint_fit.load_aistpp(path), unit_m=0.01)   # AIST++ is in centimetres
    spec, clip = keypoint_fit.fit(keypoints, fps=float(ref.fps or 60.0), name=ref.take_id)
    return MocapMotion(spec=spec, clip=clip, coordinate_system="Z up (keypoint fit)", joint_ids_by_source_name={}), 1.0, "z"


def convert_take(ref: TakeRef, *, overwrite: bool = False) -> pc.ConversionResult:
    output = pc.RUN_ROOT / "converted" / ref.source_id / f"{pc._safe_id(ref.take_id)}.npz"
    if output.exists() and not overwrite:
        return pc.ConversionResult(take_id=ref.take_id, output=output, written=False, reason="exists")
    try:
        with tempfile.TemporaryDirectory(prefix="t2mf-d21-") as tmp:
            motion, unit, up = _read(ref, Path(tmp))
        motion = _trimmed(motion, ref.trim)
        converted = pc.canonicalize(motion, source_id=ref.source_id, take_id=ref.take_id, performer_id=ref.performer_id,
                                    rig_id=ref.rig_id, names=NAME_TABLES.get(ref.names or ""), up=up)
        if "spec" not in converted:
            return pc.ConversionResult(take_id=ref.take_id, output=output, written=False,
                                       reason=str(converted.get("reason", "failed")), flags={"detail": converted})
        spec, clip = converted["spec"], converted["clip"]
        measurements = {**converted["measurements"], **height_check(spec, clip, converted["measurements"]["rest_height"]),
                        "units_to_m": unit, "anatomy": family_from_anatomy(spec).as_dict()}
        flags = {**converted["flags"], "trim": list(ref.trim) if ref.trim else None}
        provenance = pc._provenance_json(ref.source_id, member=ref.member, asf_member=ref.asf_member or None,
                                         caption_original=ref.caption_original, **ref.extra) \
            if ref.source_id in pc.SOURCES else json.dumps({"source_id": ref.source_id, "member": ref.member,
                                                            "unregistered": True, **ref.extra}, sort_keys=True)
        pc._save_converted(output, spec, clip, source_id=ref.source_id, take_id=ref.take_id,
                           performer_id=ref.performer_id, rig_id=ref.rig_id, caption_original=ref.caption_original,
                           fps_source=float(motion.clip.fps), units_to_m=unit,
                           rest_height=float(measurements["rest_height"]),
                           ground_z_source=float(measurements["ground_z_source"]), transform=converted["transform"],
                           provenance=provenance, flags=flags, measurements=measurements)
        return pc.ConversionResult(take_id=ref.take_id, output=output, written=True, flags=flags, measurements=measurements)
    except Exception as exc:  # one bad take is a reported refusal, not a crashed run
        return pc.ConversionResult(take_id=ref.take_id, output=output, written=False, reason=type(exc).__name__,
                                   flags={"error": str(exc)[:500]})


# --------------------------------------------------------------------------- creatures and game packs


def canonicalize_creature(spec: ArticulationSpec, clip: MotionClip) -> dict[str, Any]:
    """A Z-up non-humanoid (a Blender export) in the Forge convention: head toward -Y, lowest 5% on z = 0.

    Facing comes from the rest pose (head minus root). Left and right are checked, not forced: a rig whose left
    joints end up on -X is flagged ``lr_mismatch``. ``h`` is the rest's vertical extent (8.0a step 1).
    """
    rest = joint_positions(rest_world(spec))
    ids = [joint.joint_id for joint in spec.joints]
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    head = next((n for n, joint in enumerate(spec.joints) if (joint.semantic or "") == "head"), None)
    if head is None:
        head = next((n for n, joint_id in enumerate(ids) if "head" in joint_id.lower()), None)
    flags: dict[str, Any] = {"mapping_suggestions": []}
    if head is not None and np.linalg.norm((rest[head] - rest[root])[:2]) > 1e-6:
        yaw = pc._yaw_to_forward((rest[head] - rest[root])[:2])
        spec, clip = pc._rotate_spec(spec, yaw), pc._rotate_clip(clip, yaw)
        flags["facing"] = "from head"
    else:
        yaw = np.eye(3)
        flags["facing"] = "unknown: no head joint"
    positions = joint_positions(clip_world(spec, clip))
    ground = float(np.percentile(positions[:, :, 2], 5))
    clip = pc._shift_root_z(clip, ground)
    rest = joint_positions(rest_world(spec))
    left = [n for n, joint in enumerate(spec.joints) if (joint.side or "") == "l" or str(joint.semantic or "").endswith("_l")]
    right = [n for n, joint in enumerate(spec.joints) if (joint.side or "") == "r" or str(joint.semantic or "").endswith("_r")]
    lr_mismatch = bool(left and right and rest[left, 0].mean() <= rest[right, 0].mean())
    h = float(np.ptp(rest[:, 2])) or 1.0
    transform = np.eye(4)
    transform[:3, :3] = yaw
    transform[2, 3] = -ground
    flags.update({"lr_mismatch": lr_mismatch, "mirrored": False, "mapping_confidence": 0.75 if not lr_mismatch else 0.55})
    measurements = {"rest_height": h, "ground_z_source": ground, "ground_z_after": 0.0, **height_check(spec, clip, h)}
    return {"spec": spec, "clip": clip.resampled(30.0), "transform": transform, "flags": flags, "measurements": measurements}


def convert_assets(root: Path, source_id: str, *, blender: Path, family_hint: str = "quadruped",
                   overwrite: bool = False, importer: Callable[..., dict] | None = None) -> list[pc.ConversionResult]:
    """Every animated FBX, glTF or GLB under ``root``: one take per action. ``root/licence.json`` is required:
    ``{"licence": "CC0 1.0", "url": "...", "attribution": "..."}`` (rule 1.2)."""
    licence_path = Path(root) / "licence.json"
    if not licence_path.exists():
        raise SystemExit(f"{licence_path} is missing: record the pack's licence before converting it (rule 1.2)")
    licence = json.loads(licence_path.read_text(encoding="utf-8"))
    if importer is None:
        from text2model_forge.learn.asset_import import import_animated as importer
    results = []
    for path in sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in (".fbx", ".glb", ".gltf")):
        asset = pc._safe_id(path.stem)
        try:
            imported = importer(path, blender=blender, family=family_hint, licence=licence["licence"])
        except Exception as exc:
            results.append(pc.ConversionResult(take_id=f"{source_id}-{asset}", output=path, written=False,
                                               reason=type(exc).__name__, flags={"error": str(exc)[:500]}))
            continue
        anatomy = family_from_anatomy(imported["spec"])
        for action, clip in imported["clips"].items():
            take_id = f"{source_id}-{asset}-{pc._safe_id(action)}"
            output = pc.RUN_ROOT / "converted" / source_id / f"{take_id}.npz"
            if output.exists() and not overwrite:
                results.append(pc.ConversionResult(take_id=take_id, output=output, written=False, reason="exists"))
                continue
            motion = MocapMotion(spec=imported["spec"], clip=clip, coordinate_system="Z up (Blender)", joint_ids_by_source_name={})
            if anatomy.family == "humanoid":
                converted = pc.canonicalize(motion, source_id=source_id, take_id=take_id, performer_id=asset,
                                            rig_id=f"{source_id}-{asset}", up="z")
            else:
                converted = canonicalize_creature(imported["spec"], clip)
            if "spec" not in converted:
                results.append(pc.ConversionResult(take_id=take_id, output=output, written=False,
                                                   reason=str(converted.get("reason", "failed")), flags={"detail": converted}))
                continue
            if "p95_top_over_h" not in converted["measurements"]:
                converted["measurements"].update(height_check(converted["spec"], converted["clip"],
                                                              converted["measurements"]["rest_height"]))
            measurements = {**converted["measurements"], "anatomy": anatomy.as_dict(), "family_hint": family_hint}
            caption = f"{_words(path.stem)}: {_words(action)}"
            pack_licence = str(licence.get("licence", ""))
            bucket = "commercial" if re.match(r"(?i)cc0|cc[ -]by[ -][34]", pack_licence) else "research"
            registered = json.loads(pc._provenance_json(source_id)) if source_id in pc.SOURCES else {"source_id": source_id}
            provenance = json.dumps({**registered, "file": path.relative_to(root).as_posix(), "action": action,
                                     "licence": pack_licence, "url": licence.get("url", ""),
                                     "attribution": licence.get("attribution", "") or registered.get("attribution", ""),
                                     "terms_url": licence.get("terms_url") or registered.get("terms_url", ""),
                                     "bucket": bucket, "use": bucket}, sort_keys=True)
            pc._save_converted(output, converted["spec"], converted["clip"], source_id=source_id, take_id=take_id,
                               performer_id=asset, rig_id=f"{source_id}-{asset}", caption_original=caption,
                               fps_source=float(clip.fps), units_to_m=1.0, rest_height=float(measurements["rest_height"]),
                               ground_z_source=float(measurements["ground_z_source"]), transform=converted["transform"],
                               provenance=provenance, flags=converted["flags"], measurements=measurements)
            results.append(pc.ConversionResult(take_id=take_id, output=output, written=True, flags=converted["flags"],
                                               measurements=measurements))
    return results


def reground_takes(source_dir: Path, source_id: str = "uniml3d-objaverse", *, overwrite: bool = False) -> list[pc.ConversionResult]:
    """Copies of another run's converted takes, grounded and measured as 8.0a step 1 asks (reviewer, 5 December).

    v2 grounded UniML3D at the 5th percentile of all joints, so the feet sat below the ground (median lowest
    joint -0.046 h; 53% of takes failed step 2's check). Here the 5th percentile of the per-frame lowest joint is
    z = 0, and ``rest_height`` is ``standing_height`` (4.6; the rest's vertical extent for non-humanoids). The
    source takes are not changed; the copies record the shift and where they came from.
    """
    from text2model_forge.articulation.motion import standing_height

    results = []
    for path in sorted(Path(source_dir).glob("*.npz")):
        output = pc.RUN_ROOT / "converted" / source_id / path.name
        if output.exists() and not overwrite:
            results.append(pc.ConversionResult(take_id=path.stem, output=output, written=False, reason="exists"))
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                fields = {key: data[key] for key in data.files}
            spec = ArticulationSpec.model_validate_json(str(fields["spec_json"]))
            clip = MotionClip(fps=float(fields["fps"]), joint_ids=[str(j) for j in fields["joint_ids"]],
                              rotations=fields["rotations"].astype(np.float64),
                              root_translation=fields["root_translation"].astype(np.float64))
            lowest = joint_positions(clip_world(spec, clip))[:, :, 2].min(axis=1)
            shift = float(np.percentile(lowest, 5))
            h = float(standing_height(spec))
            measurements = json.loads(str(fields.get("measurements", "{}")))
            measurements.update({"regrounded_from": str(path), "reground_shift_m": shift, "rest_height_v2": float(fields["rest_height"]),
                                 "rest_height": h, "anatomy": family_from_anatomy(spec).as_dict()})
            fields["root_translation"] = (clip.root_translation - np.array([0.0, 0.0, shift])).astype(np.float32)
            fields["rest_height"] = np.array(h, dtype=np.float32)
            fields["ground_z_source"] = np.array(float(fields["ground_z_source"]) + shift, dtype=np.float32)
            fields["measurements"] = np.array(json.dumps(measurements, sort_keys=True))
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output, **fields)
            results.append(pc.ConversionResult(take_id=path.stem, output=output, written=True, measurements=measurements))
        except Exception as exc:
            results.append(pc.ConversionResult(take_id=path.stem, output=output, written=False, reason=type(exc).__name__,
                                               flags={"error": str(exc)[:500]}))
    return results


def parse_shard(text: str | None) -> tuple[int, int] | None:
    """'2/4' -> (2, 4): the second of four slices, so a long source converts in parallel processes."""
    if not text:
        return None
    match = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if not match or not 1 <= int(match.group(1)) <= int(match.group(2)):
        raise ValueError(f"--shard must look like 2/4 (slice K of N), not {text!r}")
    return int(match.group(1)), int(match.group(2))


def convert_source(source_id: str, root: Path, *, limit: int | None = None, overwrite: bool = False,
                   shard: tuple[int, int] | None = None) -> list[pc.ConversionResult]:
    refs = LISTINGS[source_id](Path(root))
    if limit is not None:
        refs = refs[:limit]
    if shard is not None:
        refs = refs[shard[0] - 1::shard[1]]        # every N-th take: slices are disjoint and together complete
    return [convert_take(ref, overwrite=overwrite) for ref in refs]


def merge_shard_reports(folder: Path, source_id: str) -> dict[str, Any] | None:
    """conversion_<source>.json from the ``conversion_<source>.shardKofN.json`` files its slices wrote."""
    parts = sorted(folder.glob(f"conversion_{source_id}.shard*of*.json"))
    if not parts:
        return None
    merged: dict[str, Any] = {"takes": 0, "written": 0, "not_written": {}, "height_out_of_range": [], "refusals": [],
                              "shards": [part.name for part in parts]}
    for part in parts:
        data = json.loads(part.read_text(encoding="utf-8"))
        merged["takes"] += data["takes"]
        merged["written"] += data["written"]
        merged["height_out_of_range"] += data["height_out_of_range"]
        merged["refusals"] += data["refusals"]
        for reason, count in data["not_written"].items():
            merged["not_written"][reason] = merged["not_written"].get(reason, 0) + count
    (folder / f"conversion_{source_id}.json").write_text(json.dumps(merged, indent=1, default=str), encoding="utf-8")
    return merged


def write_report(results: list[pc.ConversionResult], path: Path) -> dict[str, Any]:
    """conversion_<source>.json: counts by outcome and every refusal with its reason (rule 1.9: report, never hide)."""
    reasons: dict[str, int] = {}
    for result in results:
        if not result.written:
            reasons[result.reason] = reasons.get(result.reason, 0) + 1
    summary = {"takes": len(results), "written": sum(r.written for r in results), "not_written": reasons,
               "height_out_of_range": [r.take_id for r in results if r.written and (r.measurements or {}).get("height_check") == "out_of_range"],
               "refusals": [{"take_id": r.take_id, "reason": r.reason, "detail": r.flags} for r in results
                            if not r.written and r.reason != "exists"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return summary
