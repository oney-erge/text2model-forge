"""The generator and the visual judge of D6: local models behind an OpenAI-compatible endpoint.

LocalDeploy serves them at ``http://127.0.0.1:8000/v1`` (``--base-url``). The generator is a text model that
writes motion programs; the judge is a vision model that sees only the brief, the code judge's numbers and the
pictures, never the program. Use different models for the two (11A). Both must have licences that allow their
outputs to train other models (Qwen's Apache-2.0 models do).
"""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ...articulation.contracts import ArticulationSpec
from .poses import POSES
from .program import GAITS, schema_text
from .rigs import rig_summary

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
OLLAMA_URL = "http://127.0.0.1:11434"


class Unavailable(RuntimeError):
    """The server refused the request for lack of memory (HTTP 503): another model holds the GPU."""


@dataclass
class Endpoint:
    model: str
    base_url: str = DEFAULT_BASE_URL
    api_key: str = "local"
    timeout: float = 600.0
    temperature: float = 0.6
    max_tokens: int = 4096

    def chat(self, messages: list[dict], *, temperature: float | None = None, json_mode: bool = True) -> str:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": self.max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(f"{self.base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        last = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return data["choices"][0]["message"].get("content") or ""
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
                last = error
                if isinstance(error, urllib.error.HTTPError) and error.code == 503:
                    raise Unavailable(f"{self.model}: HTTP 503: {_server_message(error)}") from error
                if isinstance(error, urllib.error.HTTPError) and error.code == 400 and json_mode:
                    body.pop("response_format", None)  # some servers refuse json mode: fall back to text
                    request = urllib.request.Request(request.full_url, data=json.dumps(body).encode(), headers=request.headers)
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"{self.model} at {self.base_url} failed: {last}")

    def release(self) -> bool:
        """Unload this model if Ollama serves it (only this model: other servers are left alone)."""
        try:
            with urllib.request.urlopen(f"{self.base_url.rstrip('/')}/models", timeout=20) as response:
                models = json.loads(response.read().decode("utf-8")).get("data", [])
            info = next((m.get("localdeploy", {}) for m in models if m.get("id") == self.model), {})
            if info.get("engine") != "ollama" or not info.get("model"):
                return False
            body = json.dumps({"model": info["model"], "keep_alive": 0}).encode()
            request = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=120):
                pass
            return True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return False


def _server_message(error: urllib.error.HTTPError) -> str:
    """The reason a server gave with its error (LocalDeploy: "Not enough memory. VRAM: needs ... can be freed")."""
    try:
        body = json.loads(error.read().decode("utf-8", "replace"))
        return str((body.get("error") or {}).get("message") or body)[:300]
    except (OSError, ValueError, AttributeError):
        return str(error.reason)


def call(endpoint, messages: list[dict], *, others: list = (), waits: tuple[float, ...] = (5.0, 15.0, 30.0),
         **kwargs) -> str:
    """``endpoint.chat`` that, when the GPU is held, unloads the loop's other models and retries after ``waits``.

    If it still cannot load, ``Unavailable`` carries the server's reason; the loop stops there and resumes later.
    Memory held by other programs (a browser, a game, another server) is not the loop's to free."""
    try:
        return endpoint.chat(messages, **kwargs)
    except Unavailable as error:
        last = error
    for other in others:
        if other is not endpoint and getattr(other, "model", None) != endpoint.model and hasattr(other, "release"):
            other.release()
    for wait in waits:
        time.sleep(wait)
        try:
            return endpoint.chat(messages, **kwargs)
        except Unavailable as error:
            last = error
    raise last


def extract_json(text: str) -> str:
    """The first balanced JSON object in a reply (thinking blocks and code fences removed)."""
    text = re.sub(r"(?s)<think>.*?</think>", "", text)
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        return text.strip()
    depth, in_string, escape = 0, False, False
    for n, char in enumerate(text[start:], start):
        if in_string:
            escape = (char == "\\") and not escape
            if char == '"' and not escape:
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:n + 1]
    return text[start:]


def _image_part(path: Path) -> dict:
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


# --------------------------------------------------------------------------- generator

GENERATOR_RULES = """You write motion programs: JSON that code turns into an animation on a 3D rig. Reply with ONE JSON
object that matches the schema, nothing else.

How to write a good program:
- Units: distances in body sizes h, angles in degrees, times in seconds. The rig faces -Y; left is +X; Z is up.
- Axes, the same for poses, layers and root tilt: pitch + moves a bone's far end forward (a leg or arm swings
  forward, a spine or neck leans forward, a tail lying back droops); yaw + turns to the character's left;
  roll + lifts the character's left side (raises a left wing, lowers a right one).
- Locomotion: set root.path "line" (or "arc" with turn_deg) and root.speed_h_s, and a gait pattern for the family.
  The engine plants the feet and solves the legs; never animate leg joints by hand for walking.
- Typical speeds (h/s): walk 0.5-1.0, trot 1.0-2.0, run 1.5-3.0, gallop 2.5-5; cycle_s: walk 0.8-1.2 (humans),
  0.5-0.8 (quadrupeds), trot 0.4-0.6, gallop 0.3-0.45; duty: walk 0.6, trot 0.45, run 0.35, gallop 0.3.
- Actions (attacks, reactions, deaths): key named poses over time: anticipation (0.2-0.5 s), a fast action
  (0.1-0.25 s), follow-through and recovery. Add a layer or a target for detail.
- Secondary motion: list tails, ears and similar in physics.secondary; add a small sine layer for idle breathing.
- loop true for cycles (walk, idle, flap); then the clip must end as it starts.
- Stay inside the listed joint limits. A joint bends one way: if your pose was clamped, use the other sign or a
  smaller angle.
- Vary timing and amplitude to fit the brief's style (tired = slow, low; angry = fast, sharp)."""


def generator_messages(brief_text: str, spec: ArticulationSpec, rig_id: str, examples: list[dict],
                       feedback: list[dict] | None = None, *, variation: tuple[str, ...] | list[str] = ()) -> list[dict]:
    family = spec.family
    context = [
        GENERATOR_RULES,
        f"Schema: {schema_text()}",
        f"Rig id to use: {rig_id}",
        rig_summary(spec),
        f"Gait patterns for a {family}: {', '.join(GAITS.get(family, ('none',)))}",
        f"Pose library for a {family}: {', '.join(sorted(POSES.get(family, {})))}",
        "Examples:\n" + "\n".join(json.dumps(example, separators=(",", ":")) for example in examples[:3]),
    ]
    messages = [{"role": "system", "content": "\n\n".join(context)},
                {"role": "user", "content": f"Brief: {brief_text}\n" + (
                    "Variation (follow it; it keeps this clip different from the others):\n- " + "\n- ".join(variation) + "\n"
                    if variation else "") + "Write the program."}]
    for turn in feedback or []:
        messages.append({"role": "assistant", "content": turn["program"]})
        messages.append({"role": "user", "content": "Fix these problems and reply with the whole corrected program:\n- "
                         + "\n- ".join(turn["issues"])})
    return messages


# --------------------------------------------------------------------------- judge

JUDGE_RULES = """You judge an animation of a 3D skeleton. You see a contact sheet: side, front and top views over 8
frames. Left limbs are blue, right limbs red, the body black, the grey line is the ground. The side and front views
follow the body, so it stays in the middle of the panel; the ground ticks slide past as it travels. The top view
shows where it goes: grey line = its path, x = where it started.

You see a stick skeleton only: no mesh, face, fur, clothes or props. Never mark a clip down for something a
skeleton cannot show (a sword, an expression, texture) or for looking simple. The code has already measured the
physics (feet planted, sliding, joint limits, smoothness, travel); its numbers are given, and travel_h is the
distance moved in body sizes. Trust them over your impression of a small picture.

First decide what the skeleton does, from the pictures alone. Then pick the option that names it. Most options
are wrong; pick the last one when none fits or you cannot tell.

When style options are given too, decide how it moves (posture and timing: low or upright, slow or sharp, heavy
or bouncy) and pick the style option that describes it; the last one when none fits or you cannot tell.

Answer with ONE JSON object:
{"action_seen": "what the skeleton does, in a few words",
 "choice": "the letter of the option",
 "style_choice": "the letter of the style option (only when style options are given)",
 "broken": true or false (a limb through the body, a joint bent the wrong way, a body that falls or floats when it
   should not, a pose no animal could hold),
 "score": 1-5 (how clearly and naturally it does the option you chose: 5 = clear and natural, 3 = recognisable
   with flaws, 1 = barely),
 "issues": [{"part": "joint or body part", "frames": "e.g. 10-20", "problem": "...", "change": "what to change"}]}

List issues even for a good clip, so the animator can improve it."""


def judge_messages(family: str, numbers: str, images: list[Path], options: list[str],
                   style_options: list[str] | None = None) -> list[dict]:
    """The judge never reads the brief: it picks from ``options`` (``briefs.choices``) and, when the brief has a
    style, from ``style_options`` (``briefs.style_choices``)."""
    lettered = "\n".join(f"{'ABCDEFG'[n]}) {option}" for n, option in enumerate(options))
    text = f"Creature family: {family}\nCode measurements: {numbers}\nOptions:\n{lettered}"
    if style_options:
        text += "\nStyle options:\n" + "\n".join(f"{'ABCDEFG'[n]}) {option}" for n, option in enumerate(style_options))
    content = [{"type": "text", "text": text}]
    content += [_image_part(path) for path in images]
    return [{"role": "system", "content": JUDGE_RULES}, {"role": "user", "content": content}]


def _letter(value) -> str:
    letter = re.search(r"\b([A-G])\b", str(value or "").upper())  # "B", "B)", "Option B"
    return letter.group(1) if letter else ""


def parse_verdict(text: str, answer: str | None = None, style_answer: str | None = None) -> dict:
    """A verdict dict from the judge's reply; a reply that cannot be read counts as a fail.

    With ``answer`` (the brief's letter) the pass rule is code's: the judge picked the brief's action, saw nothing
    broken and scored it 3 or more; with ``style_answer`` it must also pick the brief's style (11A, after the
    owner's board of 5 December). Without ``answer``, the reply's own ``verdict`` or ``matches_brief`` decides."""
    try:
        data = json.loads(extract_json(text))
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        return {"verdict": "fail", "score": 1, "choice": "", "matches_brief": False, "broken": False, "action_seen": "",
                "style_choice": "", "style_matches": False if style_answer else None,
                "issues": [{"part": "-", "frames": "-", "problem": "the judge's reply was not a JSON object",
                            "change": "-"}], "unreadable": True}
    issues = data.get("issues") if isinstance(data.get("issues"), list) else []
    try:
        score = max(1, min(5, int(data.get("score", 1))))
    except (TypeError, ValueError):
        score = 1
    choice = _letter(data.get("choice"))
    style_choice = _letter(data.get("style_choice"))
    style_matches = style_choice == style_answer.upper() if style_answer else None
    if answer is not None:
        passed = choice == answer.upper() and not _true(data.get("broken")) and score >= 3 and style_matches is not False
    elif "matches_brief" in data:
        # The pass rule lives here, not in the model: the action reads, nothing is broken, and the score agrees.
        passed = _true(data.get("matches_brief")) and not _true(data.get("broken")) and score >= 3
    else:
        passed = str(data.get("verdict", "fail")).lower() == "pass"
    return {"verdict": "pass" if passed else "fail", "score": score, "style_choice": style_choice,
            "style_matches": style_matches,
            "choice": choice, "matches_brief": choice == answer.upper() if answer else _true(data.get("matches_brief", passed)),
            "broken": _true(data.get("broken", False)),
            "action_seen": str(data.get("action_seen", ""))[:200],
            "issues": [{k: str(issue.get(k, ""))[:240] for k in ("part", "frames", "problem", "change")}
                       for issue in issues if isinstance(issue, dict)][:8]}


def _true(value) -> bool:
    return value is True or str(value).strip().lower() in ("true", "yes", "1")


def issue_lines(verdict: dict) -> list[str]:
    return [f"{i['part']} (frames {i['frames']}): {i['problem']} -> {i['change']}" for i in verdict.get("issues", [])]
