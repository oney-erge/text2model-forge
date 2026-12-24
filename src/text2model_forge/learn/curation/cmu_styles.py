"""What CMU's trial names say about how a person moves (data plan 14, 16 December).

D2.1 read CMU's walks with a short list of style words, so "Walk With Arms Out, balancing", "ScaredWalk" and "DragBadLegWalk"
all trained as "A person walks forward.": the plain-walk cell taught every way of walking at once. Each name below gets the
words it deserves; names that describe something a window cannot show alone (two people, obstacles) leave the selection.
"""
from __future__ import annotations

import re

from . import taxonomy as T

# Normalised trial name (lower case, no digits or punctuation) -> phrase after the verb.
WALKS: dict[str, str] = {
    "walk with arms out balancing": "with the arms held out to the sides, balancing",
    "creeping walk": "creeping", "creep and pause repeat": "creeping, with pauses", "scaredwalk": "as if scared",
    "ghettowalk": "with a swagger", "attitudewalk": "with attitude, swaggering", "attitudewalkrightangleturns": "with attitude, swaggering",
    "coolwalk": "in a cool, relaxed way", "toocoolwalk": "in an overly cool way", "machowalk": "in a macho way, with the chest out",
    "lavishwalk": "in a showy way", "sexywalk": "swaying the hips", "sexy lady walk": "swaying the hips",
    "dragbadlegwalk": "dragging one leg", "hurtlegwalk": "with a limp", "walkhobble": "hobbling", "clumsywalk": "clumsily",
    "mickey walk": "in a bouncy cartoon way", "strong man walk": "like a strongman, with the arms held wide",
    "muscular heavyset persons walk": "heavily, like a big muscular man", "gangly teen walk": "loosely, like a lanky teenager",
    "graceful lady walk": "gracefully", "sternwalk": "sternly, with a stiff back", "bouncy walk": "with a bounce in the step",
    "walk crouched": "crouched", "walk on toes crouched": "on tiptoe, crouched", "walk on toes bent forward": "on tiptoe, bent forward",
    "walk on toes": "on tiptoe", "walk bent forward": "bent forward at the waist", "walk leaning to the right": "leaning to the right",
    "walk leaning to the left": "leaning to the left", "walk swinging shoulders": "swinging the shoulders",
    "walk with legs apart": "with the legs wide apart", "walk with wild legs": "kicking the legs out wildly",
    "walk with wild arms": "swinging the arms wildly", "walk crossover": "crossing each foot in front of the other",
    "pigeon toed walking": "pigeon-toed", "stretch walk": "with long, stretching steps", "walkstride": "with long strides",
    "slow walkstride": "with long strides", "casualwalk": "casually", "casual walk": "casually", "casualquickwalk": "casually",
    "stand still casual walk forward": "casually", "rushed": "in a rush", "walk and carry": "carrying something in both hands",
    "walk at a brisk pace": "briskly", "walkwander": "wandering", "trafficwalk": "carefully, as if in traffic",
}
IDLES: dict[str, str] = {"strong man wait": "like a strongman, with the chest out", "gangly teen wait": "restlessly, like a lanky teenager",
                         "graceful lady wait": "gracefully"}
JUMPS: dict[str, str] = {
    "jump up to grab reach for tiptoe": "up, reaching for something overhead",
    "jump up and down hop on one foot": "up and down on the spot", "long jumps": "far forward", "long jump forward": "far forward", "forward jump": "forward",
    "jumpforward": "forward", "hop forward": "forward", "medium hop forward": "forward", "short hop forward": "forward", "jumpsmallforward": "a little forward",
    "playground forward jumps turn around": "forward", "jumptwist": "with a twist in the air", "jumping twists": "with a twist in the air",
    "jumps": "with a spin in the air", "jump sideways": "to the side", "jumping sideways": "to the side", "high jump": "high up",
    "hop and turn right degrees in air": "spinning in the air", "hop turn degrees left in air": "spinning in the air",
    "alternating jumping jacks": "doing jumping jacks", "synchronized jumping jacks": "doing jumping jacks",
}
HOPS = {"hop on left foot": "hops on the left foot", "hop on right foot": "hops on the right foot", "start hop stop": "hops", "hopscotch": "hops as in hopscotch"}
# Two people, a thing in the way, or several activities: one person alone in four seconds does not show it.
LEAVES = re.compile(r"subjects?\b|obstacle|blind man|ledge|navigate|jumps kicks|singing", re.I)
CARRIES = re.compile(r"carry .*suitcase", re.I)


def name_of(original: str) -> str:
    text = re.sub(r"\(.*?\)", " ", original or "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]+", "", text.replace("/", "").replace("-", " ").replace(",", " "))).strip()


def describe(row: dict) -> dict | None:
    """The CMU row with its trial's own words in the caption; unchanged for other rows; None for one that leaves."""
    if row.get("source_id") != "cmu-mocap" or row.get("family", "humanoid") != "humanoid":
        return row
    action = row.get("action")
    text = row.get("text") or {}
    original = text.get("caption_original") or ""
    misread = action == "jump" and name_of(original) in JUMPS                         # "tiptoe" among the things reached for: "jumps sneakily"
    if action not in ("walk_forward", "idle", "jump", "run") or (row.get("style", "neutral") != "neutral" and not misread):
        return row
    if LEAVES.search(original) and not re.search(r"jumping jacks", original, re.I):
        return None
    name = name_of(original)
    phrase, verb = "", ""
    if action == "walk_forward":
        phrase = "carrying a heavy suitcase" if CARRIES.search(original) else WALKS.get(name, "")
    elif action == "idle":
        phrase = IDLES.get(name, "")
    elif action == "jump":
        phrase, verb = JUMPS.get(name, ""), HOPS.get(name, "")
    if not phrase and not verb:
        return row
    caption = text["caption_canonical"]
    speed = next((w for w in ("slowly", "quickly") if f" {w}" in caption), "")
    turn = 90.0 if caption.endswith("turning left.") else -90.0 if caption.endswith("turning right.") else 0.0
    subject = next((s for s in (T.CHILD_SUBJECT,) if caption.startswith(s)), None)
    new = T.caption("humanoid", action, speed=speed, direction="forward" if action == "walk_forward" else "", turn_deg=turn, subject=subject,
                    phrase=phrase, verb=verb)
    if action == "jump" and phrase and not phrase.startswith(("with ", "doing ")):
        new = new.replace(f"jumps, {phrase}", f"jumps {phrase}")
    return {**row, "style": "neutral" if misread else row.get("style", "neutral"),
            "text": {**text, "caption_canonical": new, "caption_detailed": None, "paraphrase_set": [], "paraphrases": []}}
