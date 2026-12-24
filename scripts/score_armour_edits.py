"""Compare the general and kit-specific edit readers on one fixed biped.

These are development prompts. Each request starts from the same unchanged asset.
"""

import argparse
import json
import time
from pathlib import Path

from text2model_forge.asset_language.armour_design import ask_kit
from text2model_forge.asset_language.biped import preview
from text2model_forge.asset_language.cli import _model
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import ask, read

CASES = [
    ("Give the round shield a purple finish #7645A0.", ("paint", "shield", "#7645a0")),
    ("Use #165E45 for the cape instead of blue.", ("paint", "cape", "#165e45")),
    (
        "I'd like a flamberge in place of the straight blade.",
        ("shape", "weapon", "flamberge"),
    ),
    ("Change the helmet to a plain one.", ("shape", "helmet", "plain")),
    ("Trade his sword for a flanged mace.", ("shape", "weapon", "mace")),
    ("Set the walk rate to 1.25.", ("rate", "walk_1", 1.25)),
    ("Make his walk half speed.", ("rate", "walk_1", 0.5)),
    ("After walking, add a wait lasting two seconds.", ("append", "wait", 2.0)),
    ("Append a jump of 1 second.", ("append", "jump", 1.0)),
    ("Make the helmet gold #f0be24.", ("paint", "helmet", "#f0be24")),
]


def exact(program, child, want):
    verb, name, value = want
    before = program.model_dump(mode="json")
    if verb == "append":
        if len(child.phases) != len(program.phases) + 1:
            return False
        step = child.phases[-1]
        if (step.action, step.target, step.rate, step.seconds) != (
            name,
            "body",
            1,
            value,
        ):
            return False
        before["phases"].append(step.model_dump(mode="json"))
    elif verb == "rate":
        next(s for s in before["phases"] if s["id"] == name)["rate"] = value
    else:
        next(p for p in before["parts"] if p["id"] == name)[verb] = value
    after = child.model_dump(mode="json")
    if verb == "paint":
        item = next((p for p in after["parts"] if p["id"] == name), None)
        if item is None:
            return False
        item[verb] = item[verb].lower()
    return before == after


def main(out):
    program = read(
        Path(__file__).resolve().parents[1]
        / "examples/asset-language/armour/start.forge"
    )
    client, model = _model()
    results = []
    with out.open("x", encoding="utf-8") as f:
        for i, (sentence, want) in enumerate(CASES):
            methods = [("general", ask), ("kit", ask_kit)]
            if i % 2:
                methods.reverse()
            for mode, reader in methods:
                start = time.monotonic()
                row = {
                    "mode": mode,
                    "source": program.revision,
                    "model": model,
                    "request": sentence,
                    "want": want,
                    "passed": False,
                }
                try:
                    patch = reader(program, sentence, client, model)
                    row["patch"] = patch.model_dump(mode="json")
                    child = apply(program, patch)
                    preview(child)
                    row["passed"] = exact(program, child, want)
                    row["status"] = "exact" if row["passed"] else "wrong edit"
                except (ValueError, RuntimeError, KeyError) as error:
                    row["status"] = type(error).__name__
                    row["reason"] = str(error).splitlines()[0][:180]
                row["seconds"] = round(time.monotonic() - start, 3)
                results.append(row)
                print(json.dumps(row), file=f, flush=True)
                print(i + 1, mode, row["status"], flush=True)
    for mode in ("general", "kit"):
        print(
            mode,
            sum(r["passed"] for r in results if r["mode"] == mode),
            "/",
            len(CASES),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    main(cli.parse_args().out)
