"""A reader that needs no language model: a request in everyday words to the actions it asks for (plan of 20 December, 4.4).

The product reads a request with the local 9B (``direct.read_request``). A person who downloads the motion model has no
9B, and CLIP's sentence vector cannot tell "swing at it" from "poke it" (a classifier on it names 60% of new sentences).
This reader embeds each part of the request with a small sentence encoder (all-MiniLM-L6-v2, Apache-2.0, 22M
parameters) and names its action with a small network trained on the training captions and on sentences the 9B wrote for
every action it was never shown the exam's sentences for. On the 75 development sentences it names 65 to 66 (87 to 88%);
the 9B names 93%.

It plugs in where the 9B does: ``SmallReader.ask`` has the signature of ``direct.ask_ollama``, so

    read_request(text, family, ask=reader.ask)

returns the same steps. The request is cut at "then", "after that" and the like, at a comma or an "and" only where both sides surely name
another action, and each part is named; the times
("twice"), the manner (``direct.style_of``) and the held items are read by rule. Only the actions the caller offers are
chosen from (the schema's list), and a part that no action fits is dropped.

    python -m forge_motion.reader_small write --out sentences.json          # the 9B writes ways to ask (needs it running)
    python -m forge_motion.reader_small train --cache CACHE --sentences sentences.json --out DIR [--encoder DIR]
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ITEMS = ("sword", "shield", "axe", "spear", "staff", "bow", "dagger", "pistol", "rifle")
NUMBERS = {"once": 1, "twice": 2, "thrice": 3, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
# Words that put one thing after another always cut a request. A comma, a full stop and an "and" may also stand inside one action ("with a
# sudden burst of fury, he stabs"), so there each side must name an action surely, and not the same one.
THEN = re.compile(r"\s*(?:,?\s+and\s+then\s+|,?\s+then\s+|,?\s+after\s+that,?\s+|,?\s+afterwards?,?\s+|[,.]\s+next,?\s+|\s+and\s+next\s+|"
                  r",?\s+followed\s+by\s+|;)\s*", re.IGNORECASE)
MAYBE = re.compile(r"\s*,\s*and\s+|\s*,\s+|\s*[.!]\s+|\s+and\s+", re.IGNORECASE)
TIMES = re.compile(r"\b(?:(once|twice|thrice)|(\d+|one|two|three|four|five)\s*(?:times|x))\b", re.IGNORECASE)
LEAST_SURE = 0.30           # a part whose best action is less likely than this names no action (a "slowly", a "please")
OTHER = "other"             # the class of a reader that was also shown what nobody taught (134 actions for people, 34 for animals)
PIECE_SURE = 0.80           # so surely a piece after a comma or an "and" must name its action to be a step of its own
AND_SURE = 0.50             # so surely both sides of a "while" must name theirs
BACK = re.compile(r"\b(?:walk|walks|go|goes|come|comes|head|heads)\s+back\b", re.IGNORECASE)
WHILE = re.compile(r"\s+while\s+|\s+as\s+(?:he|she|it|they|you)\s+", re.IGNORECASE)      # two things at once: "wave while walking"
AWAY = re.compile(r"\b(?:walk|walks|head|heads|stroll|strolls|march|marches)\s+away\b", re.IGNORECASE)   # forward, not backward


def split_request(text: str) -> list[str]:
    """The parts of a request, in order: cut at the words that put one thing after another."""
    parts = [p.strip(" .!,") for p in THEN.split(text.strip())]
    return [p for p in parts if len(p) > 1] or [text.strip()]


def times_in(part: str) -> int:
    found = TIMES.search(part)
    if not found:
        return 1
    word = (found.group(1) or found.group(2)).lower()
    return max(1, min(5, int(word) if word.isdigit() else NUMBERS[word]))


def items_in(text: str) -> list[str]:
    return [item for item in ITEMS if re.search(rf"\b{item}s?\b", text, re.IGNORECASE)]


@functools.lru_cache(maxsize=2)
def _encoder(where: str):
    """The tokenizer and encoder, loaded once: loading them again for every request took longer than reading it."""
    from transformers import AutoModel, AutoTokenizer

    return AutoTokenizer.from_pretrained(where), AutoModel.from_pretrained(where).eval().float()      # a bundle keeps it in half precision


def embed(texts: list[str], encoder: str | Path | None = None) -> np.ndarray:
    """Unit vectors of the sentences' mean-pooled encoder states (one row each)."""
    import torch

    tokenizer, model = _encoder(str(encoder or os.environ.get("FORGE_READER_ENCODER") or ENCODER))
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), 256):
            batch = tokenizer(list(texts[start:start + 256]), padding=True, truncation=True, max_length=48, return_tensors="pt")
            states, mask = model(**batch).last_hidden_state, batch["attention_mask"][..., None].float()
            out.append(torch.nn.functional.normalize((states * mask).sum(1) / mask.sum(1), dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


class SmallReader:
    """The trained reader: ``ask`` is a drop-in for ``direct.ask_ollama``."""

    def __init__(self, head, families: list[str], actions: list[str], embedder=embed):
        self.head, self.families, self.actions, self.embedder = head.eval(), families, actions, embedder

    @classmethod
    def load(cls, folder: Path, encoder: str | Path | None = None) -> "SmallReader":
        import torch

        if (Path(folder) / "reader.safetensors").exists():        # as a release bundle holds it
            from safetensors.torch import load_file

            saved = json.loads((Path(folder) / "reader.json").read_text(encoding="utf-8"))
            saved["head"] = load_file(Path(folder) / "reader.safetensors")
        else:
            saved = torch.load(Path(folder) / "reader.pt", map_location="cpu", weights_only=True)
        head = make_head(saved["inputs"], len(saved["actions"]))
        head.load_state_dict(saved["head"])
        beside = Path(folder) / "encoder"                         # an encoder that was trained along comes with the reader
        where = encoder or (beside if beside.is_dir() else saved.get("encoder"))
        return cls(head, saved["families"], saved["actions"], lambda texts: embed(texts, where))

    def classify(self, family: str, texts: list[str], allowed: list[str] | None = None) -> list[tuple[str, float]]:
        """Each text's most likely action among ``allowed`` (all, if None) and its probability."""
        import torch

        if not texts:
            return []
        onehot = np.zeros((len(texts), len(self.families)), np.float32)
        if family in self.families:
            onehot[:, self.families.index(family)] = 1.0
        with torch.no_grad():
            logits = self.head(torch.as_tensor(np.concatenate([self.embedder(texts), onehot], axis=1).astype(np.float32)))
            if allowed is not None:
                keep = torch.tensor([a in allowed for a in self.actions])
                logits = logits.masked_fill(~keep, float("-inf"))
            chance = logits.softmax(-1)
        best = chance.argmax(-1)
        return [(self.actions[int(i)], float(chance[n, i])) for n, i in enumerate(best)]

    def not_taught(self, family: str, text: str) -> bool:
        """Whether the request reads as an action nobody taught ("do a backflip"). Only a reader with the class ``OTHER`` can say so.

        The readers answer with the nearest taught action whatever is asked: of 19 open requests for untaught actions all 19 were read
        as a taught one, and 14 of them came back as a clean clip of the wrong action (23 December). This reader marks 14 of the 19,
        5 of 48 taught requests and none of the wording exam's 75 development sentences. It decides nothing: the action is still
        chosen as before, and the person is told."""
        return OTHER in self.actions and bool(text.strip()) and self.classify(family, [text])[0][0] == OTHER

    def pieces(self, family: str, part: str, allowed: list[str] | None = None) -> list[str]:
        """``part`` cut at a comma, a full stop or an "and" where the two sides name different actions: "turn around and wave" is two,
        "raise the shield and block" is one. A piece that names none surely, or only says that something keeps still ("with its wings
        held open and still"), stays with its neighbour. Every comma cut before 24 December: 91 of 642 requests for one action came
        back with a second one, now 40; of 143 requests for two, 122 are read as two (127 before)."""
        ends = [0, *(found.end() for found in MAYBE.finditer(part))]
        stops = [*(found.start() for found in MAYBE.finditer(part)), len(part)]
        spans = [(start, stop) for start, stop in zip(ends, stops) if part[start:stop].strip(" ,.!")]
        if len(spans) < 2:
            return [part]
        joined: list[tuple[int, int, str | None]] = []
        for (start, stop), (action, chance) in zip(spans, self.classify(family, [part[start:stop] for start, stop in spans], allowed)):
            names = action if chance >= PIECE_SURE and action != "idle" else None
            if joined and (names is None or joined[-1][2] in (None, names)):
                joined[-1] = (joined[-1][0], stop, joined[-1][2] or names)
            else:
                joined.append((start, stop, names))
        return [part[start:stop].strip(" ,.!") for start, stop, _ in joined]

    def ask(self, system: str, user: str, schema: dict) -> dict:
        """What ``direct.ask_ollama`` returns for ``direct.read_request``: the held items and the steps. ``user`` is
        "Body: FAMILY. Request: TEXT"; the schema's action list says which actions may be chosen."""
        from .direct import style_of

        found = re.match(r"Body:\s*(.+?)\.\s*Request:\s*(.*)", user, re.DOTALL)
        family, text = (found.group(1).strip(), found.group(2).strip()) if found else ("", user)
        allowed = schema["properties"]["steps"]["items"]["properties"]["action"].get("enum")
        parts = [piece for part in split_request(text) for piece in self.pieces(family, part, allowed)]
        steps, on_the_spot = [], False
        for part, (action, chance) in zip(parts, self.classify(family, parts, allowed)):
            sides = [side.strip(" ,") for side in WHILE.split(part, maxsplit=1)]
            if len(sides) == 2 and all(sides):
                (first, sure), (second, also_sure) = self.classify(family, sides, allowed)
                if min(sure, also_sure) >= AND_SURE and first != second:           # both sides name an action: one step, two actions at once
                    steps.append({"action": first, "times": times_in(part), "manner": part if style_of(part) != "neutral" else "",
                                  "meanwhile": second})
                    continue
            on_the_spot |= action == "walk_in_place" and chance >= PIECE_SURE
            if chance >= LEAST_SURE:
                # After turning around, "walk back" is walking forward again (the 9B is told the same); so is "walk away".
                if action == "walk_backward" and (AWAY.search(part)
                                                  or (BACK.search(part) and any(step["action"] == "turn" for step in steps))):
                    action = "walk_forward"
                steps.append({"action": action, "times": times_in(part), "manner": part if style_of(part) != "neutral" else ""})
        if not steps:                                                         # no part names one: the whole request does
            action, _ = self.classify(family, [text], allowed)[0]
            steps = [{"action": action, "times": times_in(text), "manner": text if style_of(text) != "neutral" else ""}]
        return {"holding": items_in(text), "steps": steps, "on_the_spot": on_the_spot}


def make_head(inputs: int, actions: int):
    import torch

    return torch.nn.Sequential(torch.nn.Linear(inputs, 512), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(512, actions))


def caption_rows(index: dict) -> list[tuple[str, str, str]]:
    """(family, sentence, action) of every training caption and paraphrase that names one action in its family."""
    pairs: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for clip in index["clips"]:
        if clip["split"] != "train":
            continue
        action = "walk_in_place" if " in place" in clip["caption"] and clip["action"] == "walk_forward" else clip["action"]
        for text in (clip["caption"], *clip.get("paraphrases", [])):
            pairs[(clip["family"], text)].add(action)
    return [(family, text, next(iter(actions))) for (family, text), actions in sorted(pairs.items()) if len(actions) == 1]


def train(rows: list[tuple[str, str, str]], written: list[tuple[str, str, str]], out: Path, *, steps: int = 2000, seed: int = 0,
          written_weight: float = 4.0, encoder: str | Path | None = None, embedder=None, log=print) -> dict:
    """Train the head on the captions ``rows`` and the 9B's ``written`` sentences (a sentence drawn ``written_weight``
    times as often), and save ``reader.pt`` in ``out``."""
    import torch

    torch.manual_seed(seed)
    embedder = embedder or (lambda texts: embed(texts, encoder))
    every = rows + written
    families, actions = sorted({f for f, _, _ in every}), sorted({a for _, _, a in every})
    vectors = np.asarray(embedder([t for _, t, _ in every]), np.float32)
    onehot = np.zeros((len(every), len(families)), np.float32)
    for n, (family, _, _) in enumerate(every):
        onehot[n, families.index(family)] = 1.0
    x = torch.as_tensor(np.concatenate([vectors, onehot], axis=1))
    y = torch.as_tensor([actions.index(a) for _, _, a in every])
    weight = torch.ones(len(every))
    weight[len(rows):] = written_weight
    head = make_head(x.shape[1], len(actions))
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=0.05)
    for _ in range(steps):
        pick = torch.multinomial(weight, min(512, len(every)), replacement=True)
        loss = torch.nn.functional.cross_entropy(head(x[pick] + 0.02 * torch.randn_like(x[pick])), y[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict(), "families": families, "actions": actions, "inputs": x.shape[1],
                "encoder": str(encoder or ENCODER), "captions": len(rows), "written": len(written)}, out / "reader.pt")
    summary = {"captions": len(rows), "written": len(written), "actions": len(actions), "families": len(families), "steps": steps,
               "final_loss": float(loss.detach())}
    (out / "reader.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(json.dumps(summary))
    return summary


def write_sentences(out: Path, *, per_cell: tuple[tuple[int, str], ...] = ((20, "plain, one short request"),
                    (12, "casual or game-like, as a player or writer would type it"),
                    (12, "indirect or descriptive, without using the obvious verb")), url: str = "http://127.0.0.1:11434",
                    model: str = "qwen3.5:9b", log=print) -> dict:
    """The local 9B writes ways to ask for every action each body is offered (``direct.actions_for``). It is never shown
    the exam's sentences. Saved after each cell; a rerun continues."""
    from .direct import MEANS, actions_for

    subject = {"humanoid": "a person", "quadruped": "a four-legged animal", "bird": "a bird", "dragon": "a dragon",
               "serpent": "a snake", "arthropod": "a spider or insect", "kaiju": "a huge monster",
               "marine": "a fish or sea creature", "floating": "a floating spirit or ghost"}
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for family, who in subject.items():
        for action in actions_for(family):
            key = f"{family}|{action}"
            if key in result:
                continue
            got: list[str] = []
            for count, style in per_cell:
                schema = {"type": "object", "required": ["requests"], "properties": {"requests": {
                    "type": "array", "items": {"type": "string"}, "minItems": count, "maxItems": count}}}
                prompt = (f"Action: {action} ({MEANS[action]}). Body: {who}.\nWrite {count} different sentences a person might type "
                          f"to ask an animator for exactly this action for {who}. Style: {style}. Vary the wording, verbs and length. "
                          "Some may add a weapon, a direction or a manner. Each sentence names only this one action.")
                body = {"model": model, "stream": False, "think": False, "format": schema, "keep_alive": "10m",
                        "messages": [{"role": "user", "content": prompt}], "options": {"temperature": 0.9, "num_ctx": 4096}}
                request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=300) as reply:
                    got += json.loads(json.loads(reply.read())["message"]["content"])["requests"]
            result[key] = sorted({s.strip() for s in got if 3 < len(s.strip()) < 160})
            out.write_text(json.dumps(result, indent=1), encoding="utf-8")
            log(f"{key}: {len(result[key])}")
    return result


def exam_sentences(wording: Path) -> set[str]:
    """Every sentence of the wording exam, development and reserved, in lower case. None of them may be learned, whoever
    wrote it: the reader is tested on them."""
    if not Path(wording).exists():
        return set()
    saved = json.loads(Path(wording).read_text(encoding="utf-8"))
    return {text.lower() for split in ("dev", "confirm") for by in saved.get(split, {}).values() for texts in by.values() for text in texts}


def written_rows(sentences: dict, hold_out: set[str] = frozenset()) -> list[tuple[str, str, str]]:
    """(family, sentence, action) of the 9B's sentences, leaving out any sentence in ``hold_out`` (lower case)."""
    return [(key.split("|")[0], text, key.split("|")[1]) for key, texts in sentences.items() for text in texts
            if text.lower() not in hold_out]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write")
    w.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, required=True)
    t.add_argument("--sentences", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--encoder", help="a folder or hub id of the sentence encoder (default MiniLM)")
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "write":
        write_sentences(args.out)
    else:
        from .manifest import data_root

        index = json.loads((args.cache / "index.json").read_text(encoding="utf-8"))
        held = exam_sentences(data_root() / "train" / "exam-wording-v1" / "wording.json")
        captions = [row for row in caption_rows(index) if row[1].lower() not in held]
        train(captions, written_rows(json.loads(args.sentences.read_text(encoding="utf-8")), held), args.out,
              steps=args.steps, seed=args.seed, encoder=args.encoder)


if __name__ == "__main__":
    main()
