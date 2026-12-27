"""How the bundle's small reader is made (24 December 2026): sentences written and read back by a language model, then the
sentence encoder and its head trained together.

    python -m forge_motion.reader_fit write --out written.json                      # needs Ollama with the 9B; about an hour
    python -m forge_motion.reader_fit fit --cache CACHE --sentences written.json --encoder all-mpnet-base-v2 --out DIR   # 3 minutes on a GPU

``write`` asks for every action a body is offered in twelve voices, with the body's other actions in front of the writer as what a
sentence must not fit. Then every sentence is read back by the same model without being told what it was written for, and only
those it names the same are learned: a tenth to a fifth of such sentences fit another action as well.

``fit`` trains the encoder too. A head on a frozen encoder (``reader_small.train``) named 238 of the 322 sealed sentences of the
second wording exam, this one 293. The folder it writes holds ``reader.pt`` and ``encoder/`` (half precision);
``SmallReader.load`` and ``portable.export_bundle`` take both.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from .reader_small import caption_rows, make_head
from .release import _name

WHO = {"humanoid": "a person", "quadruped": "a four-legged animal", "bird": "a bird", "dragon": "a dragon", "serpent": "a snake",
       "arthropod": "a spider or insect", "kaiju": "a huge monster", "marine": "a fish or sea creature",
       "floating": "a floating spirit or ghost"}
VOICES = ("a game developer typing a short order", "a novelist describing the moment", "a child asking for it", "a film director on set",
          "someone whose first language is not English, in simple words", "an animator naming what the body parts do",
          "a player describing what their character should do", "a sports or stage teacher giving an instruction",
          "someone who describes only what is seen, without the usual verb for it", "someone who uses an idiom or an old-fashioned word for it",
          "a narrator in one long sentence that also says where or why", "a very short request of two to five words")
EACH = 12                   # sentences asked for in one voice, and read back at a time


def ask_model(system: str, user: str, schema: dict, temperature: float, *, url: str = "http://127.0.0.1:11434",
              model: str = "qwen3.5:9b") -> dict:
    body = {"model": model, "stream": False, "think": False, "format": schema, "keep_alive": "5m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_ctx": 4096}}
    request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=300) as reply:
                return json.loads(json.loads(reply.read())["message"]["content"])
        except (OSError, ValueError):
            time.sleep(5)
    return {}


def _list(name: str, items: dict, count: int) -> dict:
    return {"type": "object", "required": [name],
            "properties": {name: {"type": "array", "items": items, "minItems": count, "maxItems": count}}}


def _known(family: str) -> str:
    from .direct import MEANS, actions_for

    return "\n".join(f"- {action}: {MEANS[action]}" for action in actions_for(family))


def write_cell(family: str, action: str, ask=ask_model) -> list[str]:
    from .direct import MEANS

    system = (f"People ask an animator to move {WHO[family]}. These are the actions the animator knows:\n{_known(family)}\n"
              "You write requests that people could type. Every request asks for exactly one action, and a careful reader of the list must "
              "choose that action and no other. Vary verbs, length, subject and viewpoint; no two alike.")
    got = []
    for voice in VOICES:
        got += ask(system, f"Write {EACH} requests for the action '{action}' ({MEANS[action]}). Voice: {voice}.",
                   _list("requests", {"type": "string"}, EACH), 1.0).get("requests", [])
    return sorted({text.strip().strip('"').strip() for text in got if isinstance(text, str) and 3 < len(text.strip()) < 180})


def read_back(family: str, texts: list[str], ask=ask_model) -> list[str | None]:
    """The action the model names for each sentence, not told what it was written for; None where it did not answer."""
    from .direct import actions_for

    system = (f"Each numbered line is a request for one movement of {WHO[family]}. Name the action it asks for. Choose only from this "
              f"list:\n{_known(family)}\nAnswer with JSON: one action for each line, in order.")
    out: list[str | None] = []
    for start in range(0, len(texts), EACH):
        part = texts[start:start + EACH]
        answer = ask(system, "\n".join(f"{n + 1}. {text}" for n, text in enumerate(part)),
                     _list("actions", {"type": "string", "enum": actions_for(family)}, len(part)), 0).get("actions", [])
        out += answer if len(answer) == len(part) else [None] * len(part)
    return out


def write_sentences(out: Path, ask=ask_model, log=print) -> dict:
    """{"FAMILY|ACTION": [[sentence, action it was read back as], ...]}. Saved after each cell; a rerun continues."""
    from .direct import actions_for

    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for family in WHO:
        for action in actions_for(family):
            if (key := f"{family}|{action}") in done:
                continue
            texts = write_cell(family, action, ask)
            done[key] = [list(pair) for pair in zip(texts, read_back(family, texts, ask))]
            out.write_text(json.dumps(done, indent=0, ensure_ascii=False), encoding="utf-8")
            log(f"{key}: {len(texts)} sentences, {sum(back == action for _, back in done[key])} read back the same")
    return done


def exam_sentences(*files: Path) -> set[str]:
    """Every sentence of the wording exams, development and reserved, without case and punctuation. None of them may be learned,
    whoever wrote it: the reader is tested on them."""
    exams = [json.loads(Path(file).read_text(encoding="utf-8")) for file in files]
    return {_name(text) for exam in exams for split in ("dev", "confirm") for by in exam.get(split, {}).values()
            for texts in by.values() for text in texts}


def agreed(written: dict, hold_out: set[str] = frozenset()) -> list[tuple[str, str, str]]:
    """(family, sentence, action) of the sentences that were read back as what they were written for, and as one action only.
    A sentence of ``hold_out`` (``exam_sentences``) is left out."""
    said: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for key, pairs in written.items():
        family, action = key.split("|")
        for text, back in pairs:
            if back == action and _name(text) not in hold_out:
                said[family, text].add(action)
    return [(family, text, next(iter(actions))) for (family, text), actions in sorted(said.items()) if len(actions) == 1]


def fit(captions: list[tuple[str, str, str]], written: list[tuple[str, str, str]], encoder: str | Path, out: Path, *, steps: int = 3000,
        batch: int = 192, written_share: float = 0.75, encoder_lr: float = 3e-5, seed: int = 0, device: str | None = None, log=print) -> dict:
    """Train the sentence encoder and its head together and save both in ``out``. Three quarters of the draws are ``written``
    sentences; within each part an action is drawn with the square root of its count, so a common one does not crowd out the rest."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .direct import actions_for

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    draw = np.random.default_rng(seed)
    rows = captions + written
    families = sorted({row[0] for row in rows})
    actions = sorted({row[2] for row in rows} | {action for family in families for action in actions_for(family)})
    offered = torch.tensor([[action in actions_for(family) for action in actions] for family in families])
    family_of = torch.tensor([families.index(row[0]) for row in rows])
    action_of = torch.tensor([actions.index(row[2]) for row in rows])
    weight = torch.zeros(len(rows), dtype=torch.double)
    for part, start, share in ((captions, 0, 1 - written_share), (written, len(captions), written_share)):
        count = collections.Counter((row[0], row[2]) for row in part)
        w = torch.tensor([count[row[0], row[2]] ** -0.5 for row in part], dtype=torch.double)
        w *= offered[family_of[start:start + len(part)], action_of[start:start + len(part)]]      # an action its body is not offered cannot be asked for
        if len(part) and w.sum() > 0:
            weight[start:start + len(part)] = w * share / w.sum()
    tokenizer = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder).float().to(device).train()
    inputs = model.config.hidden_size + len(families)
    head = make_head(inputs, len(actions)).to(device).train()
    optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": encoder_lr}, {"params": head.parameters(), "lr": 1.5e-3}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / 200) * max(0.02, 1 - step / steps))
    mask = offered.to(device)
    for step in range(steps):
        pick = torch.multinomial(weight, batch, replacement=True)
        texts = []
        for n in pick.tolist():                                      # people type in lower case and leave the full stop out
            text, chance = rows[n][1], draw.random(2)
            text = text.lower() if chance[0] < 0.3 else text
            texts.append(text.rstrip(". ") if chance[1] < 0.4 else text)
        family = family_of[pick].to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            tokens = tokenizer(texts, padding=True, truncation=True, max_length=48, return_tensors="pt", pad_to_multiple_of=8).to(device)
            states, keep = model(**tokens).last_hidden_state, tokens["attention_mask"][..., None]
            vector = torch.nn.functional.normalize(((states * keep).sum(1) / keep.sum(1)).float(), dim=-1)
            logits = head(torch.cat([vector, torch.nn.functional.one_hot(family, len(families)).float()], 1))
        chance_of = logits.float().masked_fill(~mask[family], -1e4).log_softmax(-1)
        right = -chance_of.gather(1, action_of[pick].to(device)[:, None])[:, 0]
        even = -chance_of.masked_fill(~mask[family], 0).sum(1) / mask[family].sum(1)
        loss = (0.9 * right + 0.1 * even).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            log(f"step {step + 1} loss {float(loss.detach()):.3f}")
    (out / "encoder").mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(out / "encoder", safe_serialization=True)
    tokenizer.save_pretrained(out / "encoder")
    summary = {"families": families, "actions": actions, "inputs": inputs, "encoder": str(out / "encoder"),
               "captions": len(captions), "written": len(written)}
    torch.save({"head": {name: value.cpu() for name, value in head.state_dict().items()}} | summary, out / "reader.pt")
    return summary | {"final_loss": float(loss.detach())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("write")
    write.add_argument("--out", type=Path, required=True)
    train = sub.add_parser("fit")
    train.add_argument("--cache", type=Path, required=True, help="the training cache whose captions are learned")
    train.add_argument("--sentences", type=Path, required=True, help="what `write` made")
    train.add_argument("--encoder", required=True, help="a folder or hub id of a public sentence encoder")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--steps", type=int, default=3000)
    train.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "write":
        write_sentences(args.out)
        return
    from .manifest import data_root

    exams = [data_root() / "train" / name for name in ("exam-wording-v1/wording.json", "exam-wording-v2/confirm.json")]
    if missing := [str(exam) for exam in exams if not exam.exists()]:
        parser.error(f"the exams' sentences must be kept out of the training, and these files are missing: {', '.join(missing)}")
    held = exam_sentences(*exams)
    index = json.loads((args.cache / "index.json").read_text(encoding="utf-8"))
    captions = [row for row in caption_rows(index) if _name(row[1]) not in held]
    written = agreed(json.loads(args.sentences.read_text(encoding="utf-8")), held)
    print(json.dumps(fit(captions, written, args.encoder, args.out, steps=args.steps, seed=args.seed)))


if __name__ == "__main__":
    main()
