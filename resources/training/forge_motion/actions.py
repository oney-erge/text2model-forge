"""The action input of T2 (plan 4.3, 21 December): which of the listed actions is asked for, as an input of its own.

The model knew the action only through CLIP's sentence vector, and the vectors of two actions of one body are 0.88 alike at the
median (1 is the same sentence). The sentence decides the action in the first fifth of the flow, so a weak signal there comes out as
standing still. The reader already names the action from a closed list; this hands that name to the model beside the sentence.

Index 0 is no action and adds nothing: what a dropped action, the unconditional pass and a prompt nobody read use. The table starts
at zero, so a model tuned from a checkpoint without it begins as that checkpoint."""
from __future__ import annotations

NONE = "<none>"
DROPOUT = 0.15          # of the windows whose sentence is kept, so the sentence alone still works


def vocabulary(entries) -> list[str]:
    return [NONE] + sorted({entry["action"] for entry in entries if entry.get("action")})


def index_of(vocab: list[str] | None, action: str | None) -> int:
    return vocab.index(action) if vocab and action in vocab else 0
