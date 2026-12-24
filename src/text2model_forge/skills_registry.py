"""Repair skills: ``skills/<name>/SKILL.md`` (open Agent Skills format) plus ``skill.toml`` (docs/plan.md N.4 item 5).

A skill is loaded in two steps, as the format intends: by name and one-line description first (``shortlist``),
which is all the supervisor's first call sees; and in full (``body``) only once chosen, for the call that sets the
operation's bounded arguments. ``skill.toml`` holds the typed parts, which code checks:

* ``name``, the folder name;
* ``stage``, a stage with an optimizer catalog;
* ``operation``, an operation that stage's catalog offers (AGENTS.md: a catalog entry nothing reads is dead code,
  and so is a skill for an operation no stage offers);
* ``evidence``, ``invalidates`` and ``verification``.

``SKILL.md`` starts with front matter that repeats the name and gives the ``description``.
"""
from __future__ import annotations

import re
import tomllib
from functools import lru_cache
from importlib.resources import files

from pydantic import Field

from .schemas import StrictModel

_FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


class Skill(StrictModel):
    name: str
    stage: str
    operation: str
    description: str = Field(min_length=10, max_length=200)
    evidence: list[str] = Field(default_factory=list)
    invalidates: list[str] = Field(default_factory=list)
    verification: str = Field(min_length=10)


def _front_matter(text: str) -> dict[str, str]:
    match = _FRONT.match(text)
    if not match:
        return {}
    fields = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        if value:
            fields[key.strip()] = value.strip()
    return fields


@lru_cache(maxsize=1)
def available_skills() -> dict[str, Skill]:
    """Every packaged skill by name, checked against its folder, front matter and stage catalog."""
    from .stage_optimizer import CATALOGS, _op_id

    root = files("text2model_forge").joinpath("skills")
    skills: dict[str, Skill] = {}
    for folder in sorted(root.iterdir(), key=lambda item: item.name):
        if not folder.is_dir() or not folder.joinpath("skill.toml").is_file():
            continue
        typed = tomllib.loads(folder.joinpath("skill.toml").read_text(encoding="utf-8"))
        front = _front_matter(folder.joinpath("SKILL.md").read_text(encoding="utf-8"))
        skill = Skill(description=front.get("description", ""), **typed)
        if skill.name != folder.name or front.get("name") != skill.name:
            raise ValueError(f"skill {folder.name}: folder, skill.toml and SKILL.md must name it alike")
        catalog = CATALOGS.get(skill.stage)
        if catalog is None or skill.operation not in {_op_id(op) for op in catalog.operations}:
            raise ValueError(f"skill {skill.name}: {skill.stage} offers no operation {skill.operation!r}")
        skills[skill.name] = skill
    return skills


def for_operation(stage_id: str, operation: str) -> Skill | None:
    """The skill that teaches ``operation`` at ``stage_id``, if there is one."""
    return next((s for s in available_skills().values() if s.stage == stage_id and s.operation == operation), None)


def shortlist(stage_id: str, operations: list[str] | tuple[str, ...]) -> list[dict[str, str]]:
    """Name and description of each skill for the offered operations: the supervisor's first look."""
    found = [for_operation(stage_id, op) for op in operations]
    return [{"skill": s.name, "operation": s.operation, "description": s.description} for s in found if s]


def body(name: str) -> str:
    """The chosen skill's full SKILL.md, without its front matter."""
    if name not in available_skills():
        raise KeyError(f"no skill {name!r}")
    text = files("text2model_forge").joinpath("skills", name, "SKILL.md").read_text(encoding="utf-8")
    return _FRONT.sub("", text, count=1).strip()
