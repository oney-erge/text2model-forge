"""Constrained text front end for the plate-armour kit."""

import json
import re
from typing import Annotated, Literal

from pydantic import Field, create_model

from ..schemas import StrictModel
from .program import Patch, Phase, Piece, Program, Retime, Sequence, SetPart, apply

Color = Annotated[str, Field(pattern=r"^#[A-Fa-f0-9]{6}$")]

RULES = """Extract one stylized, armoured biped. Give all paint colors as sRGB #rrggbb.
Keep the exact requested hex codes. Select beard for an open face with visible eyes and visor for a face mask.
Use war_mask for a full armoured faceplate, great_horns for oversized horns, axe for a double-bladed battle axe.
Only set ram_pauldrons to a paint color when sculpted ram shoulder plates were requested.
Use heavy_plate for broad, heavy armour. Set braided_beard to a color only for a braid below a visor.
For an unsupported character, body, weapon or action set supported=false. Default to no weapon,
no shield and no cape when omitted. Use an empty action list when no movement is requested.
Keep every action in order. Walking lasts two seconds, jumping one second and waiting one second
unless otherwise specified. Never substitute a different weapon or motion."""


class Beat(StrictModel):
    action: Literal["walk", "jump", "wait"]
    seconds: float = Field(ge=0.5, le=8)


class ArmourDesign(StrictModel):
    supported: bool
    armour: Color
    face: Literal["beard", "visor", "war_mask"]
    hair_or_mask: Color
    helmet: Literal["horned", "spiked", "plain", "great_horns", "none"]
    ram_pauldrons: Color | None = None
    heavy_plate: bool = False
    braided_beard: Color | None = None
    cape_style: Literal["pleated", "flared"] = "pleated"
    shield_style: Literal["round", "knotwork"] = "round"
    cape: Color | None
    shield: Color | None
    weapon: Literal["sword", "mace", "flamberge", "axe", "none"]
    actions: list[Beat] = Field(max_length=8)

    def program(self, request):
        if not self.supported:
            raise ValueError("outside the armour kit")
        # A visible face or closed visor is an explicit design constraint.
        open_face = re.search(r"\bopen face\b", request, re.IGNORECASE)
        closed = re.search(r"\bclosed visor\b", request, re.IGNORECASE)
        if open_face and closed:
            raise ValueError("conflicting face requirements")
        face = self.face
        if open_face:
            face = "beard"
        elif closed and face == "beard":
            face = "visor"
        if self.braided_beard and face == "beard":
            raise ValueError("the braided beard requires a visor")
        parts = [
            Piece(
                id="body",
                kind="skin",
                shape="bulwark" if self.heavy_plate else "plate",
                paint=self.armour,
            ),
            Piece(
                id="head",
                kind="skin",
                parent="body",
                socket="neck",
                shape=face,
                paint=self.hair_or_mask,
                protect=["left_eye", "right_eye"],
            ),
        ]
        if self.helmet != "none":
            parts.append(
                Piece(
                    id="helmet",
                    kind="rigid_mounted",
                    parent="head",
                    socket="crown",
                    shape=self.helmet,
                    paint=self.armour,
                )
            )
        if self.braided_beard:
            parts.append(
                Piece(
                    id="beard",
                    kind="rigid_mounted",
                    parent="head",
                    socket="chin",
                    shape="braided",
                    paint=self.braided_beard,
                )
            )
        if self.ram_pauldrons:
            parts.append(
                Piece(
                    id="pauldrons",
                    kind="rigid_mounted",
                    parent="body",
                    socket="shoulders",
                    shape="ram",
                    paint=self.ram_pauldrons,
                )
            )
        if self.cape:
            parts.append(
                Piece(
                    id="cape",
                    kind="cloth",
                    parent="body",
                    socket="shoulders",
                    shape=self.cape_style,
                    paint=self.cape,
                )
            )
        if self.weapon != "none":
            parts.append(
                Piece(
                    id="weapon",
                    kind="rigid_held",
                    parent="body",
                    socket="hand_right",
                    shape=self.weapon,
                    paint="#C6E4F1",
                )
            )
        if self.shield:
            parts.append(
                Piece(
                    id="shield",
                    kind="rigid_mounted",
                    parent="body",
                    socket="forearm_left",
                    shape=self.shield_style,
                    paint=self.shield,
                )
            )
        return Program(
            version=1,
            asset="vanguard",
            brief=request,
            parts=parts,
            phases=[
                Phase(
                    id=f"{a.action}_{i + 1}",
                    action=a.action,
                    seconds=a.seconds,
                    target="body",
                    words=a.action,
                )
                for i, a in enumerate(self.actions)
            ],
        )


def ask_kit(program: Program, request: str, client, model: str) -> Patch:
    """Limit proposals to operations the selected kit can actually perform."""
    from .biped import SLOTS, _validate

    parts = _validate(program)
    if not request.strip() or len(request) > 2000:
        raise ValueError("one short edit required")
    options = ["unsupported"]
    for part in parts.values():
        options.append("paint " + part.id)
        for shape in sorted(SLOTS[part.id][3] - {part.shape}):
            options.append(f"shape {part.id} {shape}")
    options.extend("rate " + p.id for p in program.phases)
    options.extend("append " + action for action in ("walk", "wait", "jump"))
    words = set(re.findall("[a-z0-9_]+", request.lower()))
    # An explicit new shape, hex colour, multiplier or appended action restricts
    # the operation set before decoding. Unknown requests may always abstain.
    shapes = [x for x in options if x.startswith("shape ") and x.split()[-1] in words]
    rates = [
        x
        for x in options
        if x.startswith("rate ")
        and (x.split()[1].split("_")[0] in words or x.split()[1] in words)
    ]
    append = [x for x in options if x.startswith("append ") and x.split()[1] in words]
    colors = re.findall(r"#[0-9a-fA-F]{6}\b", request)
    speed = re.findall(r"\b\d+(?:\.\d+)?\b", request)
    if colors:
        choices = [
            x for x in options if x.startswith("paint ") and x.split()[1] in words
        ]
        options = [
            "unsupported",
            *(choices or [x for x in options if x.startswith("paint ")]),
        ]
    elif shapes:
        options = ["unsupported", *shapes]
    elif speed and rates and words & {"times", "speed", "rate"}:
        options = ["unsupported", *rates]
    elif append and words & {"append", "after", "then", "add"}:
        choices = [
            x for x in append if x.split()[1] not in {p.action for p in program.phases}
        ]
        options = ["unsupported", *(choices or append)]
    selection = create_model(
        "KitOperation",
        __base__=StrictModel,
        operation=(Literal[tuple(options)], ...),
        value=(str, ...),
    )
    response = client.request(
        model=model,
        response_model=selection,
        temperature=0,
        max_attempts=2,
        messages=[
            {
                "role": "system",
                "content": "Choose one operation. Existing parts and phases stay unless explicitly edited. "
                "For paint use #rrggbb as value, rate uses a multiplier as text, append takes seconds "
                "as text (default 1). For shape changes use empty value. Use unsupported if unsure.",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "available_operations": options,
                        "parts": {p.id: p.shape for p in program.parts},
                        "timeline": [p.model_dump() for p in program.phases],
                        "edit": request,
                    }
                ),
            },
        ],
    )
    if response.operation == "unsupported":
        raise ValueError("outside the kit editor")
    op, target, *args = response.operation.split()
    if op == "shape":
        edit = SetPart(op=op, part=target, value=args[0])
    elif op == "paint":
        from .material import linear_rgb

        if len(colors) > 1:
            raise ValueError("choose one color")
        color = colors[0] if colors else response.value
        linear_rgb(color)
        edit = SetPart(op=op, part=target, value=color)
    elif op == "rate":
        value = float(speed[0] if len(speed) == 1 else response.value)
        if "times" in words and "current" in words:
            value *= next(p.rate for p in program.phases if p.id == target)
        edit = Retime(op=op, phase=target, value=value)
    else:
        if target not in words:
            raise ValueError("cannot append an unrequested action")
        phase = Phase(
            id=f"{target}_{len(program.phases) + 1}",
            action=target,
            target="body",
            seconds=float(response.value),
            words=request[:400],
        )
        edit = Sequence(op="sequence", phases=[*program.phases, phase])
    patch = Patch(base=program.revision, edits=[edit])
    _validate(apply(program, patch))
    return patch
