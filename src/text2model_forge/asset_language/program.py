"""A versioned description of physical parts and an ordered performance.

The author describes intent. Only a coordinator can associate it with files, rig joints
and measured times. Recipe hashes describe proposed work, never completed builds.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, StrictFloat, TypeAdapter, field_validator, model_serializer, model_validator

from ..articulation.behaviour import BEHAVIOUR_PART_KIND, Behaviour, behaviour_owner
from ..articulation.contracts import AuthoredAction, MotionPhase, MotionProgram, Part, PhaseIntent
from ..schemas import StrictModel
from .anatomy import Anatomy, Command
from .locomotion import Gait
from .controls import Track, check_backend, validate_tracks

Id = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,47}$")]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Text = Annotated[str, Field(min_length=1, max_length=400, pattern=r"\S")]
Rate = Annotated[StrictFloat, Field(ge=0.5, le=1.5, allow_inf_nan=False)]
Seconds = Annotated[StrictFloat, Field(ge=0.01, le=300, allow_inf_nan=False)]
Scalar = Annotated[StrictFloat, Field(ge=-1000, le=1000, allow_inf_nan=False)]
Vector = tuple[Scalar, Scalar, Scalar]
Kind = Literal["skin", "static", "rigid_held", "rigid_mounted", "rigid_jointed", "cloth", "rod"]
Action = AuthoredAction
BEHAVIOUR = TypeAdapter(Behaviour)


def key(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


MOST = 5_000_000  # places on a land that are tried for one kind of thing
POINTS = {"right", "aim", "left", "left_aim", "rf", "lf"}


class Box(StrictModel):
    """An explicit blockout in metres, with pivot relative to the parent pivot."""

    pivot: Vector
    centre: Vector
    size: Vector

    @model_validator(mode="after")
    def positive(self) -> Self:
        if min(self.size) < 0.0001:
            raise ValueError("nonpositive or too small box")
        return self


Looks = Annotated[str, Field(min_length=1, max_length=900, pattern=r"\S")]


class Sculpt(StrictModel):
    """Words a local image and geometry model turn into this part, and the numbers a picture cannot give."""

    looks: Looks
    size: Annotated[StrictFloat, Field(ge=0.05, le=40, allow_inf_nan=False)] = Field(
        description="Metres. Height of a body or set piece, length of held equipment")
    seed: Annotated[int, Field(ge=0, lt=2**32, strict=True)] = 42
    grip: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] = Field(
        0.5, description="Where a hand holds it, as a fraction of the length from the lower end")
    roll: Annotated[StrictFloat, Field(ge=-180, le=180, allow_inf_nan=False)] = Field(
        0.0, description="Degrees about its own length. At zero the drawn side faces the actor's heading")
    deep: Annotated[StrictFloat, Field(ge=0.02, le=40, allow_inf_nan=False)] | None = Field(
        None, description="Metres from its front to where it is cut off. A drawing from the front does not say how far a building goes back")
    back: Looks | None = Field(
        None, description="What held equipment looks like from behind, if that is not its front again")
    way: Literal["drawn"] | None = Field(
        None, description="drawn: held equipment stays the way up it was drawn. If omitted, the heavy end of a sword, an axe or a club goes up, "
                          "or the end that is far from a crossguard. A candlestick has a heavy foot and shears have a heavy grip")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {name: value for name, value in handler(self).items() if value is not None}


class Picture(StrictModel):
    """Words a local image model paints for this part, with no geometry of its own."""

    use: Literal["surface", "icon", "scene", "object", "effect"] = Field(
        description="surface: one material seen straight on. icon: a painting that fills its square. "
                    "scene: a tall painting that fills a page. object: one thing cut out. effect: fire, light or smoke that shows what is behind it")
    looks: Looks
    size: Annotated[StrictFloat, Field(ge=0.05, le=100, allow_inf_nan=False)] = Field(description="Metres the picture covers")
    seed: Annotated[int, Field(ge=0, lt=2**32, strict=True)] = 42
    turn: Annotated[StrictFloat, Field(ge=-180, le=180, allow_inf_nan=False)] | None = Field(
        None, description="Degrees the finished object or effect leans to the right. Things are drawn upright; a sword fills a square better at a slant, and a flame that flies points along its way")
    view: Literal["above", "wide"] | None = Field(
        None, description="above: the object lies on the ground, like a trap or a puddle, and is seen from in front and above. Upright and from the front if omitted. "
                          "wide: a scene that lies across, for a screen. It stands upright if omitted")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {name: value for name, value in handler(self).items() if value is not None}

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.turn is not None and self.use not in ("object", "effect"):
            raise ValueError("only an object or an effect can be turned. The other pictures fill their page")
        if self.view == "above" and (self.use != "object" or self.turn is not None):
            raise ValueError("only an object can be seen from above, and it lies on the ground, so it is not turned")
        if self.view == "wide" and self.use != "scene":
            raise ValueError("only a scene can be wide")
        return self


class Strewn(StrictModel):
    """Many of one thing on a measured land, where one of its maps says that they belong. The program needs only the name of the thing."""

    thing: Id
    on: Literal["ground", "rock", "loose", "wet", "water", "hollow", "ridge", "shade", "open"] = Field(
        description="The map that says where. ground is what neither rock, loose stones, wet ground nor water covers. shade is what lies under the things that the lines before give shades, and open is the ground outside of it")
    each: Annotated[StrictFloat, Field(ge=0.01, le=1e8, allow_inf_nan=False)] = Field(description="Square metres for one of them, where the map is full")
    smallest: Annotated[StrictFloat, Field(ge=0.05, le=20, allow_inf_nan=False)] = Field(1.0, description="Times its own size")
    largest: Annotated[StrictFloat, Field(ge=0.05, le=20, allow_inf_nan=False)] = 1.0
    sunk: Annotated[StrictFloat, Field(ge=0, le=0.9, allow_inf_nan=False)] = Field(0.0, description="How much of its height is in the ground")
    leans: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] = Field(0.0, description="0 stands upright like a tree, 1 lies on the slope like a stone")
    groups: Annotated[StrictFloat, Field(ge=1, le=5000, allow_inf_nan=False)] | None = Field(None, description="Metres. They stand in groups about this wide, with open places between them")
    above: Annotated[StrictFloat, Field(ge=-500, le=9000, allow_inf_nan=False)] | None = Field(None, description="Metres over the sea from which there are any")
    below: Annotated[StrictFloat, Field(ge=-500, le=9000, allow_inf_nan=False)] | None = Field(None, description="Metres over the sea up to which there are any, such as the line of the trees")
    shades: Annotated[StrictFloat, Field(gt=0, le=50, allow_inf_nan=False)] | None = Field(None, description="Metres from its foot, at its own size, that lie under it. All of them together make the map shade")
    near: Annotated[StrictFloat, Field(ge=1, le=5000, allow_inf_nan=False)] | None = Field(None, description="Metres. It is not set one by one. The engine gets the line and grows it this far around the eye")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {name: value for name, value in handler(self).items() if value is not None}

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.smallest > self.largest:
            raise ValueError("the smallest is larger than the largest")
        if self.above is not None and self.below is not None and self.above >= self.below:
            raise ValueError("nothing is above the one height and below the other")
        if self.near is None and (self.each < 1 or (self.groups or 10) < 10):
            raise ValueError("what is closer together than a square metre, or in groups of less than ten metres, needs near. Then the engine grows it around the eye")
        if self.near is not None and self.shades is not None:
            raise ValueError("what grows around the eye is on no map, so it shades nothing")
        return self


class Scan(StrictModel):
    """Something real that a library gives away to everybody. It is taken as it is, and no model draws any of it."""

    use: Literal["surface", "object", "sky", "land"] = Field(
        description="surface: one material that repeats, with its relief and its gloss. object: a thing with its own paint. sky: the light and the sight all around. "
                    "land: a square of measured ground as a height map, with maps of what lies where")
    source: Annotated[str, Field(pattern=r"^[a-z]+:[A-Za-z0-9_.,-]{1,100}$")] = Field(description="LIBRARY:NAME, as program find lists it")
    size: Annotated[StrictFloat, Field(ge=0.05, le=20000, allow_inf_nan=False)] | None = Field(
        None, description="Metres. Width of a surface, height of an object, side of a land. As it was scanned if omitted, but a land needs one")
    piece: Annotated[int, Field(ge=1, le=64, strict=True)] | None = Field(None, description="Which one, where the library keeps several things in one file")
    squares: Annotated[int, Field(ge=1, le=32, strict=True)] | None = Field(
        None, description="A land comes as models too, cut into this many squares along a side. An engine loads and hides each on its own")
    strewn: list[Strewn] = Field(default_factory=list, max_length=64, description="What stands and lies on a land")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {name: value for name, value in handler(self).items() if value is not None and value != []}

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.use != "object" and self.piece is not None:
            raise ValueError("only an object comes in pieces")
        if self.use == "sky" and self.size is not None:
            raise ValueError("a sky has no size")
        if self.use != "land" and self.squares is not None:
            raise ValueError("only a land is cut into squares")
        if self.use == "land" and (self.size or 0) < 500:
            raise ValueError("say how much of the land you want: size and the metres of one side, from 500 to 20000")
        if self.use != "land" and (self.size or 0) > 100:
            raise ValueError("only a land is larger than 100 metres")
        if self.use != "land" and self.strewn:
            raise ValueError("things are strewn on a land")
        if len({(s.thing, s.on, s.near is None) for s in self.strewn}) < len(self.strewn):
            raise ValueError("strew a thing once on each map")
        for i, s in enumerate(self.strewn):
            if s.near is None and self.size**2 / s.each > MOST:
                raise ValueError(f"one {s.thing} on {s.each:g} square metres is too many to set one by one on this land. Give at least {self.size**2 / MOST:.0f}, or near and the metres around the eye in which the engine grows them")
            if s.on in ("shade", "open") and not any(before.shades for before in self.strewn[:i]):
                raise ValueError(f"no line before that of {s.thing} says how far something shades the ground")
        return self


class Drape(StrictModel):
    """The long clothes of a sculpted body hang from its waist on joints of their own, and do not bend with the legs."""

    waist: Annotated[StrictFloat, Field(gt=0.2, lt=0.9, allow_inf_nan=False)] | None = Field(None, description="Where they begin to hang, as a share of the height. Measured if omitted")
    hem: Annotated[StrictFloat, Field(ge=0.02, lt=0.8, allow_inf_nan=False)] | None = Field(None, description="Where they end. Measured if omitted")
    strips: bool = Field(False, description="Only what hangs between the legs swings, such as a loincloth or a tabard. Both legs keep all of their skin")

    @model_validator(mode="after")
    def falls(self) -> Self:
        if self.waist and self.hem and self.hem >= self.waist:
            raise ValueError("the hem of a drape lies below its waist")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {name: value for name, value in handler(self).items() if value not in (None, False)}


class Base(StrictModel):
    """A drawing that this part's own drawing starts from. Parts with one base share its build, its crest or its masonry."""

    looks: Looks
    seed: Annotated[int, Field(ge=0, lt=2**32, strict=True)] = 42
    keep: Annotated[StrictFloat, Field(ge=0.05, le=0.95, allow_inf_nan=False)] = Field(
        0.25, description="How much of it stays. The outline survives low values. From 0.4 the words change little")
    figure: Text | None = Field(None, description="Who the drawing shows, if it is the body of one figure and not a build that several share")
    dress: Looks | None = Field(None, description="What the group of that figure wears")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {name: value for name, value in handler(self).items() if value is not None}


class Piece(StrictModel):
    id: Id
    kind: Kind
    parent: Id | None = None
    socket: Id | None = None
    shape: Text
    paint: Text
    protect: list[Id] = Field(default_factory=list, max_length=16)
    box: Box | None = None
    sculpt: Sculpt | None = None
    picture: Picture | None = None
    scan: Scan | None = None
    landmarks: dict[Id, Vector] = Field(default_factory=dict, max_length=16)
    base: Base | None = None
    drape: Drape | None = None
    free_arms: bool = False
    fit_grip: bool = False
    facts: list[Text] = Field(default_factory=list, max_length=8, description="What a drawing of this part has to show")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        # Revisions hash the exact v1 dictionary, so an unused field must not appear.
        data = handler(self)
        if self.sculpt is None:
            data.pop("sculpt", None)
        if self.picture is None:
            data.pop("picture", None)
        if self.scan is None:
            data.pop("scan", None)
        if not self.landmarks:
            data.pop("landmarks", None)
        if self.base is None:
            data.pop("base", None)
        for flag in ("free_arms", "fit_grip"):
            if not getattr(self, flag):
                data.pop(flag, None)
        if self.drape is None:
            data.pop("drape", None)
        if not self.facts:
            data.pop("facts", None)
        return data

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.sculpt and (self.box or self.kind not in {"skin", "static", "rigid_held", "rigid_mounted"}):
            raise ValueError("only a body, a set piece or rigid equipment without a box can be sculpted")
        if self.picture and (self.sculpt or self.box or self.kind != "static"):
            raise ValueError("a picture belongs to a static part that is not sculpted")
        if self.scan and (self.sculpt or self.picture or self.box or self.kind != "static"):
            raise ValueError("a scan belongs to a static part that is neither sculpted nor drawn")
        if self.landmarks and not self.sculpt:
            raise ValueError("landmarks correct a sculpted part")
        if self.free_arms and (self.id != "body" or self.kind != "skin" or not self.sculpt or self.drape):
            raise ValueError("free_arms needs a sculpted body without drape")
        if self.fit_grip and (self.id not in ("weapon", "offhand") or self.kind != "rigid_held" or not self.sculpt):
            raise ValueError("fit_grip needs a sculpted weapon or offhand shaft")
        if self.drape and not (self.sculpt and self.kind == "skin"):
            raise ValueError("drape hangs the clothes of a sculpted body")
        if self.facts and not (self.sculpt or self.picture):
            raise ValueError("must describes a drawing, so the part needs a sculpt or picture line first")
        if self.base and not (self.sculpt or self.picture):
            raise ValueError("base starts a drawing, so the part needs a sculpt or picture line")
        if (self.parent is None) != (self.socket is None):
            raise ValueError("a mounted part needs a parent and socket")
        if not self.parent and self.kind not in {"static", "skin"}:
            raise ValueError("root must be skin or static")
        if len(set(self.protect)) != len(self.protect):
            raise ValueError("duplicate protected region")
        return self

    @property
    def made(self) -> bool:
        """Whether this part gets its look from outside the program: a model here draws it, or a library has it."""
        return bool(self.sculpt or self.picture or self.scan)

    @property
    def solid(self) -> bool:
        """Whether that is a thing with a shape, which can stand anywhere."""
        return bool(self.sculpt or (self.scan and self.scan.use == "object"))

    @property
    def covers(self) -> float | None:
        """Metres that one repeat of its surface covers. A scan may leave that to the library, which is zero here."""
        words = self.picture or self.scan
        return (words.size or 0.0) if words and words.use == "surface" else None

    def part(self) -> Part:
        attrs = {
            "rigid_held": {"socket_joint_id": self.socket, "grip_point": (0, 0, 0), "grip_axis": (0, 1, 0)},
            "rigid_mounted": {"socket_joint_id": self.socket},
            "rigid_jointed": {"joint_id": self.socket},
            "cloth": {"pin_joint_ids": [self.socket]},
            "rod": {"anchor_joint_id": self.socket},
        }.get(self.kind, {})
        behaviour = BEHAVIOUR.validate_python({"behaviour": self.kind, **attrs})
        return Part(
            part_id=self.id,
            kind=BEHAVIOUR_PART_KIND[self.kind],
            behaviour=behaviour,
            confidence=0,
            owner_joint_id=behaviour_owner(behaviour),
            user_words=self.shape,
        )


class Phase(StrictModel):
    id: Id
    action: Action
    target: Id
    seconds: Seconds
    rate: Rate = 1.0
    words: Text
    commands: dict[Id, Command] = Field(default_factory=dict, max_length=192)
    gait: Gait | None = None
    strike: Id | None = Field(None, description="Named attack for a swing or shot. The weapon chooses one if omitted")

    @model_validator(mode="after")
    def attacks(self) -> Self:
        if self.strike and self.action not in {"swing", "shoot"}:
            raise ValueError("a strike belongs to a swing or a shot")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if not self.commands:
            data.pop("commands", None)
        if self.gait is None:
            data.pop("gait", None)
        if self.strike is None:
            data.pop("strike", None)
        return data


AimComponent = Annotated[StrictFloat, Field(ge=-1, le=1, allow_inf_nan=False)]
WeaponProfile = Literal["sword", "mace", "staff"]
SHAPE_PROFILE: dict[str, WeaponProfile] = {
    "sword": "sword", "flamberge": "sword", "mace": "mace", "axe": "mace", "staff": "staff",
}


class Beat(StrictModel):
    """One named pose in a phase. Vectors use out (weapon side), forward, up."""

    phase: Id
    name: Id
    t: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False, description="Fraction of this phase")
    grip: tuple[
        Annotated[StrictFloat, Field(ge=-1, le=1.7, allow_inf_nan=False)],
        Annotated[StrictFloat, Field(ge=-0.9, le=1.6, allow_inf_nan=False)],
        Annotated[StrictFloat, Field(ge=-1.6, le=1.5, allow_inf_nan=False)],
    ] = Field(description="Chest to grip in arm lengths")
    aim: tuple[AimComponent, AimComponent, AimComponent] = Field(description="Direction from grip to tip")
    turn: StrictFloat = Field(ge=-60, le=60, allow_inf_nan=False, description="Torso turn in degrees")
    sink: StrictFloat = Field(ge=0, le=0.22, allow_inf_nan=False, description="Drop in leg lengths")
    lean: StrictFloat = Field(ge=-15, le=40, allow_inf_nan=False, description="Forward lean in degrees")

    @model_validator(mode="after")
    def direction(self) -> Self:
        if not any(self.aim):
            raise ValueError("aim must be a nonzero direction")
        return self


class WeaponMotion(StrictModel):
    """Bind one hand-held part for the full performance, with sparse pose overrides."""

    part: Id
    profile: Literal["auto", "sword", "mace", "staff"]
    beats: list[Beat] = Field(default_factory=list, max_length=512)

    def resolve_profile(self, shape: str) -> WeaponProfile:
        if shape not in SHAPE_PROFILE:
            raise ValueError(f"unsupported motion shape {shape}")
        return SHAPE_PROFILE[shape] if self.profile == "auto" else self.profile

    @model_validator(mode="after")
    def ordered(self) -> Self:
        names = set()
        previous = {}
        for beat in self.beats:
            if (beat.phase, beat.name) in names:
                raise ValueError(f"duplicate beat {beat.phase} {beat.name}")
            if beat.t <= previous.get(beat.phase, -1):
                raise ValueError(f"beat times must strictly increase in phase {beat.phase}")
            names.add((beat.phase, beat.name))
            previous[beat.phase] = beat.t
        return self


Lead = Literal["edge", "point"]
Feet = Literal["planted", "step", "lunge", "leap"]
Where = Literal["high-right", "high", "high-left", "right", "middle", "left", "low-right", "low", "low-left", "ground"]


class AttackKey(StrictModel):
    """One pose of an attack. Channels a key leaves out pass through it. Hands are in arm lengths from between the
    shoulders, feet and hips in leg lengths, angles in degrees. Right is negative X, up Y, forward Z."""

    t: Annotated[StrictFloat, Field(gt=0, lt=1, allow_inf_nan=False)]
    pose: dict[Literal["right", "aim", "left", "left_aim", "rf", "lf", "turn", "lean", "roll", "nod", "look", "sink", "ahead", "guard"],
               Annotated[list[Scalar], Field(min_length=1, max_length=3)]] = Field(min_length=1)

    @model_validator(mode="after")
    def sized(self) -> Self:
        for name, values in self.pose.items():
            if len(values) != (3 if name in POINTS else 1):
                raise ValueError(f"{name} takes {'three numbers' if name in POINTS else 'one number'}")
            if name in ("aim", "left_aim") and not any(values):
                raise ValueError(f"{name} needs a direction")
        return self


class Blow(StrictModel):
    """An attack described by its path. `blows` finds the poses."""

    start: Where = Field(description="Where the weapon gathers. Right and left are the figure's own")
    end: Where = Field(description="Where the weapon goes")
    lead: Lead = Field("edge", description="Cut or smash with the edge, or stab with the point")
    feet: Feet = Field("step", description="What the feet do")
    weight: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] = Field(0.4, description="From a quick flick at 0 to everything behind one slow blow at 1")

    @model_validator(mode="after")
    def moves(self) -> Self:
        if self.lead == "edge" and self.start == self.end:
            raise ValueError("a cut ends somewhere else than it starts")
        if self.start == "ground":
            raise ValueError("an attack can end in the ground, not start there")
        return self


class Temper(StrictModel):
    """How a figure moves, whatever it does. Everything at 0 is the plain motion."""

    weight: Annotated[StrictFloat, Field(ge=-1, le=1, allow_inf_nan=False)] = Field(0.0, description="Light on its feet at -1, massive at 1")
    fury: Annotated[StrictFloat, Field(ge=-1, le=1, allow_inf_nan=False)] = Field(0.0, description="Measured and tight at -1, wild and wide at 1")
    crouch: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] = Field(0.0, description="Upright at 0, low and bent forward at 1")


class Hands(StrictModel):
    """Hands with fingers that close around what a sculpted figure holds, in place of the fists its body was drawn with."""

    wide: Annotated[StrictFloat, Field(ge=0.04, le=0.14, allow_inf_nan=False)] | None = Field(
        None, description="How wide a fist is across its four fingers, as a fraction of the height. Measured on the body if omitted")
    firm: StrictBool = Field(False, description="What is held does not turn in the fist: it lies as the motion turns it. Its edge goes ahead in a blow if omitted")
    easy: StrictBool = Field(False, description="A wrist is at ease while the figure stands or walks: the fist goes along its shaft until the wrist is bent no further "
                             "than a resting hand's, and every movement begins and ends in that hold. As far as a wrist goes if omitted")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        # A program that does not say `easy` is the program it was before the word came.
        return {name: value for name, value in handler(self).items() if name != "easy" or value}


class Attack(StrictModel):
    """An attack written in the program, or in a file it shares, for a `strike` line to name. It has poses or a description."""

    id: Id
    contact: Annotated[StrictFloat, Field(gt=0, lt=1, allow_inf_nan=False)] | None = Field(None, description="Fraction of the phase at which the blow lands")
    both: bool = Field(False, description="Put the left hand on the weapon too")
    keys: list[AttackKey] = Field(default_factory=list, max_length=32)
    blow: Blow | None = None

    @model_serializer(mode="wrap")
    def compact(self, handler):
        data = handler(self)
        for name in ("contact", "keys") if self.blow else ("blow",):
            data.pop(name, None)
        return data

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if bool(self.blow) == (self.contact is not None):
            raise ValueError(f"{self.id} needs either the moment it lands, with key lines, or a path from one place to another")
        if self.blow and self.keys:
            raise ValueError(f"{self.id} is described by its path and takes no key lines")
        times = [k.t for k in self.keys]
        if times != sorted(set(times)):
            raise ValueError(f"key times of {self.id} must increase")
        return self


class Place(StrictModel):
    """One copy of a set piece on the ground: right, forward, heading in degrees, scale."""

    part: Id
    x: Scalar
    z: Scalar
    turn: Scalar = 0.0
    scale: Annotated[StrictFloat, Field(ge=0.05, le=20, allow_inf_nan=False)] = 1.0


class Scatter(StrictModel):
    """Copies of a set piece along both sides of the road, between two distances from its edge in metres."""

    part: Id
    count: Annotated[int, Field(ge=1, le=200, strict=True)]
    near: Scalar
    far: Scalar
    scale: Annotated[StrictFloat, Field(ge=0.05, le=20, allow_inf_nan=False)] = 1.0


class Layer(StrictModel):
    """Another surface on the ground of a drawn set, over the road where it lies on it: a pool, ash, a floor of planks."""

    part: Id
    x: Scalar
    z: Scalar
    width: Annotated[StrictFloat, Field(ge=0.1, le=400, allow_inf_nan=False)]
    length: Annotated[StrictFloat, Field(ge=0.1, le=400, allow_inf_nan=False)]
    turn: Scalar = 0.0
    edge: Literal["ragged", "straight"] = Field("ragged", description="ragged: a pool with a shore. straight: something laid by hands, with four corners")


class Extent(StrictModel):
    """How much ground a drawn set has, in metres. The road of the kit runs along its length."""

    width: Annotated[StrictFloat, Field(ge=2, le=400, allow_inf_nan=False)]
    length: Annotated[StrictFloat, Field(ge=2, le=400, allow_inf_nan=False)]


class Spot(StrictModel):
    x: Scalar
    z: Scalar


class Course(StrictModel):
    """The road of a drawn set: how wide it is, and the points its middle runs through from the far end to the near one."""

    width: Annotated[StrictFloat, Field(ge=0.2, le=100, allow_inf_nan=False)]
    points: list[Spot] = Field(min_length=2, max_length=32)
    edge: Literal["straight"] | None = Field(None, description="straight: laid stone that ends in a line. Grass creeps over the edge of any other road")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {name: value for name, value in handler(self).items() if value is not None}

    @model_validator(mode="after")
    def goes_on(self) -> Self:
        if any(a == b for a, b in zip(self.points, self.points[1:])):
            raise ValueError("two points of a path that follow each other are the same")
        return self


FACING = {"south": 0, "southeast": 45, "east": 90, "northeast": 135, "north": 180, "northwest": -135, "west": -90, "southwest": -45}  # degrees a figure turns


class Camera(StrictModel):
    """How sprites are drawn: degrees above the horizon and pixels for one metre. The view fits what it shows, unless
    it has a size of its own in metres with the height of its middle."""

    elevation: Annotated[StrictFloat, Field(ge=0, le=85, allow_inf_nan=False)]
    pixels: Annotated[int, Field(ge=8, le=1024, strict=True)]
    width: Annotated[StrictFloat, Field(gt=0, le=200, allow_inf_nan=False)] | None = None
    height: Annotated[StrictFloat, Field(gt=0, le=200, allow_inf_nan=False)] | None = None
    up: Scalar = 0.0
    directions: Literal[1, 4, 8] | tuple[Literal[tuple(FACING)], ...] = Field(1, description="How many sides of the figure are drawn, or the names of the ones a game shows")
    outline: Annotated[int, Field(ge=0, le=16, strict=True)] = 0

    @property
    def sides(self) -> tuple[str, ...]:
        """The names of the sides that are drawn. A figure that faces south looks at the camera."""
        return tuple(FACING)[::8 // self.directions] if isinstance(self.directions, int) else self.directions

    @field_validator("directions")
    @classmethod
    def once_each(cls, named):
        """Named sides stand in one order, so the order in which they were written changes nothing."""
        if isinstance(named, int):
            return named
        if not named or len(set(named)) != len(named):
            raise ValueError("name each direction once")
        return tuple(side for side in FACING if side in named)

    @model_validator(mode="after")
    def whole_view(self) -> Self:
        if (self.width is None) != (self.height is None) or (self.up and self.width is None):
            raise ValueError("a view has a width and a height, and only then a height of its middle")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None}


class Sheet(StrictModel):
    """One row of sprites: which phase to show, in how many frames and how fast. The blow lands on frame `contact`."""

    id: Id
    phase: Id
    frames: Annotated[int, Field(ge=1, le=64, strict=True)]
    fps: Annotated[StrictFloat, Field(gt=0, le=120, allow_inf_nan=False)]
    loop: bool = False
    contact: Annotated[int, Field(ge=1, le=62, strict=True)] | None = None
    view: Camera | None = Field(None, description="A camera of its own, for a page that shows the figure large. The program's camera if omitted")

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if self.view is None:
            data.pop("view", None)
        return data

    @model_validator(mode="after")
    def in_range(self) -> Self:
        if self.contact is not None and (self.loop or self.contact > self.frames - 2):
            raise ValueError("a contact frame needs a frame after it and cannot loop")
        return self


class Model(StrictModel):
    """What a real-time engine may spend on this: triangles of a figure or of each piece of a set, and lighter versions for far away."""

    faces: Annotated[int, Field(ge=100, le=10_000_000, strict=True)] = Field(description="Triangles at the closest distance")
    levels: Annotated[int, Field(ge=1, le=5, strict=True)] = Field(1, description="How many versions, each lighter than the one before")
    texture: Literal[256, 512, 1024, 2048, 4096, 8192] = Field(2048, description="Pixels along one side of the largest texture")


class Tone(StrictModel):
    """The range that drawn paint is held to, so parts drawn on different days still belong together.

    Each number is a middle value between 0 and 1. Paint inside the range is left alone. Paint outside it is moved to its edge."""

    light: Annotated[StrictFloat, Field(gt=0, lt=1, allow_inf_nan=False)] = Field(description="Mean lightness")
    contrast: Annotated[StrictFloat, Field(gt=0, lt=0.5, allow_inf_nan=False)] = Field(description="Spread of the lightness")
    color: Annotated[StrictFloat, Field(ge=0, lt=1, allow_inf_nan=False)] = Field(description="Mean strength of the color")
    within: Annotated[StrictFloat, Field(gt=0, le=1, allow_inf_nan=False)] = Field(
        0.15, description="How far from the middle paint may stay, as a fraction of it")


class Glow(StrictModel):
    """Paint of this color on every sculpted part gives light of its own, such as embers, runes and eyes."""

    paint: Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]
    strength: Annotated[StrictFloat, Field(gt=0, le=20, allow_inf_nan=False)] = 1.5
    reach: Annotated[StrictFloat, Field(gt=0, le=1, allow_inf_nan=False)] = Field(0.35, description="How much weaker than the named color still shines")


class Trail(StrictModel):
    """The streak a blade leaves in the air on the sprites of an attack. It follows the weapon's own path and is strongest where the blade is fastest."""

    paint: Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]
    seconds: Annotated[StrictFloat, Field(ge=0.02, le=0.5, allow_inf_nan=False)] = Field(0.09, description="How long it hangs in the air")
    strength: Annotated[StrictFloat, Field(gt=0, le=1, allow_inf_nan=False)] = Field(0.7, description="How little shows through it")


class Mask(StrictModel):
    """Marks parts of a figure in one color of a second sheet, so that a game can color what somebody wears without a drawing of its own."""

    channel: Literal["red", "green", "blue"]
    parts: list[Id] = Field(min_length=1, max_length=16)


class Finish(StrictModel):
    """How a picture leaves the forge: its size in pixels and what stands around it, so no game needs a script for that."""

    target: Id = Field(description="A part with a picture, `still` for the picture of a program without sheets, or `all`")
    width: Annotated[int, Field(ge=8, le=8192, strict=True)] | None = None
    height: Annotated[int, Field(ge=8, le=8192, strict=True)] | None = None
    outline: Annotated[int, Field(ge=0, le=32, strict=True)] = Field(0, description="A dark rim around the silhouette, in pixels of the finished picture")
    shadow: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] = Field(0.0, description="How dark the soft shadow on the ground under it is")
    round: Annotated[StrictFloat, Field(ge=0, le=0.5, allow_inf_nan=False)] = Field(0.0, description="Radius of round corners, as a share of the width")
    tint: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] | None = Field(
        None, description="Leaves the color to the game. How much of the effect is light: 1 for lightning, 0 for smoke")
    foot: Annotated[StrictFloat, Field(ge=0, le=0.5, allow_inf_nan=False)] | None = Field(
        None, description="Stands what is painted this share of the height above the bottom edge, for a thing that a game puts on the ground. Without it the picture keeps its place")

    @model_validator(mode="after")
    def whole_size(self) -> Self:
        if (self.width is None) != (self.height is None):
            raise ValueError("a size has a width and a height")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None}


Way = Literal["up", "down", "left", "right", "out", "in"]
Share = Annotated[StrictFloat, Field(gt=0, le=1, allow_inf_nan=False)]


class Flow(StrictModel):
    """Its matter streams this way while its shape stays where it is: up through a flame, around a whirl, out of a blast."""

    motion: Literal["flow"]
    to: Literal["up", "down", "left", "right", "out", "in", "clockwise", "counterclockwise"]
    speed: Annotated[StrictFloat, Field(gt=0, le=100, allow_inf_nan=False)] = Field(description="Metres a second")


class Drift(StrictModel):
    """The whole of it travels this far over its life: smoke rises, a ring of dust runs outwards."""

    motion: Literal["drift"]
    to: Way
    metres: Annotated[StrictFloat, Field(gt=0, le=100, allow_inf_nan=False)]


class Fade(StrictModel):
    """It comes out of nothing at the start of its life, or goes back to nothing at its end."""

    motion: Literal["fade"]
    to: Literal["in", "out"]
    seconds: Seconds


class Grow(StrictModel):
    """Its size at the start and at the end of its life, as shares of the size it was drawn at."""

    motion: Literal["grow"]
    start: Annotated[StrictFloat, Field(ge=0.02, le=8, allow_inf_nan=False)]
    end: Annotated[StrictFloat, Field(ge=0.02, le=8, allow_inf_nan=False)]


class Spin(StrictModel):
    """It turns about its middle."""

    motion: Literal["spin"]
    degrees: Annotated[StrictFloat, Field(ge=-3600, le=3600, allow_inf_nan=False)] = Field(description="Degrees a second, to the right if positive")


class Flicker(StrictModel):
    """Its light wavers."""

    motion: Literal["flicker"]
    depth: Share = Field(description="The share of its light that it loses at its dimmest")


MOTIONS = {"flow": Flow, "drift": Drift, "fade": Fade, "grow": Grow, "spin": Spin, "flicker": Flicker}


class Life(StrictModel):
    """How an effect moves and how long it lives. Its frames leave as one sheet, which a game plays like the action of a figure.

    The motions add up. Directions are those of the effect as it was described, so a flame that was laid on its side still
    streams from its foot to its tip. A loop comes back to its first frame: what grows or travels there goes and returns."""

    part: Id
    seconds: Annotated[StrictFloat, Field(ge=0.05, le=60, allow_inf_nan=False)]
    fps: Annotated[StrictFloat, Field(gt=0, le=120, allow_inf_nan=False)]
    loop: bool = False
    motions: list[Annotated[Flow | Drift | Fade | Grow | Spin | Flicker, Field(discriminator="motion")]] = Field(default_factory=list, max_length=8)

    @property
    def frames(self) -> int:
        return round(self.seconds * self.fps)

    @model_validator(mode="after")
    def whole(self) -> Self:
        if not 1 <= self.frames <= 64 or abs(self.frames - self.seconds * self.fps) > 1e-6:
            raise ValueError(f"the life of {self.part} needs a whole number of frames, 1 to 64: its seconds times its frames a second")
        if sum(m.seconds for m in self.motions if m.motion == "fade") > self.seconds + 1e-9:
            raise ValueError(f"{self.part} fades for longer than it lives")
        if self.loop and len({m.to for m in self.motions if m.motion == "fade"}) == 1:
            raise ValueError(f"a loop comes back to its first frame, so what fades out in it has to fade in again. Leave out loop if {self.part} happens once")
        turned = sum(m.degrees for m in self.motions if m.motion == "spin") * self.seconds
        if self.loop and abs(turned - 360 * round(turned / 360)) > 1e-6:
            raise ValueError(f"a loop closes after whole turns. In {self.seconds:g} seconds {self.part} can spin by a multiple of {360 / self.seconds:g} degrees a second")
        return self


class Light(StrictModel):
    """The lamps for sprites and sets. One line in a shared file puts figures and scenery into the same place and hour."""

    mood: Literal["day", "overcast", "dusk", "night"] = "day"
    strength: Annotated[StrictFloat, Field(ge=0.2, le=3, allow_inf_nan=False)] = 1.0


class Frame(StrictModel):
    """A panel, button or bar cut from two drawn materials. Sizes are in pixels of the finished picture."""

    id: Id
    width: Annotated[int, Field(ge=16, le=2048, strict=True)]
    height: Annotated[int, Field(ge=16, le=2048, strict=True)]
    border: Annotated[int, Field(ge=0, le=512, strict=True)] = Field(description="Corners that keep their size when the frame is stretched")
    rim: Id
    edge: Annotated[StrictFloat, Field(ge=0, le=200, allow_inf_nan=False)] = Field(description="Width of the rim")
    face: Id
    paint: Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")] | None = Field(None, description="Middle color of the face. The drawing's own if omitted")
    metal: Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")] | None = Field(None, description="Middle color of the rim")
    light: Annotated[StrictFloat, Field(gt=0, le=4, allow_inf_nan=False)] = 1.0
    cut: Annotated[StrictFloat, Field(ge=0, le=512, allow_inf_nan=False)] = Field(0.0, description="Corners cut off at an angle")
    round: Annotated[StrictFloat, Field(ge=0, le=1024, allow_inf_nan=False)] = Field(0.0, description="Radius of round corners")
    rivet: Annotated[StrictFloat, Field(ge=0, le=100, allow_inf_nan=False)] = Field(0.0, description="Size of the four corner rivets")
    bulge: Annotated[StrictFloat, Field(ge=-1, le=1, allow_inf_nan=False)] = Field(0.0, description="Above 0 the face is raised like a button, below 0 pressed in")
    alpha: Annotated[StrictFloat, Field(gt=0, le=1, allow_inf_nan=False)] = 1.0

    @model_validator(mode="after")
    def fits(self) -> Self:
        if 2 * self.border >= min(self.width, self.height) or 2 * self.edge + 8 > min(self.width, self.height):
            raise ValueError(f"the border or rim of {self.id} is wider than the frame")
        return self


class Program(StrictModel):
    version: Literal[1]
    asset: Id
    brief: Text
    reference_sha256: Hash | None = None
    style: Looks | None = Field(None, description="Art direction shared by every sculpted part")
    setting: Looks | None = Field(None, description="Art direction of scenery and flat materials. The style if omitted")
    dress: Looks | None = Field(None, description="What every figure of one group wears, added to the words of its body")
    called: Looks | None = Field(None, description="What the drawing of the body is told it shows. The title of the program if omitted")
    look: Literal["painted", "real"] | None = Field(None, description="What drawings are asked to be: paintings, or photographs of something real. Painted if omitted")
    model: Model | None = Field(None, description="Deliver models for a real-time engine")
    tone: Tone | None = None
    light: Light | None = None
    glow: Glow | None = None
    stance: Id | None = Field(None, description="How an armed figure stands and walks. The kit's own carriage if omitted")
    carriage: Literal["natural"] | None = Field(None, description="natural: a body on two legs walks and runs out of the way it stands, with its weight over the foot that stands and what it holds in the hold it rests in. The kit's first walk if omitted, and on four legs")
    pace: Literal["even"] | None = Field(None, description="even: every sheet shows its frames at an even pace. An action that plays once has its frames where the figure moves if omitted")
    stands: Literal[4] | None = Field(None, description="How many legs carry a sculpted body. Two if omitted")
    temper: Temper | None = Field(None, description="How it moves in everything it does")
    hands: Hands | None = Field(None, description="Fingers around what a sculpted figure holds. The fists it was drawn with if omitted")
    trail: Trail | None = None
    masks: list[Mask] = Field(default_factory=list, max_length=3)
    kit: Literal["armour", "diorama", "emblem"] | None = Field(None, description="The kit that compiles this program, for a command that is not told")
    portrait: Annotated[int, Field(ge=16, le=2048, strict=True)] | None = Field(
        None, description="Side in pixels of a square picture of the head and shoulders, cut from the drawing of the body")
    finishes: list[Finish] = Field(default_factory=list, max_length=64)
    lives: list[Life] = Field(default_factory=list, max_length=64, description="The effects that move")
    facts: list[Text] = Field(default_factory=list, max_length=8, description="What every drawing has to show")
    parts: list[Piece] = Field(min_length=1, max_length=256, description="A figure needs a few dozen. A catalogue has one for each picture")
    phases: list[Phase] = Field(default_factory=list, max_length=16)
    attacks: list[Attack] = Field(default_factory=list, max_length=32)
    motion: WeaponMotion | None = None
    anatomy: Anatomy | None = None
    tracks: list[Track] = Field(default_factory=list, max_length=128)
    size: Extent | None = Field(None, description="Ground of a drawn set. 12 by 38 metres if omitted")
    path: Course | None = Field(None, description="Road of a drawn set. Straight down the middle if omitted")
    places: list[Place] = Field(default_factory=list, max_length=256)
    scatters: list[Scatter] = Field(default_factory=list, max_length=32)
    layers: list[Layer] = Field(default_factory=list, max_length=64)
    camera: Camera | None = None
    sheets: list[Sheet] = Field(default_factory=list, max_length=32)
    frames: list[Frame] = Field(default_factory=list, max_length=64)

    def finish_of(self, target: str) -> Finish | None:
        """How one picture is finished: its own line, or the one for all."""
        named = {f.target: f for f in self.finishes}
        return named.get(target) or named.get("all")

    @property
    def subject(self) -> str:
        """What the image model is told the program is about. A title is written for people, and an image model reads every word of it."""
        return self.called or self.brief

    def manner(self, part: Piece) -> str | None:
        """The art direction of one part. Steel and leather named for the fighters turn up as armour on the grass and straps on a gravestone."""
        scenery = part.picture.use in ("surface", "effect") if part.picture else part.kind == "static"
        return (self.setting if scenery else None) or self.style

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        # Existing revisions and nested project records hash the exact v1 dictionary.
        data = handler(self)
        if self.motion is None:
            data.pop("motion", None)
        if self.anatomy is None:
            data.pop("anatomy", None)
        if not self.tracks:
            data.pop("tracks", None)
        for name in ("style", "setting", "dress", "tone", "light", "glow", "stance", "carriage", "pace", "stands", "temper", "hands", "trail", "kit", "portrait", "size", "path", "look", "model", "called"):
            if getattr(self, name) is None:
                data.pop(name, None)
        if not self.masks:
            data.pop("masks", None)
        if not self.finishes:
            data.pop("finishes", None)
        if not self.lives:
            data.pop("lives", None)
        if not self.facts:
            data.pop("facts", None)
        if not self.places:
            data.pop("places", None)
        if not self.scatters:
            data.pop("scatters", None)
        if not self.layers:
            data.pop("layers", None)
        if self.camera is None:
            data.pop("camera", None)
        if not self.sheets:
            data.pop("sheets", None)
        if not self.attacks:
            data.pop("attacks", None)
        if not self.frames:
            data.pop("frames", None)
        return data

    @model_validator(mode="after")
    def validate_program(self) -> Self:
        parts = {p.id: p for p in self.parts}
        if any(p.free_arms or p.fit_grip for p in self.parts) and (self.stands or self.kit not in (None, "armour")):
            raise ValueError("anatomical fitting requires a biped armour kit")
        for place in [*self.places, *self.scatters]:
            if place.part not in parts or parts[place.part].kind != "static":
                raise ValueError(f"only a static part can be placed, not {place.part}")
        for layer in self.layers:
            if layer.part not in parts or parts[layer.part].covers is None:
                raise ValueError(f"only a part with a surface is laid on the ground, not {layer.part}")
        if "all" in parts:
            raise ValueError("all stands for every part, so no part can have that name")
        if len(parts) != len(self.parts) or sum(p.parent is None for p in self.parts) != 1:
            raise ValueError("unique part IDs and exactly one root required")
        for p in self.parts:
            seen = set()
            while p.parent is not None:
                if p.parent not in parts or p.parent in seen:
                    raise ValueError("unknown parent or attachment cycle")
                seen.add(p.parent)
                p = parts[p.parent]
        phase_ids = {p.id for p in self.phases}
        if any(p.gait for p in self.phases):
            for p in self.phases:
                if bool(p.gait) != (p.action == "walk"):
                    raise ValueError("declare a gait on every walking phase and only on walks")
                if p.gait and (p.target not in parts or parts[p.target].parent or parts[p.target].kind != "skin"
                               or p.gait.steps*p.rate > 4*p.seconds):
                    raise ValueError("gait requires a skin root and enough time for the requested steps")
        if self.anatomy is not None:
            if (len(self.parts) != 1 or self.parts[0].id != self.anatomy.part or self.motion or self.tracks
                    or self.parts[0].box is not None):
                raise ValueError("joint preview needs one skeleton part without separate motion or boxes")
            self.anatomy.validate_phases(self.phases)
        elif any(p.action == "pose" or p.commands for p in self.phases):
            raise ValueError("pose controls require a skeleton")
        if len(phase_ids) != len(self.phases):
            raise ValueError("duplicate phase")
        if len({a.id for a in self.attacks}) != len(self.attacks):
            raise ValueError("every attack needs its own name")
        if len({f.id for f in self.frames}) != len(self.frames):
            raise ValueError("every frame needs its own name")
        for f in self.frames:
            for name in (f.rim, f.face):
                if name not in parts or not parts[name].picture or parts[name].picture.use != "surface":
                    raise ValueError(f"a frame is cut from parts with a picture surface line, not {name}")
        if self.sheets and not self.camera:
            raise ValueError("sheets need a camera")
        if len({f.target for f in self.finishes}) != len(self.finishes):
            raise ValueError("a picture is finished once")
        for f in self.finishes:
            if f.target == "still" and (self.sheets or "still" in parts):
                raise ValueError("finish still is for the one picture of a program without sheets and without a part of that name")
            if f.target not in ("all", "still") and not (f.target in parts and parts[f.target].picture):
                raise ValueError(f"finish names a part with a picture line, still or all, not {f.target}")
        if len({life.part for life in self.lives}) != len(self.lives):
            raise ValueError("an effect has one life")
        for life in self.lives:
            if life.part not in parts or not parts[life.part].picture or parts[life.part].picture.use != "effect":
                raise ValueError(f"life names a part with a picture effect line, not {life.part}")
        if self.lives and self.sheets:
            raise ValueError("the sheets of a figure and the lives of effects are two sets of sheets. Give the effects a program of their own")
        if self.portrait and not any(p.kind == "skin" and p.sculpt for p in self.parts):
            raise ValueError("a portrait is cut from the drawing of a sculpted body")
        marked = [name for mask in self.masks for name in mask.parts]
        if len({m.channel for m in self.masks}) != len(self.masks) or len(set(marked)) != len(marked):
            raise ValueError("every color of a mask is used once, and a part has one color")
        if unknown := sorted(set(marked) - set(parts)):
            raise ValueError(f"a mask names an unknown part: {', '.join(unknown)}")
        if len({s.id for s in self.sheets}) != len(self.sheets) or any(s.phase not in phase_ids for s in self.sheets):
            raise ValueError("every sheet needs its own name and an existing phase")
        for s in self.phases:
            if s.target not in parts:
                raise ValueError("unknown action target")
            allowed = {
                "pose": {"skin", "static"},
                "open": {"rigid_jointed"},
                "close": {"rigid_jointed"},
                "raise": {"rigid_held", "rigid_mounted"},
                # Hands swing what they hold, and strike themselves when they hold nothing. A body on four legs strikes with its head.
                "swing": {"rigid_held"} if not self.stands and any(p.kind == "rigid_held" for p in self.parts) else {"skin"},
                "shoot": {"rigid_held"},
                "block": {"rigid_held", "rigid_mounted"},
                "wait": set(BEHAVIOUR_PART_KIND),
            }
            # The hands belong to the body itself, not to a head or a cloak that hangs on it.
            handless = s.action == "swing" and not self.stands and parts[s.target].kind == "skin" and parts[s.target].parent
            if parts[s.target].kind not in allowed.get(s.action, {"skin"}) or handless:
                raise ValueError(f"{s.action} incompatible with {s.target}")
        if self.motion is not None:
            weapon = parts.get(self.motion.part)
            if (weapon is None or weapon.kind != "rigid_held" or weapon.socket not in {"hand_l", "hand_r"}
                    or parts[weapon.parent].kind != "skin"):
                raise ValueError("motion needs a rigid_held part on a skin's hand_l or hand_r")
            self.motion.resolve_profile(weapon.shape)
            if not self.phases:
                raise ValueError("motion requires at least one phase")
            for phase in self.phases:
                if phase.action not in {"walk", "swing", "wait", "stop", "jump"}:
                    raise ValueError(f"unsupported weapon motion action {phase.action}")
                if phase.action == "swing" and phase.target != weapon.id:
                    raise ValueError(f"swing must target motion part {weapon.id}")
            for beat in self.motion.beats:
                if beat.phase not in phase_ids:
                    raise ValueError(f"unknown beat phase {beat.phase}")
        if self.tracks:
            validate_tracks(self)
        return self

    @property
    def revision(self) -> str:
        return key(self.model_dump(mode="json"))

    def require_unscored(self, backend="transfer") -> None:
        check_backend(self, backend)
        if self.motion is not None:
            raise ValueError("weapon motion requires program build-reference with a measured humanoid")

    def motion_phases(self) -> tuple[list[MotionPhase], float]:
        if not self.phases:
            raise ValueError("no performance requested")
        ends = [0.0]
        for p in self.phases:
            ends.append(ends[-1] + p.seconds / p.rate)
        phases = [
            MotionPhase(
                name=p.id,
                start_fraction=ends[i] / ends[-1],
                end_fraction=ends[i + 1] / ends[-1],
                intent=PhaseIntent(
                    action=p.action, target=p.target, words=p.words,
                    seconds=p.seconds, rate=p.rate, checks=CHECKS[p.action],
                ),
            )
            for i, p in enumerate(self.phases)
        ]
        return phases, ends[-1]

    def performance(self, rig_sha256: str) -> MotionProgram:
        """The base clip contract. Check backend support before dispatching it."""
        if self.anatomy:
            raise ValueError("use program anatomy to bind axis coordinates before exporting a clip")
        phases, duration = self.motion_phases()
        return MotionProgram(
            rig_sha256=rig_sha256,
            action=phases[0].intent.action if len(phases) == 1 else "sequence",
            duration_seconds=duration,
            phases=phases,
            program_revision=self.revision,
        )


class DraftPiece(Piece):
    """Make null explicit. A schema-constrained decoder may omit optional fields entirely."""

    parent: Id | None = Field(...)
    socket: Id | None = Field(...)
    box: Box | None = Field(...)


class Draft(Program):
    parts: list[DraftPiece] = Field(min_length=1, max_length=64)
    phases: list[Phase] = Field(max_length=16)
    reference_sha256: None = None


class SetPart(StrictModel):
    op: Literal["paint", "shape", "socket"]
    part: Id
    value: Text


class SetSculpt(StrictModel):
    op: Literal["sculpt"]
    part: Id
    sculpt: Sculpt


class SetPicture(StrictModel):
    op: Literal["picture"]
    part: Id
    picture: Picture


class SetStyle(StrictModel):
    op: Literal["style", "setting", "dress"]
    value: Looks


class SetStrike(StrictModel):
    op: Literal["strike"]
    phase: Id
    value: Id


class SetAttack(StrictModel):
    """Write an attack, or write it again. A strike edit gives it to a phase."""

    op: Literal["attack"]
    attack: Attack


class SetTemper(StrictModel):
    op: Literal["temper"]
    temper: Temper


class Put(StrictModel):
    op: Literal["put"]
    part: Piece


class Remove(StrictModel):
    op: Literal["remove"]
    part: Id


class Retime(StrictModel):
    op: Literal["rate"]
    phase: Id
    value: Rate


class SetBeat(StrictModel):
    op: Literal["beat"]
    beat: Beat


class SetDrive(StrictModel):
    op: Literal["drive"]
    phase: Id
    control: Id
    value: Command


class SetGait(StrictModel):
    op: Literal["gait"]
    phase: Id
    gait: Gait


class SetTrack(StrictModel):
    op: Literal["track"]
    track: Track


class DeleteTrack(StrictModel):
    op: Literal["untrack"]
    phase: Id
    part: Id
    channel: str


class Sequence(StrictModel):
    op: Literal["sequence"]
    phases: list[Phase] = Field(max_length=16)


Operation = Annotated[SetPart | Put | Remove | Retime | SetBeat | SetTrack | DeleteTrack | Sequence | SetDrive | SetGait
                      | SetSculpt | SetPicture | SetStyle | SetStrike | SetAttack | SetTemper, Field(discriminator="op")]


class Patch(StrictModel):
    base: Hash
    edits: list[Operation] = Field(min_length=1, max_length=32)

    def require_reusable_motion(self, program: Program) -> None:
        """A bound preview can change clocks or materials but cannot solve a new path."""
        if (any(isinstance(e, SetGait) for e in self.edits)
                or any(p.gait for p in program.phases)
                and any(not isinstance(e, SetPart) or e.op != "paint" for e in self.edits)):
            raise ValueError("recompile coordinated motion after a gait change")
        if program.anatomy or any(isinstance(e, SetDrive) for e in self.edits):
            raise ValueError("recompile the articulation with program anatomy")
        if program.tracks or any(isinstance(e, (SetTrack, DeleteTrack)) for e in self.edits):
            if any(not isinstance(e, SetPart) or e.op != "paint" for e in self.edits):
                raise ValueError("physical tracks changed or retimed, rebuild the performance")
        if program.motion is None:
            return
        for edit in self.edits:
            if isinstance(edit, Retime) or (isinstance(edit, SetPart) and edit.op == "paint"):
                continue
            if isinstance(edit, SetPart) and edit.op == "shape" and edit.part != program.motion.part:
                continue
            raise ValueError("weapon motion changed, rebuild with program build-reference --reuse-skin")


class Proposal(StrictModel):
    """A model may abstain. The caller owns the revision, evidence and destinations."""

    edits: list[Operation] = Field(max_length=32)
    unresolved: str = Field(max_length=300)

    @model_validator(mode="after")
    def explicit(self) -> Self:
        if bool(self.edits) == bool(self.unresolved.strip()):
            raise ValueError("provide edits or one unresolved reason")
        return self


def apply(program: Program, patch: Patch) -> Program:
    if patch.base != program.revision:
        raise ValueError("stale revision")
    data = program.model_dump()
    parts = {p["id"]: p for p in data["parts"]}
    phases = data["phases"]
    for edit in patch.edits:
        if isinstance(edit, Put):
            parts[edit.part.id] = edit.part.model_dump()
        elif isinstance(edit, Sequence):
            phases = [s.model_dump() for s in edit.phases]
        elif isinstance(edit, SetStyle):
            data[edit.op] = edit.value
        elif isinstance(edit, SetStrike):
            phase = next((s for s in phases if s["id"] == edit.phase), None)
            if phase is None:
                raise ValueError("unknown phase")
            phase["strike"] = edit.value
        elif isinstance(edit, SetAttack):
            data["attacks"] = [a for a in data.get("attacks", []) if a["id"] != edit.attack.id] + [edit.attack.model_dump()]
        elif isinstance(edit, SetTemper):
            data["temper"] = edit.temper.model_dump()
        elif isinstance(edit, SetSculpt):
            if edit.part not in parts:
                raise ValueError("unknown part")
            parts[edit.part]["sculpt"] = edit.sculpt.model_dump()
        elif isinstance(edit, SetPicture):
            if edit.part not in parts:
                raise ValueError("unknown part")
            parts[edit.part]["picture"] = edit.picture.model_dump()
        elif isinstance(edit, SetGait):
            phase = next((s for s in phases if s["id"] == edit.phase), None)
            if not phase or phase["action"] != "walk":
                raise ValueError("gait requires an existing walking phase")
            phase["gait"] = edit.gait.model_dump()
        elif isinstance(edit, SetDrive):
            selected = [s for s in phases if s["id"] == edit.phase]
            if not selected or program.anatomy is None:
                raise ValueError("drive requires an existing skeleton pose")
            selected[0].setdefault("commands", {})[edit.control] = edit.value
        elif isinstance(edit, Retime):
            phase = next((s for s in phases if s["id"] == edit.phase), None)
            if phase is None:
                raise ValueError("unknown phase")
            phase["rate"] = edit.value
        elif isinstance(edit, (SetTrack, DeleteTrack)):
            address = edit.track.address if isinstance(edit, SetTrack) else (edit.phase, edit.part, edit.channel)
            tracks = data.setdefault("tracks", [])
            which = next((i for i, t in enumerate(tracks)
                          if (t["phase"], t["part"], t["channel"]) == address), None)
            if isinstance(edit, DeleteTrack):
                if which is None:
                    raise ValueError(f"unknown track {address}")
                del tracks[which]
            elif which is None:
                tracks.append(edit.track.model_dump())
            else:
                tracks[which] = edit.track.model_dump()
        elif isinstance(edit, SetBeat):
            if program.motion is None:
                raise ValueError("a beat edit requires a motion declaration")
            beat = edit.beat
            beats = data["motion"]["beats"]
            index = next((i for i, b in enumerate(beats)
                          if b["phase"] == beat.phase and b["name"] == beat.name), None)
            if index is not None:
                beats[index] = beat.model_dump()
            else:
                index = next((i for i, b in enumerate(beats)
                              if b["phase"] == beat.phase and b["t"] > beat.t), len(beats))
                beats.insert(index, beat.model_dump())
        else:
            if edit.part not in parts:
                raise ValueError("unknown part")
            if isinstance(edit, Remove):
                del parts[edit.part]
            else:
                parts[edit.part][edit.op] = edit.value
    result = Program.model_validate({**data, "parts": list(parts.values()), "phases": phases})
    if recipes(result) == recipes(program):
        raise ValueError("no effective edit")
    return result


CHECKS = {
    "pose": ["joint limits", "local axes", "effector targets"],
    "takeoff": ["launch stance", "feet leave ground", "ascending root"],
    "fly": ["wing strokes", "forward travel", "ground clearance"],
    "land": ["descending root", "touchdown", "weight transfer"],
    "walk": ["forward travel", "alternating support", "stance slip"],
    "run": ["speed", "alternating support", "flight"],
    "jump": ["takeoff", "both feet clear", "root rise", "landing", "settle"],
    "stop": ["horizontal speed settles"],
    "wait": ["hold pose"],
    "raise": ["target rises above shoulder", "grip maintained"],
    "swing": ["windup", "tip speed peak", "follow through", "grip maintained"],
    "open": ["hinge opens", "pivot fixed", "base still"],
    "close": ["hinge closes", "pivot fixed", "base still"],
    "march": ["speed", "alternating support", "weight over the stance foot"],
    "idle": ["breathing", "feet planted", "loop closes"],
    "shoot": ["draw", "release", "recovery"],
    "block": ["guard set before contact", "recoil absorbed"],
    "hit": ["recoil", "balance recovered"],
    "stagger": ["recoil", "guard drops", "balance recovered"],
    "fall": ["descending root", "settles on ground"],
}


def recipes(program: Program) -> dict[str, str]:
    jobs = {}

    def emit(name, *args):
        jobs[name] = key([program.version, program.asset, name, *args])
        return jobs[name]

    pieces = {p.id: p for p in program.parts}
    ref = emit("concept", program.brief, program.reference_sha256)
    root = next(p for p in program.parts if not p.parent)
    # Lines that came later are added only where they are used, so older programs keep their keys.
    group = [program.dress] if program.dress else []
    tone = [rule.model_dump() for rule in (program.tone, program.glow) if rule]
    stance = [v for v in (program.stance, program.temper and program.temper.model_dump()) if v]
    for p in program.parts:
        words = [program.manner(p), p.sculpt.model_dump(), p.landmarks, *(group if p.kind == "skin" else [])] if p.sculpt else [program.manner(p), p.picture.model_dump()] if p.picture else []
        words += [p.base.model_dump()] if p.base else []
        if p.fit_grip:
            words.append({"fit_grip": True, "height": root.sculpt.size if root.sculpt else None})
        shape = emit("shape/" + p.id, ref, p.shape, p.box.model_dump() if p.box else None, *words)
        emit("paint/" + p.id, shape, p.paint, p.protect, *(tone if words else []))
    skeleton = [program.anatomy.model_dump(mode="json", exclude={"targets", "follow", "clearances"})] if program.anatomy else []
    if program.hands and root.sculpt and not program.stands:
        held = {p.id: jobs["shape/" + p.id] for p in program.parts if p.id in ("weapon", "offhand", "bow", "shield")}
        if held:
            skeleton.append({"hands": program.hands.model_dump(), "equipment": held})
    rig = emit("rig/" + root.id, jobs["shape/" + root.id], root.kind, *skeleton)

    def bind(p):
        name = "bind/" + p.id
        if name in jobs:
            return jobs[name]
        parent = bind(pieces[p.parent]) if p.parent else rig
        anatomy = [{"free_arms": True}] if p.free_arms else []
        if p.drape:
            anatomy.append({"drape": p.drape.model_dump()})
        return emit(name, parent, p.kind, p.socket, jobs["shape/" + p.id], *anatomy)

    mounts = {p.id: bind(p) for p in program.parts}
    actions = []
    from .controls import CHANNELS, backend
    physical = [t for t in program.tracks if CHANNELS[t.channel]["target"] != "cloth"]
    for phase in program.phases:
        inputs = [rig, mounts[phase.target], phase.action, phase.words, *stance]
        if phase.gait:
            inputs.extend([phase.gait.model_dump(), phase.seconds])
        if phase.strike:
            inputs.append(phase.strike)
            inputs.extend(a.model_dump() for a in program.attacks if a.id == phase.strike)
        if program.anatomy:
            # Unspecified controls continue from the preceding endpoint.
            inputs.extend([phase.commands, actions[-1] if actions else None,
                           [t.model_dump() for t in program.anatomy.targets if t.phase == phase.id],
                           [t.model_dump() for t in program.anatomy.follow if t.phase == phase.id]])
        if program.motion is not None:
            # The carry pose also depends on the held shape and socket during locomotion.
            from .motion_score import defaults
            motion = program.motion
            inputs.extend([
                defaults(motion.resolve_profile(pieces[motion.part].shape), pieces[motion.part].shape),
                mounts[motion.part], motion.profile, motion.resolve_profile(pieces[motion.part].shape),
                [b.model_dump(mode="json") for b in motion.beats if b.phase == phase.id],
            ])
        curves = [t for t in physical if t.phase == phase.id or backend(t.channel) != "reference"]
        if curves:
            inputs.append([(t.line(), mounts[t.part], CHANNELS[t.channel]) for t in curves])
        action = emit("motion/" + phase.id, *inputs)
        actions.append(emit("timing/" + phase.id, action, phase.seconds, phase.rate))
    if actions:
        sequence = emit("sequence", actions)
        constraints = [[c.model_dump() for c in program.anatomy.clearances]] if program.anatomy else []
        contact = emit("contacts", sequence, mounts, *constraints)
        for p in program.parts:
            if p.kind in {"cloth", "rod"}:
                forces = [t.line() for t in program.tracks if t.part == p.id]
                emit("simulate/" + p.id, contact, mounts[p.id], *forces)
    if program.places or program.scatters:
        emit("placement", [p.model_dump() for p in [*program.places, *program.scatters]])
    for f in program.frames:
        emit("frame/" + f.id, f.model_dump(), jobs["paint/" + f.rim], jobs["paint/" + f.face])
    emit("export", dict(jobs))
    emit("inspect", jobs["export"])
    return jobs


def compile_program(program: Program, parent: Program | None = None) -> dict:
    from .controls import CHANNELS
    before = recipes(parent) if parent else {}
    after = recipes(program)
    return {
        "revision": program.revision,
        "parent": parent.revision if parent else None,
        "program": program.model_dump(mode="json"),
        "motion_phases": [phase.model_dump(mode="json") for phase in program.motion_phases()[0]] if program.phases else [],
        **({"controls": {t.channel: CHANNELS[t.channel] for t in program.tracks}} if program.tracks else {}),
        "recipes": after,
        "build": [k for k in after if before.get(k) != after[k]],
        "reuse": [k for k in after if before.get(k) == after[k]],
        "retire": sorted(before.keys() - after.keys()),
        "parts": [p.part().model_dump(mode="json", exclude_none=True) for p in program.parts],
        "inspect": [
            {"phase": s.id, "words": s.words, "target": s.target, "rate": s.rate, "checks": CHECKS[s.action],
             **({"gait": s.gait.model_dump(), "inspect_gait": [
                 "planted contact", "heading", "load transfer", "limb coordination"
             ]} if s.gait else {})}
            for s in program.phases
        ],
        "protected": {p.id: p.protect for p in program.parts if p.protect},
        "status": "intent_only",
    }
