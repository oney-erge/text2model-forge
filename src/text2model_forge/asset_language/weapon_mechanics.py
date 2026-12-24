"""Inertia of a rigid tool in its grip frame, in metres and kilograms.

The score compares canonical donors so every rig, editor and verifier sees
the same targets. The replay audit instead measures the delivered mesh. Both
use the same convex components and uniform density as the free-body solver.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

import numpy as np

from .drop_motion import DENSITY_KG_M3, _components
from .rigid_shapes import PROP_HEIGHT_FRACTIONS, make_prop
from .timing import _unpack_glb

REFERENCE = "sword"
REFERENCE_LENGTH_M = 1.
EDGED = frozenset({"axe", "sword", "flamberge"})
# A blade variant preserves the exact one-hand blade score on retarget.
# The actual mesh still controls collision, the measured audit and release.
LOAD_CLASS = {"flamberge": REFERENCE}


@dataclass(frozen=True)
class Load:
    mass: float
    centre: tuple[float, float, float]
    inertia: tuple[float, float, float]

    @property
    def transverse(self):
        """Average bending inertia perpendicular to the local +Y shaft."""
        return .5*(self.inertia[0]+self.inertia[2])

    @property
    def effective(self):
        # Equal kinetic energy for translation v and rotation v/L.
        return self.mass+self.transverse/REFERENCE_LENGTH_M**2

    def report(self):
        return dict(density_kg_m3=DENSITY_KG_M3, mass_kg=self.mass, centre_m=list(self.centre),
                    grip_inertia_diagonal_kg_m2=list(self.inertia),
                    transverse_inertia_kg_m2=self.transverse, effective_mass_kg=self.effective)


def measure_load(doc, blob, node):
    """Add the inertia tensors about the grip using the parallel-axis theorem."""
    import trimesh

    mesh = doc["meshes"][node["mesh"]]
    mass, first, inertia = 0., np.zeros(3), np.zeros(3)
    for points in _components(doc, blob, mesh, node.get("scale", [1.]*3)):
        hull = trimesh.convex.convex_hull(points)
        hull.density = DENSITY_KG_M3
        r = hull.center_mass
        mass += hull.mass
        first += hull.mass*r
        inertia += np.diag(hull.moment_inertia)+hull.mass*(r@r-r*r)
    if (mass <= 0. or min(inertia) <= 0. or not np.isfinite(np.r_[mass, first, inertia]).all()):
        raise ValueError("cannot infer a finite solid weapon load")
    return Load(float(mass), tuple((first/mass).tolist()), tuple(inertia.tolist()))


@lru_cache
def nominal(shape):
    """Compare a cast of tools at the same body scale before binding."""
    length = REFERENCE_LENGTH_M*PROP_HEIGHT_FRACTIONS[shape]/PROP_HEIGHT_FRACTIONS[REFERENCE]
    doc, blob = _unpack_glb(make_prop(shape, length))
    mesh, = [n for n in doc["nodes"] if "mesh" in n]
    return measure_load(doc, blob, mesh)


def carry_gain(shape):
    """Hold kinetic effort constant at fixed cadence, never amplify the swing."""
    load = nominal(LOAD_CLASS.get(shape, shape))
    return round(min(1., sqrt(nominal(REFERENCE).effective/load.effective)), 8)


def describe_load(shape):
    gain = carry_gain(shape)
    role = LOAD_CLASS.get(shape, shape)
    return dict(shape=shape, load_class=role, reference=REFERENCE, reference_length_m=REFERENCE_LENGTH_M,
                model="uniform convex solids", nominal=nominal(role).report(),
                carry_gain=gain, trunk_gain=2./(1.+gain))
