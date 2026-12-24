"""A floor-mounted presentation rack fitted to a rigid weapon in its opening pose."""

from __future__ import annotations

import numpy as np

from ..articulation.motion import quat_to_matrix
from .texture_regions import _array


def _section(triangles, lo, hi):
    """Vertices of the donor clipped between the two vertical planes of a saddle."""
    possible = (triangles[:, :, 0].max(1) >= lo) & (triangles[:, :, 0].min(1) <= hi)
    part = triangles[possible]
    if not len(part):
        raise ValueError("no weapon surface spans the presentation saddle")
    points = part[(part[:, :, 0] >= lo) & (part[:, :, 0] <= hi)]
    a = part.reshape(-1, 3)
    b = np.roll(part, -1, axis=1).reshape(-1, 3)
    clipped = [points]
    for plane in (lo, hi):
        cross = (a[:, 0]-plane)*(b[:, 0]-plane) < 0
        edge = b[cross]-a[cross]
        hits = a[cross] + edge*((plane-a[cross, 0])/edge[:, 0])[:, None]
        hits[:, 0] = plane
        clipped.append(hits)
    return np.concatenate(clipped)


def _tangent(points, center):
    """Lower convex hull in the vertical blade plane. Every triangle clears this line."""
    x, y = points[:, :2].T
    chain = []
    for i in np.lexsort((y, x)):
        if chain and x[i] == x[chain[-1]]:
            continue
        while len(chain) >= 2:
            a, b = chain[-2:]
            if (x[b]-x[a])*(y[i]-y[b]) > (y[b]-y[a])*(x[i]-x[b]):
                break
            chain.pop()
        chain.append(i)
    for a, b in zip(chain, chain[1:]):
        if x[a] <= center <= x[b]:
            slope = (y[b]-y[a])/(x[b]-x[a])
            height = np.min(y - slope*(x-center))
            return float(height), float(slope), points[[a, b]]
    raise ValueError("weapon has no underside spanning this support")


# Base-color factors are linear-light values.
_FINISHES = {
    "Gunmetal": ([.058, .080, .105], .76, .36),
    "Copper": ([.57, .225, .093], .82, .30),
    "Steel": ([.34, .395, .46], .86, .28),
    "Lining": ([.019, .022, .026], .08, .70),
}


class _Rack:
    def __init__(self, frame, foot):
        self.frame = frame
        self.foot = foot
        self.parts = {key: [] for key in _FINISHES}

    def solid(self, finish, x, z, bottom, top, half_x, half_z, *, slope=0., bevel=.24, taper=1.):
        """Loft two beveled octagons. Faces wind outward, including the tilted saddle."""
        q = 1-bevel
        outline = np.array([[1, q], [q, 1], [-q, 1], [-1, q],
                            [-1, -q], [-q, -1], [q, -1], [1, -q]]) * (half_x, half_z)
        def ring(scale, y, tilt):
            u, v = (outline*scale).T
            return np.column_stack((x+u, y+tilt*u, z+v)) @ self.frame.T + self.foot

        low = ring(1., bottom, 0.)
        high = ring(taper, top, slope)
        if np.min(high[:, 1]) <= bottom:
            raise ValueError("not enough room beneath the tilted weapon")
        part = self.parts[finish]
        part.extend([low, high[::-1]])
        for i in range(8):
            j = (i+1) % 8
            part.append(np.array([low[i], high[i], high[j], low[j]]))

    def mesh(self, doc, binary):
        def store(data, indices=False):
            values = np.ascontiguousarray(data, dtype="<u4" if indices else "<f4")
            binary.extend(b"\0" * (-len(binary) % 4))
            doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=values.nbytes,
                                           target=34963 if indices else 34962))
            binary.extend(values.tobytes())
            doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1, count=len(values),
                                         type="SCALAR" if indices else "VEC3",
                                         componentType=5125 if indices else 5126,
                                         min=np.atleast_1d(values.min(0)).tolist(),
                                         max=np.atleast_1d(values.max(0)).tolist()))
            return len(doc["accessors"])-1

        primitives = []
        for finish, polygons in self.parts.items():
            vertices, normals, indices = [], [], []
            for poly in polygons:
                n = np.cross(poly[1]-poly[0], poly[2]-poly[0])
                n /= np.linalg.norm(n)
                start = len(vertices)
                vertices.extend(poly)
                normals.extend([n]*len(poly))
                for i in range(1, len(poly)-1):
                    indices.extend([start, start+i, start+i+1])
            color, metal, rough = _FINISHES[finish]
            doc.setdefault("materials", []).append(dict(
                name="Rack " + finish, pbrMetallicRoughness=dict(
                    baseColorFactor=color+[1.], metallicFactor=metal, roughnessFactor=rough)))
            primitives.append(dict(attributes=dict(POSITION=store(vertices), NORMAL=store(normals)),
                                   indices=store(indices, True), material=len(doc["materials"])-1))
        return dict(name="Presentation rack", primitives=primitives)


def support(doc, binary, weapon, origin, rotation):
    """Append a static world-space mesh. The caller controls root translation."""
    origin, rotation = np.asarray(origin, float), np.asarray(rotation, float)
    if rotation.shape == (4,):
        rotation = quat_to_matrix(rotation)
    if (origin.shape != (3,) or rotation.shape != (3, 3) or not np.isfinite(origin).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.e-5)):
        raise ValueError("invalid initial weapon pose")
    components = []
    for part in doc["meshes"][weapon["mesh"]]["primitives"]:
        if part.get("mode", 4) != 4 or "indices" not in part:
            raise ValueError("rack requires a rigid indexed triangular weapon")
        verts = _array(doc, binary, part["attributes"]["POSITION"], 3)
        verts = (verts * weapon.get("scale", [1.]*3)) @ rotation.T
        indices = _array(doc, binary, part["indices"], 1).reshape(-1, 3)
        components.append(verts[indices])
    triangles = np.vstack(components)
    vertices = triangles.reshape(-1, 3)
    tip = vertices[np.argmax(np.linalg.norm(vertices, axis=1))]
    up = np.array([0., 1., 0.])
    forward = tip * [1, 0, 1]
    reach = np.linalg.norm(forward)
    if not np.isfinite(vertices).all() or reach < .45*np.linalg.norm(tip) or reach <= 0:
        raise ValueError("insufficient horizontal blade span for two supports")
    forward /= reach
    frame = np.column_stack((forward, up, np.cross(forward, up)))
    foot = origin * [1, 0, 1]
    local = triangles @ frame + (origin-foot)
    rack = _Rack(frame, foot)
    # Proportions follow the exposed reach. Reserve the proximal quarter
    # around the handle and the end taper near the tip.
    unit = reach / 26
    posts = []
    for x in reach*np.array([.31, .74]):
        slab = _section(local, x-unit, x+unit)
        height, slope, contacts = _tangent(slab, x)
        z = (slab[:, 2].min()+slab[:, 2].max())*.5
        half = .5*np.ptp(slab[:, 2]) + .17*unit
        posts.append((x, z, height, slope, contacts, half, slab))
    cx = np.mean([p[0] for p in posts])
    cz = np.mean([p[1] for p in posts])
    extent = .5*(posts[1][0]-posts[0][0])+2.4*unit
    width = 2.8*unit + abs(posts[1][1]-posts[0][1])*.5
    if local[:, :, 1].min() <= 2.5*unit:
        raise ValueError("weapon too close to the floor for the presentation rack")
    for finish, lo, hi, size in (("Gunmetal", 0, .47, 1.), ("Copper", .47, .56, .97),
                                  ("Gunmetal", .56, 1., .94)):
        rack.solid(finish, cx, cz, lo*unit, hi*unit, extent*size, width*size)

    report = []
    for x, z, y, slope, contacts, half, slab in posts:
        collar = y - (abs(slope)+.62)*unit
        # Broad base sockets and counter-tapered sleeves beneath a narrow stem.
        for finish, lo, hi, radius, taper in (
                ("Steel", unit, 1.2*unit, 1.43, 1.),
                ("Gunmetal", 1.2*unit, 2.2*unit, 1.34, .65),
                ("Copper", 2.2*unit, 2.5*unit, .89, 1.),
                ("Gunmetal", 2.5*unit, collar-.92*unit, .73, .72),
                ("Steel", collar-.92*unit, collar-.66*unit, .70, 1.),
                ("Gunmetal", collar-.66*unit, collar, .70, 1.25)):
            rack.solid(finish, x, z, lo, hi, radius*unit, radius*unit, taper=taper, bevel=.58)
        # The lining follows the lower support plane. The raised lips lie
        # entirely outside the blade's clipped transverse envelope.
        rack.solid("Lining", x, z, collar, y, unit, half, slope=slope, bevel=.025)
        for sign in (-1, 1):
            rack.solid("Copper", x, z+sign*(half+.16*unit), collar, y+.53*unit,
                       unit, .16*unit, slope=slope)
        gap = slab[:, 1] - (y + slope*(slab[:, 0]-x))
        report.append(dict(contacts_xyz_m=(contacts@frame.T + foot).tolist(),
                           minimum_gap_m=float(gap.min()), slope=float(slope)))
    mesh = rack.mesh(doc, binary)
    highest = max(doc["accessors"][p["attributes"]["POSITION"]]["max"][1] for p in mesh["primitives"])
    return mesh, dict(height_m=highest, supports=report, reach_m=float(reach),
                      method="two supporting planes of the clipped weapon")
