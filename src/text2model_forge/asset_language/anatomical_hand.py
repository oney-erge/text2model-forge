"""An opposed cylindrical grasp for unarticulated, reconstructed hands.

Build in the measured shaft frame. A transverse palm grid separates into
four finger contours at the interdigital webs. The thumb has its own
opening on the palm side and crosses the shaft in the opposite direction.
The grip radius, palm scale and seam come from the incoming asset. All
linear dimensions below are in metres or fractions of the measured span.
"""

from __future__ import annotations

import numpy as np


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1.e-10:
        raise ValueError("undefined hand frame")
    return vector / length


def _loops(rem, inverse):
    """Return oriented cut cycles, welding only coincident UV splits."""
    edges = np.vstack([rem[:, [0, 1]], rem[:, [1, 2]], rem[:, [2, 0]]])
    pairs = inverse[edges]
    _, index, count = np.unique(np.sort(pairs, axis=1), axis=0, return_index=True, return_counts=True)
    border = index[count == 1]
    order = {a: b for a, b in pairs[border]}
    if len(order) != len(border) or set(order.values()) != set(order):
        return []
    source = dict(zip(pairs[border, 0], edges[border, 0]))
    loops = []
    while order:
        start = current = next(iter(order))
        loop = []
        while current in order:
            loop.append(source[current])
            current = order.pop(current)
        if len(loop) < 3 or current != start:
            return []
        loops.append(np.asarray(loop))
    return loops


def _reachable(faces, inverse, strength):
    """Limit wrist cuts to skin connected to the measured hand.

    Sleeve, belt and skirt vertices can have small nonzero hand influences
    after automatic weighting. Spatially near or not, another surface must
    never supply a boundary of the palm patch. Traverse welded seam vertices.
    """
    active = strength > .05
    tri = inverse[faces[active[faces].any(axis=1)]]
    labels = np.arange(inverse.max()+1)
    while True:
        before = labels[tri]
        low = before.min(axis=1)
        if np.array_equal(before.max(axis=1), low):
            break
        for ids in before.T:
            np.minimum.at(labels, ids, low)
        labels = labels[labels]
    components = labels[inverse]
    return active & np.isin(components, components[strength >= .65])


def _cuts(local, faces, strength, width, radius, sign, joint):
    """Cut near the wrist and accept either solid or thin-walled input."""
    _, inverse = np.unique(local.round(7), axis=0, return_inverse=True)
    candidates = _reachable(faces, inverse.ravel(), strength)
    axial = local[:, 0] + .33*local[:, 1]
    depth0 = np.clip(.93*joint, .80*width, 1.23*width)
    # A raised cuff can extend behind the nominal wrist. Try successively
    # deeper cross sections, stopping after half a palm width.
    thresholds = depth0 + np.arange(26)*.02*width if radius else np.linspace(.55, .26, 12)
    for depth in thresholds:
        selected = candidates & (axial > -depth) if radius else candidates & (strength > depth)
        remove = selected[faces].any(axis=1)
        loops = _loops(faces[remove], inverse.ravel())
        if len(loops) not in (1, 2):
            continue
        oriented = []
        for loop in loops:
            yy, zz = local[loop, 1:].T
            area = sign * np.sum(yy*np.roll(zz, -1) - zz*np.roll(yy, -1)) / 2
            oriented.append((area, loop if sign > 0 else loop[::-1]))
        oriented.sort(key=lambda x: -x[0])
        area, outer = oriented[0]
        inner = oriented[1][1] if len(loops) == 2 else None
        border = local[outer]
        if (area < width**2*.10 or area > 1.4*width**2 or len(outer) < 8
                or (inner is not None and oriented[1][0] >= 0)
                or np.max(border[:, 0] + .23*border[:, 1]) > -.45*width
                or np.min(-border[:, 0]) < radius*1.3):
            continue
        if inner is not None:
            # The skin around a cavity can be thinner than a triangle.
            # Finish any inner shell behind the outer join to avoid poking
            # through the new palm when the wrist bends.
            active = np.flatnonzero(~remove & (strength[faces] > 0).any(axis=1))
            for _ in range(5):
                old = inverse.ravel()[inner]
                joined = np.isin(inverse.ravel()[faces[active]], old).any(axis=1)
                if not joined.any():
                    break
                expanded = remove.copy()
                expanded[active[joined]] = True
                nxt = _loops(faces[expanded], inverse.ravel())
                remain = [ring for ring in nxt if not np.isin(inverse.ravel()[ring], inverse.ravel()[outer]).any()]
                if len(nxt) != 2 or len(remain) != 1:
                    break
                remove = expanded
                inner = remain[0] if sign > 0 else remain[0][::-1]
                active = active[~joined]
                if np.max(axial[inner]) < np.min(axial[outer]) - .04*width:
                    break
        yield ~remove, outer, inner


def _stitch(a, b):
    """Two loops parameterized in the same direction."""
    if len(a) != len(b):
        raise ValueError("incompatible finger rings")
    return [(x, y, z) for x, y, z in zip(a, np.roll(a, -1), b)] + [
        (x, y, z) for x, y, z in zip(np.roll(a, -1), np.roll(b, -1), b)
    ]


def _bridge(outer, row, xyz, start):
    """Shortest cross-edge zipper between a scanned cuff and a new palm."""
    dist = np.linalg.norm(xyz[outer, None] - start[None], axis=2)
    a, b = np.unravel_index(np.argmin(dist), dist.shape)
    outer, row = np.roll(outer, -a), np.roll(row, -b)
    d = np.roll(dist, (-a, -b), axis=(0, 1))
    n, m = d.shape
    g = np.full((n+1, m+1), np.inf)
    g[0, 0] = 0
    for i in range(n+1):
        for j in range(m+1):
            if i or j:
                g[i, j] = d[i%n, j%m]**2 + min(g[i-1, j] if i else np.inf,
                                                 g[i, j-1] if j else np.inf)
    i, j = n, m
    faces = []
    while i or j:
        x, y = outer[i%n], row[j%m]
        if j == 0 or (i and g[i-1, j] <= g[i, j-1]):
            i -= 1
            faces.append((outer[i], x, y))
        else:
            j -= 1
            faces.append((x, y, row[j]))
    return faces


def _rectangle(low, high):
    """Contour of four-sided cells ordered counterclockwise looking upstream."""
    return ([(i, 0) for i in range(low, high)] + [(high, j) for j in range(4)] +
            [(i, 4) for i in range(high, low, -1)] + [(low, j) for j in range(4, 0, -1)])


class _Surface:
    def __init__(self, count, width, radius):
        self.offset = count
        self.width = width
        self.pitch = width/4
        self.radius = radius
        self.xyz, self.mapping, self.faces = [], [], []

    def add(self, point, digit, progress, lateral, depth):
        self.xyz.append(point)
        self.mapping.append((digit, progress, lateral, depth))
        return self.offset + len(self.xyz) - 1

    def cap(self, ring, tip, digit, progress=1.):
        end = self.add(tip, digit, progress, 0., 0.)
        self.faces.extend((a, b, end) for a, b in zip(ring, np.roll(ring, -1)))

    def bridge(self, local, outer, row):
        """Loft from the measured cuff into the metacarpal section.

        Align contours by angle instead of minimizing distance alone. On a
        bent wrist, the two centres can be offset by a whole finger width.
        """
        initial = local[outer]
        target = np.asarray(self.xyz)[np.asarray(row) - self.offset]

        def angles(x):
            v = x[:, 1:]
            v = (v - np.mean(v, axis=0))/np.maximum(np.ptp(v, axis=0), 1.e-8)
            return np.arctan2(v[:, 1], v[:, 0])

        order = np.lexsort((initial[:, 0], angles(initial)))
        a, b = angles(initial)[order], angles(target)
        samples = np.column_stack([np.interp(b, a, values[order], period=2*np.pi)
                                   for values in initial.T])
        previous = None
        for t in (.25, .50, .75):
            ring = []
            xyz = samples*(1-t) + target*t
            for k, pos in enumerate(xyz):
                _, _, u, v = self.mapping[row[k]-self.offset]
                ring.append(self.add(pos, 0, .10+.09*t, u, v))
            if previous is None:
                self.faces += _bridge(outer, ring, local, xyz)
            else:
                self.faces += _stitch(previous, ring)
            previous = ring
        self.faces += _stitch(previous, row)

    def palm(self, local, outer, inner):
        width, pitch, radius = self.width, self.pitch, self.radius
        if inner is not None:
            # TRELLIS can supply a hollow shell. End the interior inside the
            # cuff, with the opposite winding to the outside skin.
            heel = local[inner].mean(axis=0)
            heel[0] += .05*width
            self.cap(inner, heel, 0, .10)
        contour = _rectangle(0, 16)
        rows = []
        # Coordinates along the metacarpals. The opening on the +Z side is
        # the root of the thenar eminence. Its perimeter becomes the thumb.
        for step, distance in enumerate((.50, .41, .32, .23, .14, .06)):
            current = {}
            for i, j in contour:
                if j == 4 and 10 < i < 15 and 0 < step < 4:
                    continue
                u, v = (i-8)/8, (j-2)/2
                y = width*.5*u*(1 - .19*v*v)
                x = -distance*(width + .46*y)
                depth = pitch*(.57 + .27*distance)
                z = -radius - depth + depth*v*(1 - .30*u*u)
                # Broad heel of palm flows towards the scanned cuff.
                z += 1.05*distance**2 * (radius + .25*pitch + v*.55*pitch)
                if not radius:
                    z = depth*v*(1 - .30*u*u)
                current[i, j] = self.add([x, y, z], 0, .5 - .62*distance, u, v)
            row = [current[k] for k in contour if k in current]
            if not rows:
                self.bridge(local, outer, row)
            else:
                for n, key in enumerate(contour):
                    prev = rows[-1]
                    nxt = contour[(n+1)%len(contour)]
                    if step <= 4 and key[1] == 4 and 10 < key[0] <= 15:
                        continue
                    self.faces.extend([(prev[key], prev[nxt], current[key]),
                                       (prev[nxt], current[nxt], current[key])])
            rows.append(current)
        root = ([rows[k][10, 4] for k in range(4)] + [rows[4][i, 4] for i in range(10, 15)] +
                [rows[k][15, 4] for k in range(4, 0, -1)] + [rows[0][i, 4] for i in range(15, 10, -1)])
        self.thumb(root)
        web = {}
        for k in range(4):
            slot = _rectangle(4*k, 4*k+4)
            for i, j in slot:
                if (i, j) in web:
                    continue
                u, v = (i-8)/8, (j-2)/2
                y = width*.5*u*(1 - .06*v*v*abs(u)**6)
                phi = np.radians(18 - 13*(u-.12)**2)
                r = radius + .51*pitch*(1-v)
                x, z = r*np.sin(phi), -r*np.cos(phi)
                if not radius:
                    x, z = -.18*pitch*(u-.12)**2, .51*pitch*v
                web[i, j] = self.add([x, y, z], 0, .50, u, v)
            self.finger([web[p] for p in slot], 4-k)
        self.faces += _stitch([rows[-1][k] for k in contour], [web[k] for k in contour])

    def finger(self, web, digit):
        pitch, radius = self.pitch, self.radius
        across = (2.5-digit)*pitch
        # Scale each ray by the measured MCP spacing. The middle ray is
        # longest. The little finger is both shorter and narrower.
        length = (3.36, 3.61, 3.39, 2.75)[digit-1]*pitch
        r = .479*pitch*(1., 1., .972, .90)[digit-1]
        start = np.radians(18 - 13*(across/(2*pitch)-.12)**2)
        spread = np.clip(length/(radius+r), 1.88, 3.22)
        phi = np.linspace(-3*np.pi/4, 5*np.pi/4, 16, endpoint=False)
        previous = web
        # Three phalanges tangent to the handle have distinct support
        # planes. Soften the corners where the two joint pads would meet.
        contacts = np.array([.20, .58, .85])
        for t in [*.05*np.arange(1, 19), .94, .974, .993, 1.]:
            bulge = .055*np.exp(-((t-.4)/.06)**2) + .04*np.exp(-((t-.715)/.06)**2)
            taper = 1 - .20*t + bulge
            cap = np.sqrt(max(0., 1.-(max(0., t-.90)/.1)**2))
            thick = r*taper
            if radius:
                angle = start + spread*t
                outward = np.array([np.sin(angle), 0., -np.cos(angle)])
                y = across*(1 - .09*t)
                pad_angle = spread*np.min(abs(t-contacts))
                stretch = 1. + .68*(1./np.cos(pad_angle)-1.)
                base = np.array([0., y, 0.]) + (radius+thick)*stretch*outward
            else:
                # Resting flexion increases from the index to the little
                # finger. Follow a tangent arc while allowing slight splay.
                flex = np.radians(17. + 11.*digit)
                first = np.radians(5. + 2.*digit)
                angle = first + flex*t
                outward = np.array([np.sin(angle), 0., -np.cos(angle)])
                x = length*(np.sin(angle)-np.sin(first))/flex
                z = length*(np.cos(first)-np.cos(angle))/flex
                base = np.array([x, across*(1 + .11*t), z])
            if t == 1.:
                self.cap(previous, base, digit)
                break
            row = []
            for a in phi:
                lat, inner = np.cos(a), np.sin(a)
                v = base + cap*thick*(np.array([0., lat, 0.]) - inner*outward)
                row.append(self.add(v, digit, .5+.5*t, lat, inner))
            self.faces += _stitch(previous, row)
            previous = row

    def thumb(self, root):
        pitch, radius = self.pitch, self.radius
        # In cross-section the proximal thumb wraps clockwise against the
        # handle, while the distal pad needs room for the closed index under
        # it. Flare smoothly from the grip to the outer finger envelope.
        previous = root
        angles = np.linspace(-.75*np.pi, 1.25*np.pi, len(root), endpoint=False)
        t = np.r_[np.arange(0., .85, .08), .86, .91, .95, .98, .995, 1.]
        phi = -.21 + 2.17*t
        lift = np.clip((phi-.26)/1.16, 0., 1.)
        lift = lift*lift*(3 - 2*lift)
        reach = radius + pitch*(.65-.20*t + .97*lift)
        path = np.column_stack([
            -np.cos(phi)*reach,
            (1.16 + .42*np.sin(1.29*np.pi*t) - .12*t)*pitch,
            np.sin(phi)*reach,
        ])
        if not radius:
            # Relaxed opposition over the index side of the palm. Splay
            # from the base, then follow the length of the other rays.
            path = np.column_stack([
                -1.41 + 2.72*t,
                1.20 + 1.75*t - .49*t*t,
                1.20 + 1.17*t - 1.02*t*t,
            ])*pitch
        for i, (p, u) in enumerate(zip(path[:-1], t)):
            along = _unit(path[i+1] - path[max(0, i-1)])
            inward = _unit(np.cross([0., 1., 0.], along))
            lateral = np.cross(along, inward)
            pad = (.62-.17*u)*pitch
            cap = np.sqrt(1 - (max(0., u-.90)/.10)**2)
            row = []
            for a in angles:
                w, v = np.sin(a), np.cos(a)
                q = p + pad*cap*(lateral*w + inward*v)
                row.append(self.add(q, 5, .35+.65*u, w, v))
            self.faces += _stitch(previous, row)
            previous = row
        self.cap(previous, path[-1], 5)


def _unroll(local, strength, mapping):
    """Address the scanned hand at a similar anatomical level for texturing."""
    region = local[strength >= .65]
    digit, progress, lateral, depth = mapping.T
    start, end = np.quantile(region[:, 0], [.04, .98])
    x = start + progress*(end-start)
    bands = np.linspace(start, end, 7)
    extent = np.array([
        np.quantile(region[np.argsort(abs(region[:, 0]-t))[:max(8, len(region)//4)], 1:],
                    [.08, .92], axis=0) for t in bands
    ])
    u = np.where(digit == 0, lateral, np.where(digit == 5, 1., (2.5-digit)/2 + .2*lateral))
    return np.column_stack([x] + [
        np.interp(x, bands, bounds.mean(axis=1)) + .5*v*np.interp(x, bands, np.ptp(bounds, axis=1))
        for v, bounds in zip((u, depth), extent.transpose(2, 0, 1))
    ])


def _fair(local, patch, triangles, digits, mapping, radius):
    # Fair the transition with the original cut fixed. Smooth only through
    # the heel and the thenar eminence, leaving shaft contact points fixed.
    influence = np.clip((.5 - mapping[:, 1])/.16, 0., 1.) * (digits == 0)
    influence[mapping[:, 1] <= .1] = 0.
    influence[digits == 5] = np.clip((.50 - mapping[digits == 5, 1])/.22, 0., 1.)
    if not radius:
        transition = np.clip((.59-mapping[:, 1])/.15, 0., 1.)
        influence[(mapping[:, 1] > .4) & (digits != 5)] = transition[(mapping[:, 1] > .4) & (digits != 5)]
    mobile = np.flatnonzero(influence > 0)
    mesh = np.vstack([local, patch])
    edges = np.vstack((triangles[:, :2], triangles[:, 1:], triangles[:, [2, 0]]))
    edges = edges[np.isin(edges[:, 0], len(local)+mobile)]
    i = np.searchsorted(mobile, edges[:, 0]-len(local))
    degree = np.bincount(i, minlength=len(mobile))
    for _ in range(9):
        mean = np.column_stack([np.bincount(i, weights=v, minlength=len(mobile))
                                for v in mesh[edges[:, 1]].T])/degree[:, None]
        updated = mesh[len(local)+mobile]
        updated += .56*influence[mobile, None]*(mean - updated)
        mesh[len(local)+mobile] = updated
    return mesh


def _clear_shaft(mesh, count, triangles, radius):
    # Pad vertices can graze the cylinder while edges cut across it. Project
    # the full chord outwards. The seam remains at the original positions.
    ids, tri = np.unique(triangles, return_inverse=True)
    tri = tri.reshape(-1, 3)
    xz = mesh[ids][:, [0, 2]]
    a, b = np.vstack([tri[:, :2], tri[:, 1:], tri[:, [2, 0]]]).T
    for _ in range(8):
        delta = xz[b]-xz[a]
        t = np.clip(-np.sum(xz[a]*delta, axis=1)/np.maximum(1.e-16, np.sum(delta*delta, axis=1)), 0., 1.)
        gap = np.linalg.norm(xz[a]+t[:, None]*delta, axis=1)
        if np.min(gap) >= radius-1.e-8:
            break
        scale = np.ones(len(ids))
        np.maximum.at(scale, a, radius/np.maximum(gap, 1.e-8))
        np.maximum.at(scale, b, radius/np.maximum(gap, 1.e-8))
        if scale.max() > 1.2 or np.any(scale[ids < count] > 1.):
            raise ValueError("unsuitable shaft contact at the wrist")
        xz *= scale[:, None]
    else:
        raise ValueError("cannot clear the grip cylinder")
    mesh[count:, [0, 2]] = xz[ids >= count]
    return float(gap.min()-radius)


def _verify(mesh, triangles, radius):
    """Reject folded patches and grip chords crossing the cylinder axis."""
    from .cape_contact import _self_intersections

    tri = mesh[triangles]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    if not np.isfinite(tri).all() or np.any(area <= 1.e-12):
        raise ValueError("degenerate fitted hand triangle")
    if _self_intersections(tri, triangles):
        raise ValueError("fitted hand folds onto itself")
    if not radius:
        return
    # A large projected triangle might enclose the axis even if its edges
    # are all clear. Every valid surface face has an edge separating them.
    x, z = tri[:, :, 0], tri[:, :, 2]
    det = x*np.roll(z, -1, axis=1) - z*np.roll(x, -1, axis=1)
    if np.any(np.all(det > 0, axis=1) | np.all(det < 0, axis=1)):
        raise ValueError("fitted hand intersects the shaft axis")


def fit(points, faces, strength, wrist, basis, centre, shaft_sign, radius, height):
    """Return a welded replacement patch and its original material coordinates.

    The shaft basis and centre are the same local frame used for solving
    the weapon. Positive shaft coordinate points towards the blade.
    New triangles index the concatenation of original and added positions.
    """
    if radius <= 0:
        raise ValueError("positive grip radius required")
    return _fit(points, faces, strength, wrist, basis, centre, shaft_sign, radius, height)


def fit_free(points, faces, strength, wrist, basis, height, side):
    """Fit the unoccupied hand to the same topology with relaxed fingers."""
    return _fit(points, faces, strength, wrist, basis, np.zeros(3), side, 0., height)


def _fit(points, faces, strength, wrist, basis, centre, shaft_sign, radius, height):
    points = np.asarray(points, dtype=float)
    faces = np.asarray(faces)
    strength = np.asarray(strength)
    if (faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0 or faces.dtype.kind not in 'ui'
            or faces.min() < 0 or faces.max() >= len(points) or strength.ndim != 1
            or not np.isfinite(strength).all() or np.any((strength < 0) | (strength > 1.00001))
            or np.shape(centre) != (3,) or np.shape(wrist) != (3,)
            or not np.isfinite([*wrist, *centre, height, radius]).all()):
        raise ValueError('invalid skinned hand surface')
    if (points.shape != (len(strength), 3) or np.shape(basis) != (3, 3)
            or shaft_sign not in (-1, 1) or not np.isfinite(points).all()
            or not np.allclose(basis.T @ basis, np.eye(3), atol=1.e-6)
            or np.linalg.det(basis) < 0 or height <= 0):
        raise ValueError("invalid measured palm or shaft frame")
    frame = basis * np.array([1., shaft_sign, 1.])
    origin = wrist + basis @ centre
    local = (points-origin) @ frame
    observed = local[strength >= .65]
    if len(observed) < 48:
        raise ValueError("insufficient hand surface for a cylindrical grasp")
    span = np.ptp(np.quantile(observed[:, 1], [.03, .97]))
    if not .028*height < span < .095*height:
        raise ValueError("palm span inconsistent with measured height")
    length = np.ptp(np.quantile(observed[:, 0], [.03, .97]))
    width = np.clip(np.sqrt(.78*span * .54*length), .043*height, .052*height)
    if not radius:
        centre = np.array([1.03*width, 0., 0.])
        origin = wrist + basis @ centre
        local = (points-origin) @ frame
    elif not .14*width <= radius <= .30*width:
        raise ValueError("shaft radius beyond supported finger reach")
    joint = centre[0]+.33*shaft_sign*centre[1]
    # A valid boundary does not imply a valid loft. A twisted cuff or a
    # shallow hollow shell can fold into its own cap. Keep the nearest
    # section whose fitted surface passes the same checks as the final skin.
    failure = None
    for keep, outer, inner in _cuts(local, faces, strength, width, radius, shaft_sign, joint):
        surface = _Surface(len(points), width, radius)
        surface.palm(local, outer, inner)
        triangles = np.asarray(surface.faces, dtype=int)
        if shaft_sign < 0:
            triangles = triangles[:, ::-1].copy()
        patch = np.asarray(surface.xyz)
        mapping = np.asarray(surface.mapping)
        digits = mapping[:, 0].astype(int)
        mesh = _fair(local, patch, triangles, digits, mapping, radius)
        try:
            clearance = _clear_shaft(mesh, len(points), triangles, radius) if radius else None
            _verify(mesh, triangles, radius)
        except ValueError as err:
            failure = err
            continue
        break
    else:
        raise ValueError("cannot isolate a continuous, fold-free palm seam on this hand") from failure
    # For a split UV vertex use a representative on the retained side.
    retained = np.unique(faces[keep])
    seam = outer if inner is None else np.r_[outer, inner]
    existing = {tuple(p): j for p, j in zip(points[retained], retained)}
    try:
        joins = np.array([existing[tuple(p)] for p in points[seam]])
    except KeyError as err:
        raise ValueError("open or inconsistent wrist seam") from err
    table = np.arange(len(points)+len(surface.xyz))
    table[seam] = joins
    triangles = table[triangles]
    patch = mesh[len(points):]
    dist = np.linalg.norm(patch[:, None]-local[seam][None], axis=2)
    nearest = joins[np.argmin(dist, axis=1)]
    rigidity = np.clip((mapping[:, 1]-.1)/.31, 0., 1.)
    rigidity = np.where(digits == 5, 1., rigidity*rigidity*(3-2*rigidity))
    radial = np.linalg.norm(patch[:, [0, 2]], axis=1)
    report = dict(method="opposed cylindrical grasp", width_m=float(width),
                  seam_vertices=len(seam), replaced_faces=int((~keep).sum()),
                  shaft_radius_m=float(radius), clearance_m=clearance,
                  rest_self_intersections=0,
                  digit_clearance_m=[float(radial[digits == k].min()-radius) for k in range(1, 6)],
                  generated_vertices=len(patch), visual_approval=False)
    if not radius:
        report = dict(method='relaxed unoccupied hand', width_m=float(width),
                      seam_vertices=len(seam), replaced_faces=int((~keep).sum()),
                      rest_self_intersections=0, generated_vertices=len(patch), visual_approval=False)
    return dict(keep=keep, vertices=origin + patch @ frame.T, triangles=triangles,
                source=origin + _unroll(local, strength, mapping) @ frame.T,
                digits=digits, progress=mapping[:, 1], seam=nearest, rigidity=rigidity, report=report)
