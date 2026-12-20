"""Rest coordinates of a winged quadruped. World metres, Y up, Z forward."""


def rest() -> dict[str, tuple[float, float, float]]:
    joints = {
        "body": (0.0, 1.55, 0.0),
        "neck0": (0.0, 1.72, 1.10),
        "neck1": (0.0, 2.02, 1.58),
        "neck2": (0.0, 2.48, 1.89),
        "head": (0.0, 2.77, 2.30),
    }
    for i in range(9):
        joints[f"tail{i}"] = (0.0, 1.54 - 0.15 * i + 0.007 * i * i, -1.18 - 0.51 * i)
    for s, suffix in ((1, "_l"), (-1, "_r")):
        for name, x, y, z in (
            ("front", 0.50, 1.53, 1.04),
            ("elbow", 0.62, 0.87, 0.70),
            ("wrist", 0.61, 0.22, 1.19),
            ("rear", 0.41, 1.53, -1.04),
            ("knee", 0.55, 0.91, -0.56),
            ("ankle", 0.55, 0.23, -1.06),
            ("wing", 0.44, 1.96, 0.67),
            ("wing_arm", 1.74, 2.47, -0.18),
            ("wing_hand", 3.02, 2.96, 1.09),
            ("wing_tip", 4.81, 2.84, 0.40),
        ):
            joints[name + suffix] = (s * x, y, z)
    return joints


def parents() -> dict[str, str | None]:
    result: dict[str, str | None] = {"body": None}
    chains = [["neck0", "neck1", "neck2", "head"], [f"tail{i}" for i in range(9)]]
    for suffix in ("_l", "_r"):
        for parts in (
            ("front", "elbow", "wrist"),
            ("rear", "knee", "ankle"),
            ("wing", "wing_arm", "wing_hand", "wing_tip"),
        ):
            chains.append([part + suffix for part in parts])
    for chain in chains:
        result.update(zip(chain, ["body"] + chain[:-1]))
    return result
