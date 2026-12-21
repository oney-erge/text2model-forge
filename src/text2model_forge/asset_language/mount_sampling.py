"""Sample a carried prop against the retimed glTF joint hierarchy."""

from dataclasses import replace

import numpy as np

from ..articulation.motion import matrix_to_quat, quat_normalize, quat_slerp, quat_to_matrix


def adaptive_mount(clip, socket, weapon, start, rate):
    """Return shifted times, root positions, rotation matrices and error evidence.

    Linear translation and quaternion interpolation in the world frame can
    cut through a curved wrist trajectory. Compare each baked interval to
    the actual socket at quarter points, then bisect only failing intervals.
    Include rounding of the stored channels and the retimed skeleton keys.
    """
    from .handling import _world

    if not np.isfinite([start, rate]).all() or start < 0 or rate <= 0:
        raise ValueError("invalid mounted motion timing")
    shifted = {k: (start + t/rate).astype("<f4").astype(float) for k, t in clip.times.items()}
    if any(np.any(np.diff(t) <= 0) for t in shifted.values()):
        raise ValueError("retimed joint keys collide at glTF precision")
    timed = replace(clip, times=shifted)
    clock = timed.grid
    if len(clock) < 2:
        raise ValueError("expected a moving socket")
    offset = np.asarray(weapon["translation"])
    orient = quat_to_matrix(np.asarray(weapon["rotation"]))
    # Bound displacement at twice the wrist-to-grip distance. This includes
    # contact along the handle without treating a distant blade as a finger.
    radius = 2.*np.linalg.norm(offset)

    def mounted(times):
        p, r = _world(timed, socket, times)
        return p + r @ offset, matrix_to_quat(r @ orient)

    original = len(clock)
    fractions = np.array([.25, .5, .75])
    passes = 0
    while True:
        p, q = mounted(clock)
        fp = p.astype("<f4").astype(float)
        fq = quat_normalize(q.astype("<f4").astype(float))
        # At large world offsets a float32 position may already be uncertain
        # by more than a micrometre even if every key is stored exactly.
        budget = max(8.e-7, 2.*float(np.spacing(np.float32(np.max(np.abs(fp))))))
        tests = clock[:-1, None] + np.diff(clock)[:, None]*fractions
        exact, target = mounted(tests.ravel())
        linear = fp[:-1, None] + np.diff(fp, axis=0)[:, None]*fractions[:, None]
        interp = quat_slerp(fq[:-1, None], fq[1:, None], fractions[None, :, None]).reshape(-1, 4)
        drift = np.linalg.norm(exact-linear.reshape(-1, 3), axis=1)
        sign = np.where(np.sum(target*interp, axis=1) < 0., -1., 1.)
        # A unit quaternion chord is an upper bound for half the associated
        # positional error on a sphere of unit radius.
        turn = 2.*np.linalg.norm(target-interp*sign[:, None], axis=1)
        error = (drift + radius*turn).reshape(-1, len(fractions))
        split = np.max(error, axis=1) > budget
        if not split.any():
            break
        mids = tests[split, 1].astype("<f4").astype(float)
        if np.any((mids <= clock[:-1][split]) | (mids >= clock[1:][split])):
            raise ValueError("mount tolerance exceeds glTF timestamp precision")
        clock = np.sort(np.r_[clock, mids])
        passes += 1

    report = dict(input_keys=original, baked_keys=len(clock), passes=passes,
                  tested_interpolants=int(error.size), measured_radius_m=float(radius),
                  mount_tolerance_m=budget, max_interpolated_error_m=float(error.max()),
                  max_translation_error_m=float(drift.max()), max_orientation_chord=float(turn.max()))
    return clock, p, quat_to_matrix(q), report
