"""Colour measurements for registered, unlit surface renders."""
from __future__ import annotations

import numpy as np
from PIL import Image

from .surface_registration import _lab


def delta_e_2000(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """CIEDE2000 with unit parametric factors; inputs are arrays of Lab triplets."""
    l1, a1, b1 = np.moveaxis(np.asarray(first, dtype=float), -1, 0)
    l2, a2, b2 = np.moveaxis(np.asarray(second, dtype=float), -1, 0)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(cbar**7 / (cbar**7 + 25**7)))
    ap1, ap2 = (1 + g) * a1, (1 + g) * a2
    cp1, cp2 = np.hypot(ap1, b1), np.hypot(ap2, b2)
    hp1 = np.mod(np.degrees(np.arctan2(b1, ap1)), 360)
    hp2 = np.mod(np.degrees(np.arctan2(b2, ap2)), 360)
    dl, dc = l2 - l1, cp2 - cp1
    dh = hp2 - hp1
    dh = np.where(cp1 * cp2 == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    d_h = 2 * np.sqrt(cp1 * cp2) * np.sin(np.radians(dh / 2))
    lbar, cpbar = (l1 + l2) / 2, (cp1 + cp2) / 2
    hsum = hp1 + hp2
    hbar = np.where(cp1 * cp2 == 0, hsum,
                    np.where(np.abs(hp1 - hp2) <= 180, hsum / 2,
                             np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))
    sl = 1 + 0.015 * (lbar - 50)**2 / np.sqrt(20 + (lbar - 50)**2)
    sc, sh = 1 + 0.045 * cpbar, 1 + 0.015 * cpbar * t
    rt = (-2 * np.sqrt(cpbar**7 / (cpbar**7 + 25**7))
          * np.sin(np.radians(60 * np.exp(-((hbar - 275) / 25)**2))))
    x, y, z = dl / sl, dc / sc, d_h / sh
    return np.sqrt(np.maximum(x*x + y*y + z*z + rt*y*z, 0))


def measure_front(reference: Image.Image, rendered: Image.Image) -> dict[str, float | int | str]:
    a = np.asarray(reference.convert("RGBA"))
    b = np.asarray(rendered.convert("RGBA"))
    if a.shape != b.shape:
        raise ValueError("Registered reference and albedo render have different dimensions")
    mask = (a[:, :, 3] >= 250) & (b[:, :, 3] >= 250)
    if not mask.any():
        return {"status": "unavailable", "pixels": 0}
    delta = delta_e_2000(_lab(a[mask, :3]), _lab(b[mask, :3]))
    return {"status": "measured", "pixels": int(mask.sum()),
            "median_delta_e_2000": float(np.median(delta)),
            "share_over_15": float(np.mean(delta > 15))}
