"""Draw predicted-bone projections on the matching Blender diagnostic views."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.directory / "skeleton-projections.json").read_text(encoding="utf-8"))
    font = ImageFont.load_default()
    for view, bones in data["projections"].items():
        output = args.directory / f"skeleton_{view}.png"
        if output.exists():
            raise ValueError(f"refusing to overwrite {output}")
        image = Image.open(args.directory / f"mesh_{view}.png").convert("RGB")
        draw = ImageDraw.Draw(image)
        for bone in bones:
            head, tail = tuple(bone["head"]), tuple(bone["tail"])
            draw.line([head, tail], fill="#101010", width=7)
            draw.line([head, tail], fill="#35e3e0", width=3)
            x, y = head
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ffdb40", outline="#141414", width=1)
            draw.text((x + 4, y - 6), str(bone["bone"]), font=font, fill="white", stroke_width=2, stroke_fill="black")
        image.save(output)
    print(f"Wrote {len(data['projections'])} unqualified skeleton overlays to {args.directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
