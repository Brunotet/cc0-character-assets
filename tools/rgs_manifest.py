"""Measure every idle_0 / walk_0 part PNG and write a JSON manifest.

For each part: canvas size, tight bounding box of the visible pixels
(alpha > 8) and the visible pixel count. If every part shares one canvas,
the bounding boxes also give each part's rest position relative to the body.

usage: python tools/rgs_manifest.py <root-dir> <out.json>
"""
import json
import sys
from pathlib import Path

from PIL import Image

KEEP = ("idle_0.png", "walk_0.png")


def measure(path: Path) -> dict:
    im = Image.open(path).convert("RGBA")
    mask = im.getchannel("A").point(lambda v: 255 if v > 8 else 0)
    bbox = mask.getbbox()
    return {
        "size": list(im.size),
        "bbox": list(bbox) if bbox else None,
        "area_px": mask.histogram()[255],
    }


def main(root: str, out: str) -> None:
    base = Path(root)
    parts = {}
    for p in sorted(base.rglob("*.png")):
        if p.name in KEEP:
            parts[p.relative_to(base).as_posix()] = measure(p)
    sizes = sorted({tuple(v["size"]) for v in parts.values()})
    doc = {"root": base.as_posix(), "count": len(parts),
           "canvas_sizes": [list(s) for s in sizes], "parts": parts}
    Path(out).write_text(json.dumps(doc, indent=1))
    print(f"{len(parts)} parts, canvas sizes: {sizes}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
