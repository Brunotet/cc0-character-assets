"""Explain WHY the stacked parts differ from the finished RGS characters.

For the first sample of Char 1 and Char 2 (idle) split the mismatch into
  - uncovered: character pixels that no chosen part covers (missing parts)
  - colour_bad: covered, but the colour differs (recolour / shading)
and give mean colours plus a per-layer explained / outside-character count.

usage: python tools/rgs_diag.py <rgs-root> <rgs_order.json> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rgs_order as R  # noqa: E402


def mean_rgb(a, mask):
    return [int(x) for x in a[mask][:, :3].mean(axis=0)] if mask.any() else None


def main(root, order_json, out):
    root = Path(root)
    doc = json.loads(Path(order_json).read_text())
    order = doc["order_bottom_to_top"]
    rows = []
    for s in doc["samples"]:
        if s["frame"] != "idle_0" or s["char"] not in ("Char 1", "Char 2"):
            continue
        gt_full = R.load(root / R.CHARS / s["char"] / "with hands" / "idle_0.png")
        box = R.crop_box(gt_full)
        gt = R.cut(gt_full, box)
        parts = {layer: R.cut(R.load(root / R.PARTS / R.LAYERS[layer][0] / v / "idle_0.png"), box)
                 for layer, v in s["variants"].items()}
        comp = np.zeros_like(gt)
        covered = np.zeros(gt.shape[:2], bool)
        for layer in order:
            comp = R.over(comp, parts[layer])
            covered |= parts[layer][..., 3] > 250
        opaque = gt[..., 3] > 250
        uncovered = opaque & ~covered
        cbad = opaque & covered & (R.colour_dist(comp, gt) > R.TOL)
        per_layer = {}
        for layer in order:
            p = parts[layer]
            po = p[..., 3] > 250
            per_layer[layer] = [int(po.sum()),
                                int((po & opaque & (R.colour_dist(p, gt) <= R.TOL)).sum()),
                                int((po & (gt[..., 3] < 5)).sum())]
        ys, xs = np.nonzero(uncovered)
        rows.append({
            "char": s["char"], "variants": s["variants"], "gt_opaque": int(opaque.sum()),
            "uncovered_px": int(uncovered.sum()),
            "uncovered_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
            "uncovered_rgb": mean_rgb(gt, uncovered),
            "colour_bad_px": int(cbad.sum()),
            "colour_bad_gt_rgb": mean_rgb(gt, cbad), "colour_bad_stack_rgb": mean_rgb(comp, cbad),
            "crop_box": [int(v) for v in box],
            "per_layer_opaque_explained_outside": per_layer,
        })
    Path(out).write_text(json.dumps(rows, indent=1))
    print("diag rows:", len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
