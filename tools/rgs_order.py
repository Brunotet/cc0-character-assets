"""Derive draw order + variants for the RGS parts from the finished characters.

The pack ships complete characters ("Char N / with hands"). All parts and the
characters share one canvas, so stacking the right parts in the right order
must reproduce a character exactly. We use that as ground truth:

  1. per part category, pick the variant that best explains the character
     (opaque pixels match the character's colour; none lies where the
     character is empty);
  2. for every pair of overlapping parts, count the overlap pixels where the
     character shows A's colour vs B's colour -> who is on top;
  3. sum the votes over all characters/frames and topologically sort;
  4. re-composite in that order and report how many character pixels differ.

usage: python tools/rgs_order.py <rgs-root> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PACK = "Free 2D Animated Vector Game Character Sprites"
PARTS = f"{PACK}/Animated body parts"
CHARS = f"{PACK}/Full body animated characters"

# layer -> (category folder, variant-folder prefix)
LAYERS = {
    "foot_R": ("Right feet", "footR"), "foot_L": ("Left feet", "footL"),
    "body": ("Bodies", "body"),
    "hand_R": ("Right hands", "handR"), "hand_L": ("Left hands", "handL"),
    "head": ("Heads", "head"), "hair": ("Hairs", "hair"),
    "eyes": ("Eyes", "eyes"), "mouth": ("Mouths", "mouth"),
}
DEFAULT_ORDER = list(LAYERS)  # bottom -> top fallback
TOL = 24
FRAMES = ("idle_0", "walk_0")


def load(path):
    return np.asarray(Image.open(path).convert("RGBA"))


def crop_box(gt, pad=8):
    ys, xs = np.nonzero(gt[..., 3] > 5)
    h, w = gt.shape[:2]
    return (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
            min(xs.max() + pad, w), min(ys.max() + pad, h))


def cut(a, box):
    x0, y0, x1, y1 = box
    return a[y0:y1, x0:x1]


def over(base, top):
    b = base.astype(np.float32) / 255
    t = top.astype(np.float32) / 255
    ta, ba = t[..., 3:4], b[..., 3:4]
    oa = ta + ba * (1 - ta)
    oc = (t[..., :3] * ta + b[..., :3] * ba * (1 - ta)) / np.maximum(oa, 1e-6)
    return (np.concatenate([oc, oa], -1) * 255 + 0.5).astype(np.uint8)


def colour_dist(a, b):
    return np.abs(a[..., :3].astype(int) - b[..., :3].astype(int)).max(axis=2)


def variant_score(part, gt):
    opaque = part[..., 3] > 250
    if not opaque.any():
        return -1e9
    match = opaque & (colour_dist(part, gt) <= TOL) & (gt[..., 3] > 250)
    impossible = opaque & (gt[..., 3] < 5)  # visible part where character is empty
    return int(match.sum()) - 5 * int(impossible.sum())


def variants(root, category, prefix):
    base = root / PARTS / category
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and p.name.startswith(prefix))


def pair_votes(a, b, gt):
    ov = (a[..., 3] > 250) & (b[..., 3] > 250) & (gt[..., 3] > 250)
    da, db = colour_dist(a, gt), colour_dist(b, gt)
    a_top = ov & (da <= TOL) & (db > TOL + 10)
    b_top = ov & (db <= TOL) & (da > TOL + 10)
    return int(a_top.sum()), int(b_top.sum())


def toposort(edges, names):
    below = {n: set() for n in names}  # n -> set of layers that must be under n
    for lo, hi in edges:
        below[hi].add(lo)
    order, left = [], list(names)
    while left:
        ready = [n for n in left if below[n] <= set(order)]
        if not ready:
            return None
        pick = min(ready, key=DEFAULT_ORDER.index)
        order.append(pick)
        left.remove(pick)
    return order


def main(root, out):
    root = Path(root)
    samples, votes = [], {}
    for char_dir in sorted((root / CHARS).glob("Char *")):
        for frame in FRAMES:
            gt_path = char_dir / "with hands" / f"{frame}.png"
            if not gt_path.exists():
                continue
            gt_full = load(gt_path)
            box = crop_box(gt_full)
            gt = cut(gt_full, box)
            chosen = {}
            for layer, (cat, prefix) in LAYERS.items():
                best = None
                for v in variants(root, cat, prefix):
                    img = cut(load(root / PARTS / cat / v / f"{frame}.png"), box)
                    s = variant_score(img, gt)
                    if best is None or s > best[0]:
                        best = (s, v, img)
                chosen[layer] = best
            for i, a in enumerate(LAYERS):
                for b in list(LAYERS)[i + 1:]:
                    na, nb = pair_votes(chosen[a][2], chosen[b][2], gt)
                    k = f"{a}>{b}"
                    votes[k] = votes.get(k, 0) + na
                    k = f"{b}>{a}"
                    votes[k] = votes.get(k, 0) + nb
            samples.append({"char": char_dir.name, "frame": frame,
                            "variants": {k: v[1] for k, v in chosen.items()},
                            "_gt": gt, "_parts": {k: v[2] for k, v in chosen.items()}})

    edges = []
    for i, a in enumerate(LAYERS):
        for b in list(LAYERS)[i + 1:]:
            ab, ba = votes.get(f"{a}>{b}", 0), votes.get(f"{b}>{a}", 0)
            if ab - ba >= 10:
                edges.append((b, a))      # b below a
            elif ba - ab >= 10:
                edges.append((a, b))
    order = toposort(edges, list(LAYERS)) or DEFAULT_ORDER

    report = []
    for s in samples:
        comp = np.zeros_like(s["_gt"])
        for layer in order:
            comp = over(comp, s["_parts"][layer])
        gt = s["_gt"]
        opaque = gt[..., 3] > 250
        bad = opaque & ((colour_dist(comp, gt) > TOL) | (comp[..., 3] < 250))
        report.append({"char": s["char"], "frame": s["frame"],
                       "variants": s["variants"],
                       "gt_opaque_px": int(opaque.sum()),
                       "mismatch_px": int(bad.sum())})
    doc = {"order_bottom_to_top": order, "ordering_from_votes": order != DEFAULT_ORDER,
           "votes": {k: v for k, v in sorted(votes.items()) if v},
           "samples": report}
    Path(out).write_text(json.dumps(doc, indent=1))
    worst = max((r["mismatch_px"] / max(r["gt_opaque_px"], 1) for r in report), default=0)
    print("order:", order, "| samples:", len(report), "| worst mismatch: %.4f" % worst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
