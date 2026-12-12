"""Assemble a tinted RGS character, drive it with hand/foot/head tracks, render MP4.

Steps
  1. pick the part variants for one finished character by the smallest residual
     after the best per-channel tint (so recoloured parts still match);
  2. fit a per-channel multiplicative tint per part from the finished character
     (the pack's parts are neutral grey; the characters are tinted copies);
  3. stack parts in the derived draw order; hands / feet move with the tracks,
     the head group rolls and nods;
  4. render 12 drawings/s (held to 24 fps) as 1080x1920 and encode with ffmpeg.

Tracks use the flipbook/effectors.py names (L_hand_x ... head_roll, head_nod) and
are relative to their first frame. A synthetic demo track is built in; pass
--tracks tracks.json to use real mocap output instead.

usage: python tools/rgs_demo.py <rgs-root> <out-dir> [--char "Char 1"] [--seconds 6]
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rgs_order as R  # noqa: E402

ORDER = ["foot_R", "foot_L", "body", "hand_R", "hand_L", "head", "eyes", "hair", "mouth"]
HEAD_GROUP = ["head", "eyes", "hair", "mouth"]
FACE = ["eyes", "mouth"]
BG = (246, 241, 230)


def luma(a):
    return (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114).astype(np.float32)


def pick_variants(root, gt, box, frame):
    cands = {}
    for layer, (cat, prefix) in R.LAYERS.items():
        cands[layer] = {v: R.cut(R.load(root / R.PARTS / cat / v / f"{frame}.png"), box)
                        for v in R.variants(root, cat, prefix)}
    chosen = {layer: sorted(vs)[0] for layer, vs in cands.items()}
    for _ in range(2):  # pass 1 rough, pass 2 on visible pixels only
        for layer in ORDER:
            above = ORDER[ORDER.index(layer) + 1:]
            cover = np.zeros(gt.shape[:2], bool)
            for u in above:
                cover |= cands[u][chosen[u]][..., 3] > 250
            best = None
            for v, p in cands[layer].items():
                vis = (p[..., 3] > 250) & ~cover & (gt[..., 3] > 250)
                outside = int(((p[..., 3] > 250) & (gt[..., 3] < 5)).sum())
                if vis.sum() < 50:
                    continue
                pv = p[vis][:, :3].astype(np.float64)
                gv = gt[vis][:, :3].astype(np.float64)
                g = np.clip((gv * pv).sum(0) / np.maximum((pv * pv).sum(0), 1e-6), 0.2, 3.0)
                err = float(np.abs(gv - pv * g).max(axis=1).mean())
                score = -err - 50.0 * outside / max(int((p[..., 3] > 250).sum()), 1)
                if best is None or score > best[0]:
                    best = (score, v)
            if best:
                chosen[layer] = best[1]
    return chosen, {layer: cands[layer][chosen[layer]] for layer in ORDER}


def fit_tints(arrs, gt):
    gains, resid = {}, {}
    for layer in ORDER:
        above = ORDER[ORDER.index(layer) + 1:]
        cover = np.zeros(gt.shape[:2], bool)
        for u in above:
            cover |= arrs[u][..., 3] > 250
        p = arrs[layer]
        vis = (p[..., 3] > 250) & ~cover & (gt[..., 3] > 250)
        if vis.sum() < 200:
            gains[layer], resid[layer] = None, None
            continue
        pv = p[vis][:, :3].astype(np.float64)
        gv = gt[vis][:, :3].astype(np.float64)
        g = (gv * pv).sum(0) / np.maximum((pv * pv).sum(0), 1e-6)
        g = np.clip(g, 0.2, 3.0)
        err = float(np.abs(gv - pv * g).max(axis=1).mean())
        raw = float(np.abs(gv - pv).max(axis=1).mean())
        resid[layer] = {"tinted_err": round(err, 2), "raw_err": round(raw, 2)}
        gains[layer] = [round(float(x), 4) for x in g] if err < raw - 2 and err < 40 else None
    return gains, resid


class Rig:
    def __init__(self, root, char, frame="idle_0"):
        root = Path(root)
        gt_full = R.load(root / R.CHARS / char / "with hands" / f"{frame}.png")
        self.box = R.crop_box(gt_full)
        self.gt = R.cut(gt_full, self.box)
        tight = R.crop_box(gt_full, pad=0)
        self.char_w, self.char_h = tight[2] - tight[0], tight[3] - tight[1]
        self.cx, self.cy = (tight[0] + tight[2]) / 2, (tight[1] + tight[3]) / 2
        self.variants, arrs = pick_variants(root, self.gt, self.box, frame)
        self.gains, self.resid = fit_tints(arrs, self.gt)
        self.parts = {}
        for layer, a in arrs.items():
            a = a.copy()
            g = self.gains.get(layer)
            if g:
                a[..., :3] = np.clip(a[..., :3] * np.array(g), 0, 255).astype(np.uint8)
            img = Image.fromarray(a)
            bb = img.getbbox()
            self.parts[layer] = (img.crop(bb), (self.box[0] + bb[0], self.box[1] + bb[1]))
        self.torso = 0.31 * self.char_h
        hi, (hx, hy) = self.parts["head"]
        self.pivot = (hx + hi.width / 2, hy + hi.height * 0.92)
        self.head_h = hi.height

    @staticmethod
    def _blit(canvas, img, x, y):
        x, y = int(round(x)), int(round(y))
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + img.width, canvas.width), min(y + img.height, canvas.height)
        if x1 <= x0 or y1 <= y0:
            return
        canvas.alpha_composite(img.crop((x0 - x, y0 - y, x1 - x, y1 - y)), dest=(x0, y0))

    def compose(self, off=None, roll=0.0, nod=0.0, size=None, origin=None):
        """off[layer] = (dx, dy) in source pixels. Returns an RGBA image."""
        off = off or {}
        size = size or (self.box[2] - self.box[0], self.box[3] - self.box[1])
        ox, oy = origin if origin is not None else (self.box[0], self.box[1])
        canvas = Image.new("RGBA", size, (0, 0, 0, 0))
        hips = off.get("body", (0, 0))
        placed = set()
        # a hand that has moved well away from its rest spot is drawn in front
        front = [h for h in ("hand_R", "hand_L")
                 if math.hypot(off.get(h, (0, 0))[0] - hips[0], off.get(h, (0, 0))[1] - hips[1]) > 0.4 * self.torso]
        for layer in ORDER:
            if layer in front:
                continue
            if layer in HEAD_GROUP:
                if "head" in placed:
                    continue
                self._head_group(canvas, off, hips, roll, nod, ox, oy)
                placed.update(HEAD_GROUP)
                continue
            img, (x, y) = self.parts[layer]
            dx, dy = off.get(layer, (0, 0))
            if layer == "body":
                dx, dy = hips
            self._blit(canvas, img, x + dx - ox, y + dy - oy)
        for layer in front:
            img, (x, y) = self.parts[layer]
            dx, dy = off.get(layer, (0, 0))
            self._blit(canvas, img, x + dx - ox, y + dy - oy)
        return canvas

    def _head_group(self, canvas, off, hips, roll, nod, ox, oy):
        pad = int(self.head_h * 0.6)
        hi, (hx, hy) = self.parts["head"]
        gx0, gy0 = int(hx - pad), int(hy - pad)
        gw, gh = hi.width + 2 * pad, hi.height + 2 * pad
        grp = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
        for layer in ORDER:
            if layer not in HEAD_GROUP:
                continue
            img, (x, y) = self.parts[layer]
            dy = -nod * 0.012 * self.head_h if layer in FACE else 0.0
            self._blit(grp, img, x - gx0, y - gy0 + dy)
        if abs(roll) > 1e-3:
            grp = grp.rotate(roll, resample=Image.BICUBIC,
                             center=(self.pivot[0] - gx0, self.pivot[1] - gy0))
        self._blit(canvas, grp, gx0 + hips[0] - ox, gy0 + hips[1] - oy)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def procedural_tracks(seconds, fps):
    t = np.arange(0, seconds, 1 / fps)
    n = len(t)
    z = lambda: np.zeros(n)
    tr = {k: z() for k in ["L_hand_x", "L_hand_y", "R_hand_x", "R_hand_y", "L_foot_x", "L_foot_y",
                           "R_foot_x", "R_foot_y", "head_roll", "head_nod", "hip_y"]}
    wave = smooth((t - 1.2) / 0.5) * (1 - smooth((t - 4.0) / 0.5))
    tr["R_hand_y"] = 1.1 * wave
    tr["R_hand_x"] = 0.25 * wave + 0.28 * wave * np.sin(2 * math.pi * 1.8 * (t - 1.2))
    tr["head_roll"] = 7 * wave * np.sin(2 * math.pi * 0.9 * (t - 1.2))
    tr["head_nod"] = 8 * np.sin(2 * math.pi * 0.35 * t) * smooth(t / 1.0)
    walk = smooth((t - 4.4) / 0.4)
    ph = 2 * math.pi * 1.6 * (t - 4.4)
    tr["L_foot_y"] = 0.30 * walk * np.maximum(0, np.sin(ph))
    tr["R_foot_y"] = 0.30 * walk * np.maximum(0, -np.sin(ph))
    tr["L_foot_x"] = 0.20 * walk * np.sin(ph)
    tr["R_foot_x"] = -0.20 * walk * np.sin(ph)
    tr["L_hand_x"] = tr["L_hand_x"] - 0.30 * walk * np.sin(ph)
    tr["hip_y"] = 0.05 * np.sin(2 * math.pi * 0.9 * t) * smooth(t / 1.0) + 0.06 * walk * np.abs(np.sin(ph))
    return t, tr


def pose_from_tracks(rig, tr, i):
    T = rig.torso
    g = lambda k: float(tr[k][i] - tr[k][0]) if k in tr else 0.0
    lim = lambda v: max(-1.3 * T, min(1.3 * T, v))
    off = {}
    for side in ("L", "R"):
        # track x is "subject's right = +"; a character facing the viewer is mirrored,
        # so the sprite moves the opposite way on screen. Track y is up, image y is down.
        off[f"hand_{side}"] = (lim(-g(f"{side}_hand_x") * T), lim(-g(f"{side}_hand_y") * T))
        off[f"foot_{side}"] = (lim(-0.6 * g(f"{side}_foot_x") * T), lim(-0.6 * g(f"{side}_foot_y") * T))
    bob = -g("hip_y") * T
    off["body"] = (0.0, bob)
    for k in ("hand_L", "hand_R"):
        off[k] = (off[k][0], off[k][1] + bob)
    return off, g("head_roll"), g("head_nod")


def render(root, out_dir, char="Char 1", seconds=6.0, tracks=None, fps=12):
    out = Path(out_dir)
    frames = out / "_frames"
    frames.mkdir(parents=True, exist_ok=True)
    rig = Rig(root, char)

    view_h = rig.char_h * 2.0
    view_w = view_h * 9 / 16
    origin = (rig.cx - view_w / 2, rig.cy - view_h / 2)
    size = (int(round(view_w)), int(round(view_h)))
    shadow_y = rig.cy + rig.char_h / 2 - origin[1]

    if tracks:
        t = np.asarray(tracks["_t"]) if "_t" in tracks else np.arange(len(next(iter(tracks.values())))) / fps
        tr = {k: np.asarray(v) for k, v in tracks.items() if not k.startswith("_")}
    else:
        t, tr = procedural_tracks(seconds, fps)

    # rest-pose accuracy vs the finished character
    rest = rig.compose()
    rest_arr = np.asarray(rest)
    opaque = rig.gt[..., 3] > 250
    bad = opaque & ((R.colour_dist(rest_arr, rig.gt) > R.TOL) | (rest_arr[..., 3] < 250))
    rest.save(out / "rest_pose.png")
    Image.fromarray(rig.gt).save(out / "finished_character.png")

    for i in range(len(t)):
        off, roll, nod = pose_from_tracks(rig, tr, i)
        ch = rig.compose(off, roll, nod, size=size, origin=origin)
        frame = Image.new("RGBA", size, BG + (255,))
        sh = Image.new("RGBA", size, (0, 0, 0, 0))
        lift = max(abs(off["foot_L"][1]), abs(off["foot_R"][1])) / max(rig.torso, 1)
        wid = rig.char_w * (0.55 - 0.1 * min(lift, 1))
        ImageDraw.Draw(sh).ellipse((size[0] / 2 - wid / 2, shadow_y - 0.03 * rig.char_h,
                                    size[0] / 2 + wid / 2, shadow_y + 0.04 * rig.char_h),
                                   fill=(60, 50, 40, 70))
        frame.alpha_composite(sh)
        frame.alpha_composite(ch)
        frame.convert("RGB").resize((1080, 1920), Image.LANCZOS).save(frames / f"f_{i:04d}.png")

    mp4 = out / "demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    str(frames / "f_%04d.png"), "-r", "24", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)], check=True)
    for f in frames.glob("*.png"):
        f.unlink()
    frames.rmdir()
    report = {"char": char, "variants": rig.variants, "tint_gains": rig.gains,
              "tint_residuals": rig.resid, "rest_pose_mismatch_px": int(bad.sum()),
              "rest_pose_opaque_px": int(opaque.sum()),
              "rest_pose_mismatch_pct": round(100 * float(bad.sum()) / max(int(opaque.sum()), 1), 2),
              "drawings": len(t), "video": str(mp4)}
    (out / "demo_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("char", "variants", "rest_pose_mismatch_pct", "drawings")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--char", default="Char 1")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--tracks", default=None)
    a = ap.parse_args()
    trk = json.loads(Path(a.tracks).read_text()) if a.tracks else None
    render(a.root, a.out, a.char, a.seconds, trk)
