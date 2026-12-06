"""E1b crop control: the POT-210 poster-centred crop (one fixed square per window, upscaled to 518) applied to real 3D video, so that
the crop + upscale itself can be ruled out as the cause of what VGGT and the frozen rule do on POT-210.

Source: the ooddev development recordings (TUM, real 3D scenes; dev set, not OOD v2 test), trajectory layout of rgbd_to_traj.py
($S/data/ood_dev_traj/<rec>/frame.XXXX.jpg, frame.XXXX.z.npy planar z in m, cams.json), windows = the ooddev scene items
(4 frames, src_frames, nominal s). Excluded: tum-fr3-nnf / nnl (flat textureless floors, not 3D) and s = 0 (rotation only).
Per window three variants, the same 4 source frames, ONE fixed square box for all 4 frames, resized to 518 with cv2.INTER_AREA
(as ingest_captures.square_crop and e1b_pot210 extract):
  centre  the 518 centre-square protocol of every earlier run (reference, paired)
  rel     POT geometry relative to the centre square: side = rho * S, centre = frame centre + (ox, oy) * S, where (rho, ox, oy) =
          (side, box centre - frame centre) / 720 of a POT window drawn at random (S = short side of the frame = 480 for TUM)
  up      POT upscale: side = the POT window's side in px (= 518 / its scale factor; capped at S), centre offset as in rel
Boxes are shifted to lie inside the frame. GT: the crop of frame 0's z map (INTER_NEAREST) as gt_depth.npz (depth [1, 518, 518]) for
the relief of the GT (a6_common.relief with gt_inv); s_crop = |C_3 - C_0| / median GT z inside the crop of frame 0.

  python -I e1b_cropctl.py build --index 'GLOB' --data DIR --pot WINDOWS_JSON --out DIR --remote_root DIR
"""
import argparse, glob, json, os, zlib
import numpy as np

RES = 518
VARIANTS = ("centre", "rel", "up")
LEVELS = (0.01, 0.02, 0.04, 0.08, 0.16)
EXCLUDE = ("tum-fr3-nnf", "tum-fr3-nnl")
PER_REC_LEVEL = 4
SEED = 0


def box_for(variant, h, w, pot):
    S = float(min(h, w))
    if variant == "centre":
        return ((w - S) / 2, (h - S) / 2, S)
    side_p = pot["box"][2]
    cx_p, cy_p = pot["box"][0] + side_p / 2, pot["box"][1] + side_p / 2
    rho, ox, oy = side_p / 720.0, (cx_p - 640.0) / 720.0, (cy_p - 360.0) / 720.0
    side = rho * S if variant == "rel" else min(side_p, S)
    cx, cy = w / 2 + ox * S, h / 2 + oy * S
    x0 = float(np.clip(cx - side / 2, 0, w - side)); y0 = float(np.clip(cy - side / 2, 0, h - side))
    return (x0, y0, float(side))


def crop(img, box, interp):
    import cv2
    x0, y0, s = (int(round(v)) for v in box)
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (RES, RES), interpolation=interp)


def centre_of(cam):
    R = np.asarray(cam["R_cw"], float); t = np.asarray(cam["t_cw"], float)
    return -R.T @ t


def cmd_build(a):
    import cv2
    items = []
    for f in sorted(glob.glob(a.index)):
        for line in open(f):
            r = json.loads(line)
            if r["src_scene"] in EXCLUDE or not any(abs(r["s"] - L) < 1e-6 for L in LEVELS):
                continue
            items.append(r)
    pot = [w for w in json.load(open(a.pot))["windows"]]
    print(f"[build] {len(items)} eligible ooddev scene items; {len(pot)} POT windows to draw the crop geometry from")
    rng = np.random.default_rng(SEED)
    keep = []
    for rec in sorted({r["src_scene"] for r in items}):
        for L in LEVELS:
            cand = sorted([r for r in items if r["src_scene"] == rec and abs(r["s"] - L) < 1e-6], key=lambda r: r["tag"])
            if not cand:
                continue
            pick = rng.choice(len(cand), size=min(PER_REC_LEVEL, len(cand)), replace=False)
            keep += [cand[i] for i in sorted(pick)]
    print(f"[build] kept {len(keep)} windows ({PER_REC_LEVEL} per recording and level)")
    os.makedirs(os.path.join(a.out, "lists"), exist_ok=True)
    lst, rows = [], []
    cams_cache = {}
    for r in keep:
        meta = json.load(open(os.path.join(r["scene_dir"], "meta.json")))
        rec = meta["src_scene"]; fr = meta["src_frames"]
        d = os.path.join(a.data, rec)
        if rec not in cams_cache:
            cams_cache[rec] = json.load(open(os.path.join(d, "cams.json")))
        cams = cams_cache[rec]["frames"]
        imgs = [cv2.imread(os.path.join(d, f"frame.{i:04d}.jpg"), cv2.IMREAD_COLOR) for i in fr]
        z0 = np.load(os.path.join(d, f"frame.{fr[0]:04d}.z.npy")).astype(np.float32)
        h, w = imgs[0].shape[:2]
        assert z0.shape == (h, w), (z0.shape, h, w)
        base = abs(np.linalg.norm(centre_of(cams[str(fr[-1])]) - centre_of(cams[str(fr[0])])))
        pw = pot[int(rng.integers(len(pot)))]
        name = os.path.basename(r["scene_dir"].rstrip("/")) + f"_s{r['s']:.2f}"
        for v in VARIANTS:
            box = box_for(v, h, w, pw)
            out = os.path.join(a.out, "cc", v, name)
            os.makedirs(out, exist_ok=True)
            for k, im in enumerate(imgs):
                cv2.imwrite(os.path.join(out, f"{k:02d}.png"), crop(im, box, cv2.INTER_AREA))
            zc = crop(np.nan_to_num(z0, nan=0.0), box, cv2.INTER_NEAREST)
            np.savez_compressed(os.path.join(out, "gt_depth.npz"), depth=zc[None].astype(np.float32))
            x0, y0, s = (int(round(q)) for q in box)
            zz = z0[y0:y0 + s, x0:x0 + s]; zz = zz[np.isfinite(zz) & (zz > 0)]
            m = dict(variant=v, item=name, rec=rec, src_frames=fr, s=float(r["s"]), s_achieved=float(meta.get("s_achieved", r["s"])),
                     s_crop=float(base / np.median(zz)) if zz.size else float("nan"), box=list(box), scale=RES / box[2], frame_hw=[h, w],
                     pot_window=pw["win"], pot_box=pw["box"], pot_scale=pw["scale"], scene_dir=r["scene_dir"])
            json.dump(m, open(os.path.join(out, "meta.json"), "w"))
            rows.append(m)
            lst.append(f"{a.remote_root}/cc/{v}/{name}")
    open(os.path.join(a.out, "lists", "cc.txt"), "w").write("\n".join(lst) + "\n")
    json.dump(rows, open(os.path.join(a.out, "cc_windows.json"), "w"), indent=1)
    for v in VARIANTS:
        sc = np.array([m["scale"] for m in rows if m["variant"] == v])
        print(f"[build] {v}: {len(sc)} windows, scale median {np.median(sc):.2f} [{sc.min():.2f}, {sc.max():.2f}]")
    print(f"[build] list lists/cc.txt ({len(lst)} sequences)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build"); p.add_argument("--index", required=True); p.add_argument("--data", required=True)
    p.add_argument("--pot", required=True); p.add_argument("--out", required=True); p.add_argument("--remote_root", required=True)
    a = ap.parse_args()
    {"build": cmd_build}[a.cmd](a)
