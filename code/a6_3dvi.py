"""A6 step 3: the full 3D Visual Illusion real test set (Yao et al., NeurIPS 2025; Apache-2.0) with base VGGT and the frozen
RBA-select rule. real_illusion.py built the pilot set from frame_0000 of each scene (82 pairs); the test split holds 455
rectified ZED stereo frames (left / right, L515 GT disparity, illusion mask) in 83 scene folders.

  build  every frame of every scene -> square crop (1024 px, centred on the median of the illusion mask, as real_illusion.py)
           mono    [left]                      (no parallax)
           stereo  [left, right]               (ZED baseline 12 cm: s = disparity / focal, about 0.03-0.1)
           multi   [left_f, left_f+1, left_f+2] (cyclic; PaperOnTable / PosterAndObject scenes only: the handheld camera moves between
                   the frames, so these are different viewpoints; video* scenes have a fixed camera and a changing screen content)
           crop window and GT (disparity, mask) are those of the reference frame f
  eval   relief of the predicted inverse depth inside the illusion mask (frame 0 of the sequence) against the GT disparity
           relief of the same pixels, for the base run and the frozen rule (rba_apply region rule: a switched frame 0 is a plane)
Usage:
  a6_3dvi.py build --root .../real/test --out $A6/3dvi
  a6_3dvi.py eval  --out $A6/3dvi --run $A6/outputs/3dvi --json $A6/outputs/3dvi/eval.json
"""
import argparse, glob, json, os, re, sys
import numpy as np


def read_pfm(path):
    with open(path, "rb") as f:
        header = f.readline().decode().strip()
        color = header == "PF"
        w, h = map(int, re.findall(r"\d+", f.readline().decode())[:2])
        scale = float(f.readline().decode().strip())
        data = np.fromfile(f, "<f4" if scale < 0 else ">f4")
    data = data.reshape(h, w, 3) if color else data.reshape(h, w)
    return np.flipud(data).astype(np.float32)


def category(scene):
    return "video_monitor" if scene.startswith("video_monitor") else scene.split("_")[0]


def build(root, out, size=1024, n_multi=3):
    import cv2
    made = {"mono": [], "stereo": [], "multi": []}
    skipped = []
    for scene in sorted(os.listdir(os.path.join(root, "left"))):
        frames = sorted(f[:-4] for f in os.listdir(os.path.join(root, "left", scene)) if f.endswith(".png"))
        cache = {}

        def left(fn):
            if fn not in cache:
                cache[fn] = cv2.imread(os.path.join(root, "left", scene, fn + ".png"))
            return cache[fn]

        for i, fn in enumerate(frames):
            L = left(fn); R = cv2.imread(os.path.join(root, "right", scene, fn + ".png"))
            mp = os.path.join(root, "mask", scene, fn + ".jpg"); dp = os.path.join(root, "disp", scene, fn + ".pfm")
            if L is None or R is None or not os.path.exists(mp) or not os.path.exists(dp):
                skipped.append((scene, fn, "missing file")); continue
            M = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
            D = read_pfm(dp)
            if M.sum() < 500:
                skipped.append((scene, fn, f"mask {int(M.sum())} px")); continue
            h, w = M.shape
            side = min(h, w, size)
            ys, xs = np.nonzero(M)
            cy, cx = int(np.median(ys)), int(np.median(xs))
            y0 = int(np.clip(cy - side // 2, 0, h - side)); x0 = int(np.clip(cx - side // 2, 0, w - side))
            crop = lambda a: a[y0:y0 + side, x0:x0 + side]
            dv = crop(D)[crop(M) & (crop(D) > 0)]
            jobs = [("mono", [L], f"{scene}_{fn}", [fn]), ("stereo", [L, R], f"{scene}_{fn}", [fn, fn + "_R"])]
            if not scene.startswith("video") and len(frames) >= n_multi:
                views = [frames[(i + k) % len(frames)] for k in range(n_multi)]
                jobs.append(("multi", [left(v) for v in views], f"{scene}_{fn}_mv{n_multi}", views))
            for mode, imgs, name, views in jobs:
                d = os.path.join(out, mode, name)
                os.makedirs(d, exist_ok=True)
                for k, im in enumerate(imgs):
                    cv2.imwrite(os.path.join(d, f"{k:02d}.png"), crop(im))
                np.savez_compressed(os.path.join(d, "gt.npz"), disp=crop(D).astype(np.float32), mask=crop(M))
                json.dump({"family": "real_illusion_a6", "scene": scene, "frame": fn, "mode": mode, "category": category(scene),
                           "crop": [y0, x0, side], "median_disp_px": float(np.median(dv)) if len(dv) else None,
                           "mask_frac": float(crop(M).mean()), "views": views}, open(os.path.join(d, "meta.json"), "w"))
                made[mode].append(d)
    for mode, lst in made.items():
        open(os.path.join(out, f"list_{mode}.txt"), "w").write("\n".join(lst) + "\n")
    open(os.path.join(out, "list_all.txt"), "w").write("\n".join(made["mono"] + made["stereo"] + made["multi"]) + "\n")
    open(os.path.join(out, "list_rba.txt"), "w").write("\n".join(made["stereo"] + made["multi"]) + "\n")
    json.dump({"skipped": skipped, "n": {k: len(v) for k, v in made.items()}}, open(os.path.join(out, "build.json"), "w"), indent=1)
    print({k: len(v) for k, v in made.items()}, "skipped", skipped)


# ----------------------------------------------------------------------------- evaluation

def rows_of(model_dir, rba_dir, lst, fcal=1543.5):
    import cv2
    from a6_common import relief, rule_record, seq_key
    rows = []
    for sd in lst:
        f = os.path.join(model_dir, seq_key(sd) + ".npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        meta = json.load(open(os.path.join(sd, "meta.json"))); g = np.load(os.path.join(sd, "gt.npz"))
        pred = z["depth_z"][0].astype(np.float64); h, w = pred.shape
        mask = cv2.resize(g["mask"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        disp = cv2.resize(g["disp"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        r, rg, n = relief(pred, disp.astype(np.float64), mask)
        if r != r:
            continue
        row = {"sd": sd, "name": os.path.basename(sd), "scene": meta["scene"], "cat": meta["category"], "mode": meta["mode"],
               "frame": meta["frame"], "r": r, "r_gt": rg, "n_px": n, "mask_frac": meta["mask_frac"],
               "s": (meta["median_disp_px"] or 0) / fcal if meta["mode"] == "stereo" else float("nan")}
        if rba_dir is not None and meta["mode"] != "mono":
            zr = os.path.join(rba_dir, seq_key(sd) + ".npz")
            row.update(rule_record(dict(np.load(zr, allow_pickle=True)) if os.path.exists(zr) else None))
        rows.append(row)
    return rows


def summ(rows, key, n_boot=2000):
    """Median relief ratio to the GT and its scene-cluster interval, for rows of one mode (key: 'r' or 'r_final')."""
    from a6_common import boot_ci
    if not rows:
        return {"n": 0}
    grp = [r["scene"] for r in rows]
    ratio = np.array([r[key] / max(r["r_gt"], 1e-9) for r in rows])
    excess = np.array([r[key] - r["r_gt"] for r in rows])
    med = lambda v: float(np.median(v))
    return {"n": len(rows), "n_scenes": len(set(grp)), "relief_median": med([r[key] for r in rows]), "gt_median": med([r["r_gt"] for r in rows]),
            "ratio_median": med(ratio), "ratio_median_ci": boot_ci(ratio, grp, stat=np.median, n_boot=n_boot),
            "excess_median": med(excess), "excess_median_ci": boot_ci(excess, grp, stat=np.median, n_boot=n_boot),
            "within_1.5x_gt": float(np.mean(ratio <= 1.5)), "above_3x_gt": float(np.mean(ratio > 3.0)),
            "p_r_above_0.01": float(np.mean([r[key] > 0.01 for r in rows])), "p_r_above_0.02": float(np.mean([r[key] > 0.02 for r in rows]))}


def evaluate(a):
    from a6_common import seq_key
    lists = {m: [l.strip() for l in open(os.path.join(a.out, f"list_{m}.txt")) if l.strip()] for m in ("mono", "stereo", "multi")}
    res = {"n_listed": {m: len(v) for m, v in lists.items()}, "modes": {}}
    allrows = {}
    for mode in ("mono", "stereo", "multi"):
        run = a.run_multi if (mode == "multi" and a.run_multi) else a.run
        base = os.path.join(run, "base", "vggt"); rba = os.path.join(run, "rba_raw", "vggt"); fin = os.path.join(run, "final", "vggt")
        rb = rows_of(base, rba, lists[mode])
        rf = {r["name"]: r for r in rows_of(fin, None, lists[mode])}
        for r in rb:                                       # relief after the frozen rule, from the rba_apply output
            r["r_final"] = rf[r["name"]]["r"] if r["name"] in rf else float("nan")
        allrows[mode] = rb
        sets = {"all": rb}
        for cat in sorted({r["cat"] for r in rb}):
            sets[cat] = [r for r in rb if r["cat"] == cat]
        res["modes"][mode] = {}
        for nm, rr in sets.items():
            d = {"base": summ(rr, "r")}
            if mode != "mono":
                d["final"] = summ([r for r in rr if r["r_final"] == r["r_final"]], "r_final")
                sw = np.array([bool(r["switch"]) for r in rr], float)
                d["switch"] = float(sw.mean()) if len(sw) else float("nan")
                d["n_switch"] = int(sw.sum())
                d["outcomes"] = {o: int(sum(1 for r in rr if r["outcome"] == o)) for o in sorted({r["outcome"] for r in rr})}
                # mask coverage of the crop: the whole-crop rule is expected to fire only when the flat surface fills the crop
                bins = [(0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]
                d["switch_by_mask_frac"] = {f"{lo:g}-{min(hi, 1):g}": {"n": int(sum(1 for r in rr if lo <= r["mask_frac"] < hi)),
                                            "switch": float(np.mean([r["switch"] for r in rr if lo <= r["mask_frac"] < hi])) if any(lo <= r["mask_frac"] < hi for r in rr) else None}
                                            for lo, hi in bins}
            res["modes"][mode][nm] = d
    # pilot comparison: frame_0000 of each scene, mono vs stereo pairs (the 82 pairs of the G2.d illusion set)
    f0 = [r for r in allrows["stereo"] if r["frame"] == "frame_0000"]
    res["frame0_stereo"] = {"base": summ(f0, "r"), "final": summ([r for r in f0 if r["r_final"] == r["r_final"]], "r_final"),
                            "switch": float(np.mean([r["switch"] for r in f0])) if f0 else None, "n": len(f0)}
    # mono vs stereo on the same frames (P stereo flatter than mono)
    mono = {r["name"]: r for r in allrows["mono"]}
    pairs = [(mono[r["name"]]["r"], r["r"], r["r_final"]) for r in allrows["stereo"] if r["name"] in mono]
    if pairs:
        res["stereo_vs_mono"] = {"n": len(pairs), "p_stereo_flatter_base": float(np.mean([p[1] < p[0] for p in pairs])),
                                 "p_stereo_flatter_final": float(np.mean([p[2] < p[0] for p in pairs if p[2] == p[2]]))}
    json.dump({"summary": res, "rows": allrows}, open(a.json, "w"), indent=1, default=float)
    for mode, d in res["modes"].items():
        for nm in ("all",) + tuple(k for k in d if k != "all"):
            x = d[nm]; b = x["base"]
            if not b["n"]:
                continue
            line = f"{mode:7s} {nm:14s} n={b['n']:4d}/{b['n_scenes']:3d} sc  relief base {b['relief_median']:.4f} GT {b['gt_median']:.4f} ratio {b['ratio_median']:.2f} [{b['ratio_median_ci'][0]:.2f},{b['ratio_median_ci'][1]:.2f}]"
            if "final" in x and x["final"]["n"]:
                f = x["final"]
                line += f" | RBA relief {f['relief_median']:.4f} ratio {f['ratio_median']:.2f} [{f['ratio_median_ci'][0]:.2f},{f['ratio_median_ci'][1]:.2f}] switch {x['switch']:.2f} ({x['n_switch']}) {x['outcomes']}"
            print(line)
    print("frame0 stereo (pilot 82):", json.dumps(res["frame0_stereo"], default=float)[:600])
    print("stereo vs mono:", res.get("stereo_vs_mono"))
    print("saved", a.json)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--root", required=True); b.add_argument("--out", required=True)
    b.add_argument("--size", type=int, default=1024)
    e = sub.add_parser("eval"); e.add_argument("--out", required=True); e.add_argument("--run", required=True); e.add_argument("--run_multi", default=None, help="output root of the multi-view run, when separate")
    e.add_argument("--json", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        os.makedirs(a.out, exist_ok=True)
        build(a.root, a.out, a.size)
    else:
        evaluate(a)
