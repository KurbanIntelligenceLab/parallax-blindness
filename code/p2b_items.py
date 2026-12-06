"""P2b: item lists of the Method-2 evaluation harness (CPU, run once on the cluster).

An item = one multi-view input set with GT: image paths, GT world-to-camera extrinsics, and (where the benchmark has it)
GT depth with GT intrinsics on its own grid. Output: one JSON list per (benchmark, setting) in --out.

Benchmarks and settings (frame choices follow the cited protocols; seeds fixed):
  co3d   fast10   VGGT CO3Dv2 fast-eval subset (eval_nonreg / fetch_co3d_subset.py: 399 sequences x 10 frames, seed 0); pose only.
  7s     rand10   7-Scenes test sequences (18), 3 draws of 10 random frames each (VGGT-Omega pose protocol: 10 random frames).
         kf40     every 40th frame of each test sequence (pi3 "dense" mv_recon protocol, stride 40: 13-25 frames).
         short10  3 windows of 10 consecutive frames at stride 5 per sequence (low parallax; not a published protocol,
                  our stratification for the measured-vs-guessed question).
  eth3d  kf5      every 5th image of each of the 13 high-res training scenes (pi3 mv_recon seq-id map; eval_nonreg).
         rand10   3 draws of 10 random images per scene (VGGT paper Sec. 4.3; same rng as eval_nonreg.eth3d_frames).
7-Scenes GT: depth PNG (mm, 65535 = invalid), not registered to colour, used as if it were (Spann3R / CUT3R / pi3 do the
same); K = 525 px, principal point at the image centre (319.5, 239.5); camera-to-world pose files.
  win    <name> real-scene windows in the stimulus layout (P1 / P2: NN.png at 518 x 518, gt_depth.npz, meta.json with K
                and cams relative to frame 0), from a list of sequence directories (--win LIST:NAME, repeatable). Item id =
                the P1 / P2 file key (sequence path with "/" -> "__", last 180 characters), so their per-sequence npz match.
                group = src_scene. Print twins are skipped unless --keep_print.
Usage: p2b_items.py --out DIR [--win LIST:NAME ...] [--only_win]
"""
import argparse, glob, json, os
import numpy as np

R = "<project_root>"
S = "<scratch_root>"
SEVEN = f"{S}/data/7scenes"
ETH = f"{R}/data/eth3d"
CO3D = f"{R}/data/co3d_subset/subset.json"
ETH3D_SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes",
                "playground", "relief", "relief_2", "terrace", "terrains"]
K7 = [[525.0, 0, 319.5], [0, 525.0, 239.5], [0, 0, 1]]


def seven_seqs():
    out = []
    for sc in sorted(os.listdir(SEVEN)):
        sp = os.path.join(SEVEN, sc, "TestSplit.txt")
        if not os.path.isfile(sp):
            continue
        for l in open(sp):
            l = l.strip()
            if l.startswith("sequence"):
                d = os.path.join(SEVEN, sc, f"seq-{int(l[8:]):02d}")
                if os.path.isdir(d):
                    out.append((sc, d))
    return out


def seven_item(sc, d, ids, setting, tag):
    base = [os.path.join(d, f"frame-{i:06d}") for i in ids]
    w2c = [np.linalg.inv(np.loadtxt(b + ".pose.txt")).tolist() for b in base]
    return {"id": f"7s_{setting}_{sc}_{os.path.basename(d)}_{tag}", "bench": "7s", "setting": setting, "group": sc,
            "seq": f"{sc}/{os.path.basename(d)}", "frames": ids, "paths": [b + ".color.png" for b in base],
            "gt_w2c": w2c, "gt_K": [K7] * len(ids), "gt_hw": [480, 640],
            "depth": {"kind": "7s", "files": [b + ".depth.png" for b in base]}}


def build_7s(seed=0):
    sets = {"rand10": [], "kf40": [], "short10": []}
    for si, (sc, d) in enumerate(seven_seqs()):
        n = len(glob.glob(os.path.join(d, "frame-*.color.png")))
        for dr in range(3):
            rng = np.random.default_rng([seed, dr, si])
            ids = sorted(int(i) for i in rng.choice(n, 10, replace=False))
            ids = [int(i) for i in rng.permutation(ids)]                     # random order: frame 0 = reference
            sets["rand10"].append(seven_item(sc, d, ids, "rand10", f"d{dr}"))
        sets["kf40"].append(seven_item(sc, d, list(range(0, n, 40)), "kf40", "all"))
        span = 9 * 5 + 1
        for w, st in enumerate(np.linspace(0, n - span, 3).astype(int)):
            sets["short10"].append(seven_item(sc, d, [int(st) + 5 * k for k in range(10)], "short10", f"w{w}"))
    return sets


def build_eth3d(seed=0, draws=3):
    sets = {"kf5": [], "rand10": []}
    for si, sc in enumerate(ETH3D_SCENES):
        gp = os.path.join(ETH, sc, "gt_eval518.npz")
        g = np.load(gp)
        names = [str(x) for x in g["names"]]
        n = len(names)
        choices = [("kf5", "all", list(range(0, n, 5)))]
        for dr in range(draws):
            rng = np.random.default_rng([seed, dr, si])                     # eval_nonreg.eth3d_frames
            choices.append(("rand10", f"d{dr}", [int(i) for i in rng.choice(n, min(10, n), replace=False)]))
        for setting, tag, ids in choices:
            sets[setting].append({
                "id": f"eth3d_{setting}_{sc}_{tag}", "bench": "eth3d", "setting": setting, "group": sc, "seq": sc,
                "frames": ids, "paths": [os.path.join(ETH, sc, "images", "custom_undistorted", names[i]) for i in ids],
                "gt_w2c": g["extrinsics_w2c"][ids].tolist(), "gt_K": g["K"][ids].astype(float).tolist(),
                "gt_hw": list(g["depth"].shape[1:]), "depth": {"kind": "eth3d", "npz": gp, "ids": ids}})
    return sets


def build_co3d():
    sub = json.load(open(CO3D))
    items = []
    for r in sub["rows"]:
        E = np.asarray(r["extri_opencv"], np.float64)
        items.append({"id": f"co3d_fast10_{r['category']}_{r['seq']}", "bench": "co3d", "setting": "fast10",
                      "group": r["category"], "seq": f"{r['category']}/{r['seq']}", "frames": r["ids"],
                      "paths": [os.path.join(sub["image_root"], fp) for fp in r["filepaths"]],
                      "gt_w2c": E.tolist(), "gt_K": None, "gt_hw": None, "depth": None})
    return {"fast10": items}


def win_key(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def build_win(list_file, name, keep_print=False):
    items = []
    for sd in (l.strip() for l in open(list_file) if l.strip()):
        m = json.load(open(os.path.join(sd, "meta.json")))
        if m.get("cls") == "print" and not keep_print:
            continue
        n = len(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
        w2c = [np.r_[np.c_[np.array(c["R_cw"]), np.array(c["t_cw"])], [[0, 0, 0, 1]]].tolist() for c in m["cams"][:n]]
        items.append({"id": win_key(sd), "bench": "win", "setting": name, "group": m.get("src_scene", "?"), "seq": sd,
                      "s": m.get("s"), "cls": m.get("cls"), "frames": list(range(n)),
                      "paths": [os.path.join(sd, f"{k:02d}.png") for k in range(n)], "gt_w2c": w2c,
                      "gt_K": [m["K"]] * n, "gt_hw": [518, 518],
                      "depth": {"kind": "win", "npz": os.path.join(sd, "gt_depth.npz"), "ids": list(range(n))}})
    return {name: items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", nargs="*", default=[], help="LIST:NAME of real-scene windows")
    ap.add_argument("--only_win", action="store_true"); ap.add_argument("--keep_print", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for spec in a.win:
        lf, name = spec.rsplit(":", 1)
        for setting, items in build_win(lf, name, a.keep_print).items():
            p = os.path.join(a.out, f"win_{setting}.json")
            json.dump(items, open(p, "w"))
            print("win", setting, len(items), "items ->", p)
    if a.only_win:
        return
    for bench, fn in (("7s", build_7s), ("eth3d", build_eth3d), ("co3d", build_co3d)):
        for setting, items in fn().items():
            p = os.path.join(a.out, f"{bench}_{setting}.json")
            json.dump(items, open(p, "w"))
            print(bench, setting, len(items), "items,", sum(len(i["paths"]) for i in items), "frames ->", p)


if __name__ == "__main__":
    main()
