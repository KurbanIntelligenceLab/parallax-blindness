"""P6 (CPU): item lists for soft quality weighting (mixed clean / degraded input sets), in the P2b item format.

RealX3D (data_4, quarter resolution 1752x1168): train/ = degraded (LQ) frames, val/ = their clean counterparts at
identical poses (checked: p6_degr_stats.py; the degradation is near-uniform within a sequence, PSNR std 0.1-1.4 dB, so
frame weighting needs mixed sets). Per scene, `draws` sets of N = 10 of the paired frames (seeded by scene and draw,
shared by all conditions); a seeded permutation of the 10 positions fixes which frames are degraded first, so the item
with k degraded frames contains the k-1 item's degraded frames (k in --ks; k = 0 is the shared clean item).
GT: transforms_*.json c2w (Blender / OpenGL axes) -> OpenCV w2c; K from fl_x, fl_y, cx, cy.
Split by scene: dev = Chocolate, GearWorks, MilkCookie; test = the rest.

Synthetic mixes on the P2b suites (p6_degrade.py: blur | dark): CO3D fast10 (2 sequences per category), 7-Scenes rand10,
ETH3D rand10. All 10 frames are resized to long side 1024 (INTER_AREA, the loader's own size) and written as PNG, k = 3
of them degraded (seeded by item id). The clean item uses the same resized frames. GT K is rescaled where present.
Split: dev = ETH3D + even CO3D categories (as P4); test = 7-Scenes + odd CO3D categories.

Each item adds: deg [S] (0/1), deg_kind, cond, k, split, and dparams (synthetic).
Usage: p6_items.py --rx $S/p6/realx3d/x --p2b $S/p2b/items --syn_dir $S/p6/synth --out $S/p6/items
"""
import argparse, json, os
import numpy as np
import cv2

import p6_degrade as D

RX_DEV = {"Chocolate", "GearWorks", "MilkCookie"}
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])


def rx_scene(sdir):
    tr = json.load(open(os.path.join(sdir, "transforms_train.json")))
    va = json.load(open(os.path.join(sdir, "transforms_val.json")))
    K = np.array([[tr["fl_x"], 0, tr["cx"]], [0, tr["fl_y"], tr["cy"]], [0, 0, 1.0]])
    frames = []
    for x, y in zip(tr["frames"], va["frames"]):
        assert np.allclose(x["transform_matrix"], y["transform_matrix"])
        c2w = np.array(x["transform_matrix"], np.float64) @ GL2CV
        frames.append({"lq": os.path.join(sdir, x["file_path"]), "gt": os.path.join(sdir, y["file_path"]),
                       "w2c": np.linalg.inv(c2w)[:3].tolist(), "name": os.path.basename(x["file_path"])})
    return frames, K, [int(tr["h"]), int(tr["w"])]


def build_rx(root, ks, draws, N=10, seed=0):
    conds = sorted(os.listdir(root))
    scenes = sorted({s for c in conds for s in os.listdir(os.path.join(root, c))})
    items = {}
    for si, sc in enumerate(scenes):
        have = [c for c in conds if os.path.isdir(os.path.join(root, c, sc))]
        ref, K, hw = rx_scene(os.path.join(root, have[0], sc))
        for dr in range(draws):
            rng = np.random.default_rng([seed, si, dr])
            ids = sorted(int(i) for i in rng.choice(len(ref), N, replace=False))
            perm = [int(i) for i in rng.permutation(N)]
            split = "dev" if sc in RX_DEV else "test"
            base = {"bench": "realx3d", "setting": f"n{N}", "group": sc, "seq": sc, "frames": ids, "gt_K": [K.tolist()] * N,
                    "gt_hw": hw, "depth": None, "split": split, "draw": dr, "perm": perm}
            items.setdefault("rx_clean", []).append(dict(base, id=f"rx_clean_{sc}_d{dr}_k0", cond="clean", k=0,
                                                       paths=[ref[i]["gt"] for i in ids], deg=[0] * N,
                                                       gt_w2c=[ref[i]["w2c"] for i in ids]))
            for c in have:
                fr, _, _ = rx_scene(os.path.join(root, c, sc))
                assert [f["name"] for f in fr] == [f["name"] for f in ref]
                for k in ks:
                    if k == 0:
                        continue
                    dset = set(perm[:k])
                    items.setdefault(f"rx_{c}", []).append(dict(
                        base, id=f"rx_{c}_{sc}_d{dr}_k{k}", cond=c, k=k, deg=[int(p in dset) for p in range(N)],
                        paths=[fr[i]["lq"] if p in dset else fr[i]["gt"] for p, i in enumerate(ids)],
                        gt_w2c=[fr[i]["w2c"] for i in ids]))
    return items


def syn_split(it, cats):
    if it["bench"] == "eth3d":
        return "dev"
    if it["bench"] == "7s":
        return "test"
    return "dev" if cats.index(it["group"]) % 2 == 0 else "test"


def build_syn(p2b, syn_dir, k=3, seed=0, write=True):
    src = []
    co = json.load(open(os.path.join(p2b, "co3d_fast10.json")))
    seen = {}
    for it in co:
        if seen.get(it["group"], 0) < 2:
            src.append(it); seen[it["group"]] = seen.get(it["group"], 0) + 1
    src += json.load(open(os.path.join(p2b, "7s_rand10.json"))) + json.load(open(os.path.join(p2b, "eth3d_rand10.json")))
    cats = sorted({it["group"] for it in co})
    items = {}
    for n, it in enumerate(src):
        S = len(it["paths"])
        cdir = os.path.join(syn_dir, "clean", it["id"]); os.makedirs(cdir, exist_ok=True)
        imgs, scale = [], None
        for p, path in enumerate(it["paths"]):
            im = cv2.imread(path, cv2.IMREAD_COLOR)
            r = D.resize_long(im)
            scale = r.shape[1] / im.shape[1]
            imgs.append(r)
            if write:
                cv2.imwrite(os.path.join(cdir, f"{p:02d}.png"), r)
        cp = [os.path.join(cdir, f"{p:02d}.png") for p in range(S)]
        base = {kk: it[kk] for kk in ("bench", "setting", "group", "seq", "frames", "gt_w2c", "gt_hw", "depth")}
        base["src_id"] = it["id"]; base["split"] = syn_split(it, cats)
        base["gt_K"] = None if it["gt_K"] is None else it["gt_K"]   # K stays on the GT grid (depth eval uses it as in P2b)
        items.setdefault("syn_clean", []).append(dict(base, id=f"syn_clean_{it['id']}", cond="clean", k=0, deg=[0] * S,
                                                      paths=cp, resize=scale))
        for kind in ("blur", "dark"):
            rng = np.random.default_rng([seed, ("blur", "dark").index(kind), n])
            dset = sorted(int(i) for i in rng.choice(S, k, replace=False))
            ddir = os.path.join(syn_dir, kind, it["id"]); os.makedirs(ddir, exist_ok=True)
            paths, dpar = [], []
            for p in range(S):
                if p in dset:
                    pr = D.draw_params(kind, rng)
                    if write:
                        cv2.imwrite(os.path.join(ddir, f"{p:02d}.png"), D.apply(imgs[p], kind, pr, rng))
                    paths.append(os.path.join(ddir, f"{p:02d}.png")); dpar.append(pr)
                else:
                    paths.append(cp[p]); dpar.append(None)
            items.setdefault(f"syn_{kind}", []).append(dict(base, id=f"syn_{kind}_k{k}_{it['id']}", cond=kind, k=k,
                                                            deg=[int(p in dset) for p in range(S)], paths=paths,
                                                            dparams=dpar, resize=scale))
        if n % 20 == 0:
            print(f"  syn {n}/{len(src)} {it['id']}", flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rx", required=True)
    ap.add_argument("--p2b", required=True)
    ap.add_argument("--syn_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="0,1,3,5,10")
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--no_syn", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sets = build_rx(a.rx, [int(x) for x in a.ks.split(",")], a.draws)
    if not a.no_syn:
        sets.update(build_syn(a.p2b, a.syn_dir))
    for name, its in sets.items():
        json.dump(its, open(os.path.join(a.out, f"{name}.json"), "w"))
        print(f"{name:20s} {len(its):4d} items  dev {sum(i['split'] == 'dev' for i in its)}  "
              f"frames/item {np.mean([len(i['paths']) for i in its]):.1f}  deg/item {np.mean([sum(i['deg']) for i in its]):.2f}")


if __name__ == "__main__":
    main()
