"""P2b: score ANY per-pixel trust map (e.g. Pilot 2's counterfactual "measured vs guessed" map A, Idea 4) against GT
depth, alone and combined with the model's confidence. CPU only. Entry point for other pilots.

Input: one npz per item in --maps (file <item id>.npz, or <maps>/<model>/<item id>.npz with --model), holding
  u      [S,H,W]  the map, higher = less trusted (--u_key; --negate if higher = more trusted)
  depth  [S,H,W]  the model's depth on the same grid (--depth_key; z, any scale: one median scale per frame)
  conf   [S,H,W]  optional, the model's confidence, higher = more confident (--conf_key) -> 'conf' and 'comb' rows
  box    [S,4]    optional, content box (x1, y1, x2, y2) of the image inside the map grid (p2b_infer's square padding);
                  absent = the map grid covers the whole image (P1 / P2 518 x 518 windows)
  E [S,3,4] (w2c), K [S,3,3] on the map grid: optional, enable the point-cloud rows (--recon)
p2b_infer.py outputs already have this layout (u_key = u_var / raft_ld / ..., conf, depth, box, E, K).
Items: p2b_items.py JSON lists with GT depth (7s, eth3d, win = TUM / ETH3D real-scene windows).

Per frame (GT-valid pixels on the GT grid; map sampled nearest, depth bilinear): AbsRel after one median scale;
signals u, conf (= -confidence), comb (= mean of the within-frame ranks of u and of -confidence, NaN u = least trusted),
random; metrics AUROC (bad = AbsRel > 0.1), AUSE (sparsification vs oracle over removal fractions 0..0.95),
AbsRel and delta<1.25 of the kept pixels at keep = 0.9 / 0.7 / 0.5, and AUROC for "not triangulable" (GT: the largest
triangulation angle of the pixel to any other frame where it is visible, < 1 deg; NaN-free pixels only).
--recon: Acc / Comp (m) of the depth-unprojected cloud (model K, E) at the same kept fractions (Umeyama on kept pixels);
'comb' there = rank average over the whole item (per-frame ranks could not drop a badly registered frame).
Summary per bench_setting (windows also per s): frame means; AUSE gain of comb over conf = 1 - AUSE_comb / AUSE_conf
with a 95 % bootstrap CI over scenes (group); Idea-4 go rule: gain >= 0.15.
Usage: p2b_score.py --items F.json ... --maps DIR [--model vggt] --u_key u [--conf_key conf] --name A --out F.json
       [--recon] [--shard k/n]   (sharded runs write F.json.rows<k>; then p2b_score.py --merge --out F.json)
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np
import p2b_geom as G
from p2b_eval import load_gt, grid_map, samp_bil, samp_nn, absrel_frame, auroc, sparsification, FRACS, boot_groups, \
    recon_metrics

KEEP = (0.9, 0.7, 0.5)
TRI_DEG = 1.0


def map_coords(npz, s, Hg, Wg, Hm, Wm):
    if "box" in npz:
        return grid_map(npz["box"][s], Hg, Wg)
    v, u = np.mgrid[0:Hg, 0:Wg].astype(np.float64)
    return (u + 0.5) * Wm / Wg - 0.5, (v + 0.5) * Hm / Hg - 0.5


def tri_angle(Dg, Kg, Eg, s, occ_tol=0.05):
    """Largest GT triangulation angle (deg) of every GT pixel of frame s to the other frames where it is visible."""
    H, W = Dg[s].shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    m = Dg[s] > 0
    Xw = G.cam_to_world(np.stack([u[m], v[m], np.ones(m.sum())], -1) @ np.linalg.inv(Kg[s]).T * Dg[s][m][:, None], Eg[s])
    cs = -Eg[s][:3, :3].T @ Eg[s][:3, 3]
    best = np.zeros(m.sum())
    for k in range(len(Dg)):
        if k == s:
            continue
        p, z = G.project(G.world_to_cam(Xw, Eg[k]), Kg[k])
        ins = (z > 1e-6) & (p[:, 0] >= 0) & (p[:, 0] <= W - 1) & (p[:, 1] >= 0) & (p[:, 1] <= H - 1)
        pi = np.round(p[ins]).astype(int)
        dk = Dg[k][pi[:, 1], pi[:, 0]]
        ok = (dk <= 0) | (np.abs(dk - z[ins]) < occ_tol * z[ins])            # no GT there: cannot test occlusion
        idx = np.nonzero(ins)[0][ok]
        ck = -Eg[k][:3, :3].T @ Eg[k][:3, 3]
        a, b = Xw[idx] - cs, Xw[idx] - ck
        ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), -1, 1)))
        best[idx] = np.maximum(best[idx], ang)
    out = np.full((H, W), np.nan); out[m] = best
    return out


def ranks(x):
    x = np.where(np.isnan(x), np.inf, x)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(len(x))
    return r / max(len(x) - 1, 1)


def kept_stats(err, d125ok, u):
    o = np.argsort(np.where(np.isnan(u), np.inf, u), kind="mergesort")         # most trusted first
    out = {}
    for f in KEEP:
        k = o[:int(round(f * len(o)))]
        out[f"absrel@{f}"] = float(err[k].mean()); out[f"d125@{f}"] = float(d125ok[k].mean())
    return out


def score_item(it, z, a):
    Dg, Kg, Eg = load_gt(it)
    S, Hg, Wg = Dg.shape
    U = z[a.u_key].astype(np.float32) * (-1 if a.negate else 1)
    D = z[a.depth_key].astype(np.float64)
    C = z[a.conf_key].astype(np.float32) if a.conf_key and a.conf_key in z else None
    Hm, Wm = U.shape[1:]
    rows = []
    recon_U = defaultdict(list); GP, PP, OK = [], [], []
    for s in range(S):
        x, y = map_coords(z, s, Hg, Wg, Hm, Wm)
        pd_ = samp_bil(D[s], x, y)
        m = (Dg[s] > 0) & (pd_ > 0)
        if m.sum() < 100:
            continue
        err_map, sc = absrel_frame(pd_, Dg[s], m)
        e = err_map[m]
        r_ = np.maximum(sc * pd_[m] / Dg[s][m], Dg[s][m] / (sc * pd_[m]))
        d125 = r_ < 1.25
        orc = sparsification(e, e)
        tri = tri_angle(Dg, Kg, Eg, s)[m]
        sig = {"u": samp_nn(U[s], x, y)[m], "random": np.random.default_rng(s).random(m.sum())}
        if C is not None:
            sig["conf"] = -samp_nn(C[s], x, y)[m]
            sig["comb"] = 0.5 * (ranks(sig["u"]) + ranks(sig["conf"]))
        r = {"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"], "s": it.get("s"),
             "frame": s, "absrel": float(e.mean()), "n": int(m.sum()), "tri_share": float(np.mean(tri < TRI_DEG))}
        for k, u in sig.items():
            c = sparsification(e, u)
            r[f"{k}:auroc10"] = auroc(u, e > 0.1)
            r[f"{k}:ause"] = float(np.nanmean(c - orc))
            r[f"{k}:tri_auroc"] = auroc(u, tri < TRI_DEG)
            r[f"{k}:nan_share"] = float(np.isnan(u).mean())
            r.update({f"{k}:{q}": v for q, v in kept_stats(e, d125, u).items()})
        rows.append(r)
        if a.recon and "E" in z and "K" in z:
            v, u_ = np.mgrid[0:Hg, 0:Wg]
            GP.append(G.cam_to_world(np.stack([u_[m], v[m], np.ones(m.sum())], -1) @ np.linalg.inv(Kg[s]).T
                                     * Dg[s][m][:, None], Eg[s]))
            Xc = np.stack([x[m], y[m], np.ones(m.sum())], -1) @ np.linalg.inv(z["K"][s]).T * pd_[m][:, None]
            PP.append(G.cam_to_world(Xc, z["E"][s]))
            for k, u in sig.items():
                recon_U[k].append(u)
    rrows = []
    if a.recon and GP:
        GP, PP = np.concatenate(GP), np.concatenate(PP)
        ok = np.isfinite(PP).all(1)
        acc, comp, _, _ = recon_metrics(PP, GP, ok)
        rrows.append({"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"],
                      "signal": "all", "keep": 1.0, "acc": acc, "comp": comp})
        RU = {k: np.concatenate(v) for k, v in recon_U.items()}
        if "comb" in RU:                                  # the cloud ranks pixels across frames: combine global ranks
            RU["comb"] = 0.5 * (ranks(RU["u"]) + ranks(RU["conf"]))
        for k, uu in RU.items():
            o = np.argsort(np.where(np.isnan(uu), np.inf, uu), kind="mergesort")
            for f in KEEP:
                keep = np.zeros(len(uu), bool); keep[o[:int(f * len(uu))]] = True
                acc, comp, _, _ = recon_metrics(PP, GP, keep & ok)
                rrows.append({"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"],
                              "signal": k, "keep": f, "acc": acc, "comp": comp})
    return rows, rrows


def summarize(rows, rrows, name):
    out = {"name": name}
    by = defaultdict(list)
    for r in rows:
        by[f"{r['bench']}_{r['setting']}"].append(r)
        if r["bench"] == "win" and r.get("s") is not None:
            by[f"{r['bench']}_{r['setting']}_s{r['s']}"].append(r)
    for key, rr in sorted(by.items()):
        o = {"n_frames": len(rr), "n_items": len({r["id"] for r in rr}), "absrel": float(np.mean([r["absrel"] for r in rr])),
             "tri_share": float(np.mean([r["tri_share"] for r in rr]))}
        for k in sorted({k for r in rr for k in r if ":" in k}):
            o[k] = float(np.nanmean([r.get(k, np.nan) for r in rr]))
        if "conf:ause" in rr[0]:
            # gain of comb (and of u) over conf in AUSE: scene-level means, bootstrap over scenes
            groups = sorted({r["group"] for r in rr})
            gm = {g: [np.mean([r[q] for r in rr if r["group"] == g]) for q in ("conf:ause", "comb:ause", "u:ause")]
                  for g in groups}
            M = np.array([gm[g] for g in groups])
            rng = np.random.default_rng(0)
            for j, nm in ((1, "comb"), (2, "u")):
                pt = 1 - M[:, j].mean() / M[:, 0].mean()
                bs = []
                for _ in range(2000):
                    ii = rng.integers(0, len(groups), len(groups))
                    bs.append(1 - M[ii, j].mean() / M[ii, 0].mean())
                o[f"ause_gain_{nm}_vs_conf"] = [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[key] = o
    rb = defaultdict(list)
    for r in rrows:
        rb[(f"{r['bench']}_{r['setting']}", r["signal"], r["keep"])].append(r)
    out["recon"] = {f"{k[0]}|{k[1]}|{k[2]}": {"n": len(v), "acc": boot_groups([r["acc"] for r in v], [r["group"] for r in v]),
                                              "comp": boot_groups([r["comp"] for r in v], [r["group"] for r in v])}
                    for k, v in sorted(rb.items())}
    return out


def print_summary(out):
    for key, o in out.items():
        if key in ("name", "recon"):
            continue
        print(f"\n[{out['name']}] {key}: items {o['n_items']} frames {o['n_frames']} AbsRel {o['absrel']:.4f} "
              f"non-triangulable share {o['tri_share']:.2f}")
        for s in ("random", "conf", "u", "comb"):
            if f"{s}:ause" not in o:
                continue
            print(f"  {s:7s} AUROC10 {o[s + ':auroc10']:.3f} AUSE {o[s + ':ause']:.4f} tri-AUROC {o[s + ':tri_auroc']:.3f} "
                  + " ".join(f"AbsRel@{f} {o[f'{s}:absrel@{f}']:.4f}" for f in KEEP) + f" nan {o[s + ':nan_share']:.2f}")
        for nm in ("comb", "u"):
            if f"ause_gain_{nm}_vs_conf" in o:
                g = o[f"ause_gain_{nm}_vs_conf"]
                print(f"  AUSE gain {nm} vs conf: {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]")
    for k, o in out.get("recon", {}).items():
        print(f"  recon {k:40s} n={o['n']:3d} Acc {o['acc'][0]:.4f} Comp {o['comp'][0]:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="*", default=[]); ap.add_argument("--maps")
    ap.add_argument("--model", default=""); ap.add_argument("--u_key", default="u")
    ap.add_argument("--depth_key", default="depth"); ap.add_argument("--conf_key", default="conf")
    ap.add_argument("--negate", action="store_true"); ap.add_argument("--name", default="map")
    ap.add_argument("--recon", action="store_true"); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        parts = [json.load(open(f)) for f in sorted(glob.glob(f"{a.out}.rows*"))]
        rows = [r for p in parts for r in p["rows"]]; rrows = [r for p in parts for r in p["recon"]]
        name = parts[0]["name"]
    else:
        items = [it for f in a.items for it in json.load(open(f)) if it.get("depth") is not None]
        k_, n_ = map(int, a.shard.split("/"))
        items = items[k_::n_]
        rows, rrows, name = [], [], a.name
        d = os.path.join(a.maps, a.model) if a.model else a.maps
        for it in items:
            p = os.path.join(d, it["id"] + ".npz")
            if not os.path.exists(p):
                continue
            r1, r2 = score_item(it, np.load(p, allow_pickle=True), a)
            rows += r1; rrows += r2
        print(f"[p2b_score] scored {len({r['id'] for r in rows})} items, {len(rows)} frames", flush=True)
        if n_ > 1:
            json.dump({"name": name, "rows": rows, "recon": rrows}, open(f"{a.out}.rows{k_}", "w")); return
    json.dump({"name": name, "rows": rows, "recon": rrows}, open(a.out.replace(".json", "_rows.json"), "w"))
    out = summarize(rows, rrows, name)
    json.dump(out, open(a.out, "w"), indent=1)
    print_summary(out)


if __name__ == "__main__":
    main()
