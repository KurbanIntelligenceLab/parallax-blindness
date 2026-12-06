"""F8b evaluation: the plane twin candidates of the flat output (rba_fullseq.py full --twins) against GT, per switched sequence.

rows     For every candidate (0 = the F8 output: the saved flat fit and its cameras), with the horizon as NaN:
           plane error  frame-0 median relative depth error vs GT after median scaling (finite predicted pixels, GT > 0);
           all frames   delta < 1.25 and AbsRel with one median scale per sequence over all frames (finite pixels), NaN share;
           cameras      per frame, rotation and translation-direction error vs GT (refine_mc.pose_error convention);
           cue inputs   mean rotation angle to the model's relative rotations, total robust cost; and each cue's pick.
         kinds: ood (OOD v2 / ooddev twins: meta.json cameras, gt_depth.npz of every frame), ntex (A6 TUM floors, same layout),
         dvi (3DVI: frame-0 L515 disparity, depth ~ 1 / disparity; stereo rig R = I, t along -x).
dev      cue accuracy on dev prints with >= 2 candidates (the cue picks the candidate with the smallest plane error), the baseline
         (candidate 0), plane / camera error of each cue's output over all switched dev prints, and the pre-registered verdict
         (LOG 24 Oct [F8b][PRE-REG]): works iff accuracy >= 0.75 and >= baseline + 0.10, and the median plane error and the mean
         translation-direction error are not worse than candidate 0's.
test     before (candidate 0) vs after (a frozen cue) per set and class, paired cluster bootstrap (f8_eval.boot_paired).
Usage:  f8b_eval.py rows --kind ood|ntex|dvi --dec_dir D --full_dir F --out rows.jsonl [--tag T] [--shard i --n_shards n]
        f8b_eval.py dev --rows a.jsonl ... --out dev.json
        f8b_eval.py test --rows a.jsonl ... --cue model_rot|cost|both --out test.json
"""
import argparse, glob, json, os
import numpy as np
import rba_fullseq as fsq
from f8_eval import pose_err, boot_paired, meta_cams, item_mean

CUES = ("current", "model_rot", "cost", "both")


def plane_err(pred, gt):
    """Median relative depth error of one frame after median scaling (finite predictions, GT > 0); and the NaN share."""
    m = (gt > 1e-4) & np.isfinite(pred)
    if m.sum() < 100:
        return float("nan"), float(np.mean(~np.isfinite(pred)))
    s = np.median(gt[m]) / np.median(pred[m])
    return float(np.median(np.abs(s * pred[m] - gt[m]) / gt[m])), float(np.mean(~np.isfinite(pred)))


def seq_depth(D, G):
    """delta < 1.25 and AbsRel over all frames with one median scale (finite predictions, GT > 0); the NaN share."""
    m = (G > 1e-4) & np.isfinite(D)
    if m.sum() < 100:
        return float("nan"), float("nan"), float(np.mean(~np.isfinite(D)))
    s = np.median(G[m]) / np.median(D[m])
    p, g = s * D[m], G[m]
    r = np.maximum(p / g, g / p)
    return float(np.mean(r < 1.25)), float(np.mean(np.abs(p - g) / g)), float(np.mean(~np.isfinite(D)))


def gt_of(kind, z, D_shape):
    """(GT depth [V,h,w] or frame 0 only, GT relative cameras [(R, t)] or None, class, s, cluster) of a sequence."""
    import cv2
    sd = str(z["seq_dir"]).rstrip("/")
    meta = json.load(open(os.path.join(sd, "meta.json")))
    if kind in ("ood", "ntex"):
        G = np.load(os.path.join(sd, "gt_depth.npz"))["depth"].astype(np.float32)
        cams = meta_cams(meta)
        rel = [(np.asarray(c["R_cw"], float), np.asarray(c["t_cw"], float)) for c in cams[1:]] if cams else None
        item = os.path.basename(sd)
        if kind == "ood":
            from ood_scenes import ood_scene
            return G, rel, meta.get("cls", "scene"), float(meta["s"]), ood_scene(item.rsplit("_", 1)[0]), item
        return G, rel, "scene", float(meta["s"]), item, item
    g = np.load(os.path.join(sd, "gt.npz"))
    h, w = D_shape[1:]
    disp = cv2.resize(g["disp"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    G = np.where(disp > 0, 1.0 / np.maximum(disp, 1e-9), 0.0).astype(np.float32)[None]
    rel = [(np.eye(3), np.array([-1.0, 0.0, 0.0]))] if meta["mode"] == "stereo" else None
    return G, rel, meta["category"], float("nan"), meta["scene"], os.path.basename(sd)


def rows(a):
    files = sorted(glob.glob(os.path.join(a.full_dir, a.glob)))[a.shard::a.n_shards]
    out = open(a.out, "w"); n = 0
    for fo in files:
        zo = np.load(fo, allow_pickle=True)
        if int(zo.get("rba_fullseq", 0)) != 1:
            continue
        b = os.path.basename(fo)
        z = dict(np.load(os.path.join(a.dec_dir, b), allow_pickle=True))
        tw = json.loads(str(zo["rba_twins"])) if "rba_twins" in zo.files else {"candidates": [fsq.current_candidate(z, zo)]}
        cands = tw["candidates"]
        G, rel_gt, cls, s, cluster, item = gt_of(a.kind, z, z["depth_z"].shape)
        sd = str(z["seq_dir"])
        r = {"tag": a.tag, "file": b, "item": item, "cluster": cluster, "cls": cls, "s": s, "n_cand": len(cands),
             "n_seeds": tw.get("n_seeds"), "set": ("ood" + ("tum" if item.startswith("tum-") else "eth") + ("" if "_rn/" in sd or "_rn__" in b else "_raw"))
             if a.kind == "ood" else a.tag, "cands": []}
        for c in cands:
            D, relc, P = fsq.candidate_output(z, c, "nan")
            e = {"name": c.get("name", ""), "rot_vs_model": float(np.nanmean(c["rot_vs_model"])), "cost_total": float(c["cost_total"]),
                 "fs": float(c["fs"])}
            e["plane_err"], e["nan0"] = plane_err(D[0].astype(np.float64), G[0].astype(np.float64))
            Gs = G if G.shape[0] == D.shape[0] else G[:1]
            e["d125"], e["absrel"], e["nan_all"] = seq_depth(D[:Gs.shape[0]].astype(np.float64), Gs.astype(np.float64))
            if rel_gt is not None:
                pe = [pose_err(R, t, Rg, tg) for (R, t), (Rg, tg) in zip(relc, rel_gt)]
                e["rot"], e["tdir"] = item_mean([p[0] for p in pe]), item_mean([p[1] for p in pe])
            r["cands"].append(e)
        r["picks"] = {cue: fsq.pick_candidate(cands, cue) for cue in CUES}
        pe_ = [e["plane_err"] for e in r["cands"]]
        r["best_plane"] = int(np.nanargmin(pe_)) if np.any(np.isfinite(pe_)) else 0
        if "rot" in r["cands"][0]:
            ce = [e["rot"] + (e["tdir"] if e["tdir"] == e["tdir"] else 0.0) / 10 for e in r["cands"]]
            r["best_cam"] = int(np.nanargmin(ce))
        out.write(json.dumps(r) + "\n"); n += 1
    out.close()
    print(f"[f8b_eval] rows {a.kind} {a.tag} shard {a.shard}/{a.n_shards}: {n} -> {a.out}", flush=True)


def load_rows(paths):
    return [json.loads(l) for p in paths for l in open(p) if l.strip()]


def dev(a):
    R = load_rows(a.rows)
    res = {"n": len(R), "classes": {}}
    for cls in sorted({r["cls"] for r in R}):
        C = [r for r in R if r["cls"] == cls]
        M = [r for r in C if r["n_cand"] >= 2]
        d = {"n": len(C), "n_multi": len(M), "cues": {}}
        for cue in CUES:
            sel = lambda r: r["cands"][r["picks"][cue]]
            e = {"switched_to_alt": int(sum(r["picks"][cue] != 0 for r in C))}
            if M:
                e["acc_plane"] = float(np.mean([r["picks"][cue] == r["best_plane"] for r in M]))
                if "best_cam" in M[0]:
                    e["acc_cam"] = float(np.mean([r["picks"][cue] == r["best_cam"] for r in M]))
            pe = np.array([sel(r)["plane_err"] for r in C], float)
            e["plane_err_median"] = float(np.nanmedian(pe)); e["plane_err_mean"] = float(np.nanmean(pe))
            e["plane_err_below_0.02"] = float(np.nanmean(pe < 0.02))
            if "tdir" in C[0]["cands"][0]:
                e["tdir_mean"] = float(np.nanmean([sel(r)["tdir"] for r in C])); e["rot_mean"] = float(np.nanmean([sel(r)["rot"] for r in C]))
                e["tdir_median"] = float(np.nanmedian([sel(r)["tdir"] for r in C]))
            e["d125_mean"] = float(np.nanmean([sel(r)["d125"] for r in C])); e["nan_all_mean"] = float(np.nanmean([sel(r)["nan_all"] for r in C]))
            d["cues"][cue] = e
        base = d["cues"]["current"]
        for cue in CUES[1:]:
            e = d["cues"][cue]
            e["works"] = bool(M and e.get("acc_plane", 0) >= 0.75 and e["acc_plane"] >= base.get("acc_plane", 0) + 0.10
                              and e["plane_err_median"] <= base["plane_err_median"] and e.get("tdir_mean", 0) <= base.get("tdir_mean", 0))
        res["classes"][cls] = d
    pr = res["classes"].get("print", {}).get("cues", {})
    ok = [c for c in ("model_rot", "both", "cost") if pr.get(c, {}).get("works")]
    res["verdict"] = max(ok, key=lambda c: (pr[c]["acc_plane"], -("model_rot", "both", "cost").index(c))) if ok else None
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


def test(a):
    R = load_rows(a.rows)
    res = {"cue": a.cue, "n": len(R), "sets": {}}
    for st in sorted({r["set"] for r in R}):
        S = [r for r in R if r["set"] == st]
        res["sets"][st] = {}
        for cls in sorted({r["cls"] for r in S}):
            C = [r for r in S if r["cls"] == cls]
            g = [r["cluster"] for r in C]
            b = lambda k: [r["cands"][0].get(k, np.nan) for r in C]
            o = lambda k: [r["cands"][r["picks"][a.cue]].get(k, np.nan) for r in C]
            d = {"n": len(C), "n_multi": int(sum(r["n_cand"] >= 2 for r in C)), "switched_to_alt": int(sum(r["picks"][a.cue] != 0 for r in C)),
                 "acc_plane": float(np.mean([r["picks"][a.cue] == r["best_plane"] for r in C if r["n_cand"] >= 2])) if any(r["n_cand"] >= 2 for r in C) else None,
                 "acc_plane_current": float(np.mean([r["best_plane"] == 0 for r in C if r["n_cand"] >= 2])) if any(r["n_cand"] >= 2 for r in C) else None}
            for k in ("plane_err", "d125", "absrel", "nan_all", "rot", "tdir"):
                if k in C[0]["cands"][0]:
                    d[k] = boot_paired(b(k), o(k), g)
            pe_b, pe_o = np.array(b("plane_err"), float), np.array(o("plane_err"), float)
            d["plane_err_median"] = [float(np.nanmedian(pe_b)), float(np.nanmedian(pe_o))]
            d["plane_err_below_0.02"] = [float(np.nanmean(pe_b < 0.02)), float(np.nanmean(pe_o < 0.02))]
            if "tdir" in C[0]["cands"][0]:
                d["tdir_median"] = [float(np.nanmedian(b("tdir"))), float(np.nanmedian(o("tdir")))]
            res["sets"][st][cls] = d
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rows", "dev", "test"])
    ap.add_argument("--kind", default="ood"); ap.add_argument("--dec_dir"); ap.add_argument("--full_dir"); ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--rows", nargs="*"); ap.add_argument("--cue", default="model_rot")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--glob", default="*.npz", help="rows: file pattern inside --full_dir")
    a = ap.parse_args()
    {"rows": rows, "dev": dev, "test": test}[a.cmd](a)
