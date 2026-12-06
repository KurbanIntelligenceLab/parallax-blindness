"""H4 (YAPILACAKLAR 4.2, AI report H4): camera repair per model. The model's own relative cameras against the frozen pipeline's
output cameras (K1: rba_fullseq full --twins, then the cost cue), both against GT, on the windows the frozen rule flattens.
Cameras only: no depth is compared, so any output grid works (f8b_eval rows compares depth on the 518 grid and stops on 504 / 512).

rows     One row per switched window (rba_fullseq == 1 in --full_dir, file names matching --glob): set (oodtum / oodeth / spp,
         "_raw" for the raw copy, as f8b_eval), class, s, recording, scene cluster (ood_scenes.ood_scene, as f8b_eval).
         Rotation and translation-direction error in degrees (f8_eval.pose_err = refine_mc.pose_error) for each pair 0 -> k, then
         the mean over pairs (f8_eval.item_mean, NaN-aware), for three camera sets:
           b   the model: rba_fullseq.model_rel_cams of the decision-free npz (f8_eval's "b");
           c0  candidate 0, the F8 output (the saved flat fit's cameras);
           o   the candidate the cost cue picks (rba_fullseq.pick_candidate(cands, "cost")), i.e. the K1 / F8b output.
         GT relative cameras: meta.json cams[1:] (R_cw, t_cw), read as f8b_eval.gt_of does. The direction error is NaN when
         the GT translation is zero (s = 0).
summary  Per model tag, set and class: n, mean and median of b and o, the paired difference o - b with a scene-cluster bootstrap
         (f8_eval.boot_paired: 2,000 draws, seed 0, percentile 95 %), the ratio of means b / o; prints over s > 0, scenes split
         into s > 0 and s = 0. With --k2, the same on the subset that K2 also flattens (keys "set|item|s|cls" from
         h13_table1_k2.flat_k2), and the count of switched windows K2 does not flatten.
Usage: h4_cams.py rows --dec_dir D --full_dir F --out rows.jsonl [--glob G] [--shard i --n_shards n]
       h4_cams.py summary --rows TAG=a.jsonl[,b.jsonl] ... --out summary.json [--k2 TAG=k2.json ...]"""
import argparse, glob, json, os
import numpy as np
import rba_fullseq as fsq
from f8_eval import pose_err, boot_paired, meta_cams, item_mean


def rodrigues(c):
    import cv2
    return cv2.Rodrigues(np.asarray(c[:3], np.float64).reshape(3, 1))[0], np.asarray(c[3:], np.float64)


def cam_errs(rel, rel_gt):
    """Mean rotation and direction error over the pairs 0 -> k (item_mean: NaN pairs skipped)."""
    pe = [pose_err(R, t, Rg, tg) for (R, t), (Rg, tg) in zip(rel, rel_gt)]
    return item_mean([p[0] for p in pe]), item_mean([p[1] for p in pe])


def set_of(item, sd, b):
    src = "tum" if item.startswith("tum-") else ("spp" if item.startswith("spp-") else "eth")
    raw = "" if ("_rn/" in sd or "_rn__" in b) else "_raw"
    return ("spp" if src == "spp" else "ood" + src) + raw


def window_row(z, zo, b, meta):
    """The row of one switched window. z: decision-free npz (lazy), zo: rba_fullseq full output, meta: the sequence's meta.json."""
    from ood_scenes import ood_scene
    sd = str(z["seq_dir"]).rstrip("/")
    item = os.path.basename(sd); rec = item.rsplit("_", 1)[0]
    cams = meta_cams(meta)
    rel_gt = [(np.asarray(c["R_cw"], float), np.asarray(c["t_cw"], float)) for c in cams[1:]]
    tw = json.loads(str(zo["rba_twins"])) if "rba_twins" in zo.files else {"candidates": [fsq.current_candidate(z, zo)]}
    cands = tw["candidates"]
    pick = fsq.pick_candidate(cands, "cost")
    r = {"file": b, "item": item, "rec": rec, "cluster": ood_scene(rec), "set": set_of(item, sd, b), "cls": meta.get("cls", "scene"),
         "s": float(meta["s"]), "n_cand": len(cands), "pick": int(pick), "V": int(len(cams))}
    r["rot_b"], r["tdir_b"] = cam_errs(fsq.model_rel_cams(z), rel_gt)
    for tag, c in (("c0", cands[0]), ("o", cands[pick])):
        r[f"rot_{tag}"], r[f"tdir_{tag}"] = cam_errs([rodrigues(x) for x in c["cams"]], rel_gt)
    return r


def rows(a):
    files = sorted(glob.glob(os.path.join(a.full_dir, a.glob)))[a.shard::a.n_shards]
    out = open(a.out, "w"); n = 0
    for fo in files:
        zo = np.load(fo, allow_pickle=True)
        if int(zo.get("rba_fullseq", 0)) != 1:
            continue
        b = os.path.basename(fo)
        z = np.load(os.path.join(a.dec_dir, b), allow_pickle=True)          # lazy: only the camera members are read
        meta = json.load(open(os.path.join(str(z["seq_dir"]).rstrip("/"), "meta.json")))
        out.write(json.dumps(window_row(z, zo, b, meta)) + "\n"); n += 1
    out.close()
    print(f"[h4_cams] rows shard {a.shard}/{a.n_shards}: {n} -> {a.out}", flush=True)


def key(r):
    return f"{r['set']}|{r['item']}|{r['s']:.4f}|{r['cls']}"


def block(R):
    """n, before / after means and medians, paired difference with its interval, ratio of means, for rotation and direction."""
    if not R:
        return {"n": 0}
    g = [r["cluster"] for r in R]
    out = {"n": len(R), "n_clusters": len(set(g)), "n_twin_switch": int(sum(r["pick"] != 0 for r in R))}
    for q in ("rot", "tdir"):
        bp = boot_paired([r[f"{q}_b"] for r in R], [r[f"{q}_o"] for r in R], g)
        if bp.get("n"):
            bp["ratio_b_over_o"] = bp["base"] / bp["out"] if bp["out"] > 0 else None
            bp["c0_mean"] = float(np.nanmean([r[f"{q}_c0"] for r in R]))
        out[q] = bp
    return out


def summary(a):
    res = {}
    k2 = {}
    for spec in a.k2 or []:
        tag, f = spec.split("=", 1)
        k2[tag] = set(json.load(open(f)))
    for spec in a.rows:
        tag, fs = spec.split("=", 1)
        R = [json.loads(l) for pat in fs.split(",") for f in sorted(glob.glob(pat)) for l in open(f) if l.strip()]
        res[tag] = {"n_rows": len(R), "sets": {}}
        for st in sorted({r["set"] for r in R}):
            Rs = [r for r in R if r["set"] == st]
            parts = {"print": [r for r in Rs if r["cls"] == "print" and r["s"] > 0],
                     "scene_s>0": [r for r in Rs if r["cls"] == "scene" and r["s"] > 0],
                     "scene_s0": [r for r in Rs if r["cls"] == "scene" and r["s"] == 0],
                     "print_s0": [r for r in Rs if r["cls"] == "print" and r["s"] == 0]}
            d = {nm: block(P) for nm, P in parts.items()}
            if tag in k2:
                d["k2"] = {nm: block([r for r in P if key(r) in k2[tag]]) for nm, P in parts.items()}
                d["k2"]["switched_not_k2"] = int(sum(key(r) not in k2[tag] for r in Rs))
            res[tag]["sets"][st] = d
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[h4_cams] summary -> {a.out}")
    for tag, v in res.items():
        for st, d in v["sets"].items():
            for nm in ("print", "scene_s>0", "scene_s0"):
                x = d[nm]
                if not x["n"]:
                    continue
                f = lambda q, k: (round(x[q][k], 2) if q in x and x[q].get("n") and x[q][k] is not None else None)
                ci = lambda q: ([round(c, 2) for c in x[q]["ci"]] if q in x and x[q].get("n") else None)
                print(f"  {tag} {st} {nm} n {x['n']} ({x['n_clusters']} cl) | rot {f('rot', 'base')} -> {f('rot', 'out')} {ci('rot')}"
                      f" | tdir {f('tdir', 'base')} -> {f('tdir', 'out')} {ci('tdir')} ratio {f('tdir', 'ratio_b_over_o')}"
                      f" | med tdir {f('tdir', 'base_median')} -> {f('tdir', 'out_median')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rows", "summary"])
    ap.add_argument("--dec_dir"); ap.add_argument("--full_dir"); ap.add_argument("--glob", default="*.npz"); ap.add_argument("--out")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--rows", nargs="*"); ap.add_argument("--k2", nargs="*")
    a = ap.parse_args()
    rows(a) if a.mode == "rows" else summary(a)


if __name__ == "__main__":
    main()
