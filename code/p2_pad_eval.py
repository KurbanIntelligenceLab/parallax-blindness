"""P2 (Idea 3) evaluation of p2_pad.py outputs on the OOD twins: per setting, frame-0 P(3D) (q > 0.5, harness q =
relief / GT scene relief, central mask) for prints and scenes, scene depth accuracy (AbsRel, delta < 1.25, median
scale, frame 0 vs its own GT), and the predicted baseline (mean |t_0k| / median frame-0 depth) against the GT
(|t_0k| / z_med). Groups: s >= 0.04 (the idea's go set) and by s."""
import argparse, json, os, sys
import numpy as np
from refine_mc import quat_to_R
from f8_eval import relief_q, depth_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--list", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for l in open(a.list):
        sd = l.strip().rstrip("/")
        f = os.path.join(a.dir, sd.replace("/", "__")[-180:] + ".npz")
        if not sd or not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True); p = sd.split("/"); cls, s = p[-3], float(p[-2][1:])
        m = json.load(open(os.path.join(sd, "meta.json")))
        gto = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float64)
        gts = np.load(os.path.join(sd.replace("/print/", "/scene/"), "gt_depth.npz"))["depth"][0].astype(np.float64)
        bg = np.mean([np.linalg.norm(m["cams"][k]["t_cw"]) for k in range(1, len(m["cams"]))]) / m["z_med"]
        for j, name in enumerate(z["settings"]):
            D = z["depth0"][j].astype(np.float64)
            q = relief_q(D, gts, 1e-9)[2]
            dm = depth_metrics(D[None], gto[None], (gto > 1e-4)[None])
            Rm = [quat_to_R(qq) for qq in z["cam_quats"][j].astype(np.float64)]
            t = z["cam_trans"][j]
            b = np.mean([np.linalg.norm(Rm[k].T @ (t[0] - t[k])) for k in range(1, len(Rm))]) / np.median(D[D > 0])
            rows.append({"seq": sd, "cls": cls, "s": s, "set": str(name), "q": q, "absrel": dm["absrel_all"],
                         "d125": dm["d125_all"], "b": b, "bgt": bg})
    sets = list(dict.fromkeys(r["set"] for r in rows))
    def grp(sel, title):
        print(f"\n{title}")
        print(f"  {'setting':10s} {'print P3D':>9s} {'scene P3D':>9s} {'scene AbsRel':>12s} {'scene d125':>10s} {'print b/bGT':>11s} {'scene b/bGT':>11s}")
        for st in sets:
            R = [r for r in rows if r["set"] == st and sel(r)]
            P = [r for r in R if r["cls"] == "print"]; S = [r for r in R if r["cls"] == "scene"]
            p3 = lambda X: np.mean([r["q"] > 0.5 for r in X if np.isfinite(r["q"])])
            br = lambda X: np.median([r["b"] / r["bgt"] for r in X if r["bgt"] > 0])
            print(f"  {st:10s} {p3(P):9.3f} {p3(S):9.3f} {np.mean([r['absrel'] for r in S]):12.4f} "
                  f"{np.mean([r['d125'] for r in S]):10.3f} {br(P):11.3f} {br(S):11.3f}   (n {len(P)}/{len(S)})")
    grp(lambda r: r["s"] >= 0.04, "s >= 0.04")
    for s in sorted({r["s"] for r in rows if r["s"] > 0}):
        grp(lambda r, s=s: r["s"] == s, f"s = {s}")
    if a.out:
        json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
