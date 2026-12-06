"""P2 dev exploration: readout variants (single heads, layer means, consensus of top heads), confidence filters, and
how much of the GT parallax (residual to the best homography) each one recovers, by class and s. Dev data only."""
import argparse, glob, json, os
import numpy as np
import cv2
from p2_common import gt_corr, homography_residual, seq_info


def variants(z, layers, top):
    pos = z["pos"].astype(np.float64); mass = z["mass"].astype(np.float64); bwd = z["bwd"]
    L = list(layers); out = {}
    for name in top[:6]:
        l, h = map(int, name.split(":")); i = L.index(l)
        out[name] = (pos[i, h], mass[i, h], bwd[i, h])
    for l in (13, 14):
        i = L.index(l); out[f"mean{l}"] = (pos[i, 16], mass[i, 16], bwd[i, 16])
    for kk in (3, 5, 8):
        idx = [(L.index(int(t.split(":")[0])), int(t.split(":")[1])) for t in top[:kk]]
        P = np.stack([pos[i, h] for i, h in idx])                 # [kk, S-1, P, 2]
        med = np.median(P, 0)
        spread = np.median(np.linalg.norm(P - med, axis=-1), 0)  # agreement of the heads (px)
        out[f"cons{kk}"] = (med, -spread, np.zeros_like(spread, dtype=np.uint8))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True); ap.add_argument("--heads_json", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    H = json.load(open(a.heads_json))
    E = np.array(H["epe_scene"]); layers = H["layers"]
    flat = sorted((E[l, m], f"{layers[l]}:{m}") for l in range(len(layers)) for m in range(16) if np.isfinite(E[l, m]))
    top = [n for _, n in flat[:10]]
    print("top heads", top)
    res = {}
    for f in sorted(glob.glob(os.path.join(a.in_dir, "*.npz"))):
        z = np.load(f, allow_pickle=True); sd = str(z["seq_dir"]); inf = seq_info(sd)
        _, K, xy0, xyk, val = gt_corr(sd)
        V = variants(z, z["layers"].tolist(), top)
        for name, (pos, conf, bwd) in V.items():
            for k in range(len(xyk)):
                v = val[k] & np.all(np.isfinite(pos[k]), -1)
                if v.sum() < 50:
                    continue
                thr = np.quantile(conf[k][v], 0.5)
                for filt in ("all", "conf50"):
                    m = v.copy()
                    if filt == "conf50":
                        m &= (conf[k] >= thr) & (bwd[k] <= 1)
                    if m.sum() < 30:
                        continue
                    e = np.linalg.norm(pos[k][m] - xyk[k][m], axis=1)
                    rec = {"epe": float(np.median(e)), "p90": float(np.quantile(e, .9)), "pc5": float((e < 5).mean())}
                    if inf["s"] > 0:
                        Hg, _ = cv2.findHomography(xy0[m], xyk[k][m], 0)
                        rg = xyk[k][m] - cv2.perspectiveTransform(xy0[m][:, None], Hg)[:, 0]
                        Ha, ea = homography_residual(xy0[m], pos[k][m])
                        if Ha is not None:
                            ra = pos[k][m] - cv2.perspectiveTransform(xy0[m][:, None], Ha)[:, 0]
                            rec["gt_par"] = float(np.median(np.linalg.norm(rg, axis=1)))
                            rec["att_hres"] = float(np.median(ea))
                            rec["par_r"] = float(np.corrcoef(ra.ravel(), rg.ravel())[0, 1]) if rec["gt_par"] > 0.3 else np.nan
                    res.setdefault((name, filt, inf["cls"], inf["s"]), []).append(rec)
    rows = []
    for (name, filt, cls, s), R in sorted(res.items()):
        g = lambda k: float(np.nanmedian([r.get(k, np.nan) for r in R]))
        rows.append({"readout": name, "filt": filt, "cls": cls, "s": s, "n": len(R), "epe": g("epe"), "p90": g("p90"),
                     "pc5": g("pc5"), "gt_par": g("gt_par"), "att_hres": g("att_hres"), "par_r": g("par_r")})
    json.dump(rows, open(a.out, "w"), indent=0)
    print(f"{'readout':8s} {'filt':6s} {'cls':5s} {'s':5s} {'n':>3s} {'epe':>5s} {'p90':>5s} {'pc5':>4s} {'gtpar':>5s} {'Hres':>5s} {'par_r':>5s}")
    for r in rows:
        print(f"{r['readout']:8s} {r['filt']:6s} {r['cls']:5s} {r['s']:<5.2f} {r['n']:3d} {r['epe']:5.1f} {r['p90']:5.1f} {r['pc5']:4.2f} "
              f"{r['gt_par']:5.1f} {r['att_hres']:5.1f} {r['par_r']:5.2f}")


if __name__ == "__main__":
    main()
