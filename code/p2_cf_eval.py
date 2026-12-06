"""P2 (Idea 4) evaluation: does the counterfactual response A(x) rank frame-0 depth error better than the model's own
confidence, alone or combined? Input: p2_cf.py outputs. Per sequence, frame 0, stride-4 pixel grid inside the central
90 % (border pixels of the warp excluded), valid GT:
  A      = |log(D / med D) - log(D_cf / med D_cf)|           (response of the depth to the parallax)
  e      = max_k |pi_k(X(x)) - pi_k(X_plane(x))| px           (parallax the model's own depth + cameras imply, i.e. how
                                                               much the real and counterfactual inputs differ at x)
  An     = A / (e + tau), tau = 1 px                          (response per pixel of available parallax)
  Anull  = the same with the null counterfactual (real frames k re-noised): noise floor / perturbation baseline;
  Aex    = A - Anull (response beyond noise)
  dext   = |log(D / med D)| (single pass, no counterfactual): trivial baseline, since A and e grow with the
           distance of the depth from the median plane
  conf   = model confidence (real input); mv = multi-view depth consistency of the model's own depths (VERA-style)
Scores are uncertainty scores (higher = less trusted). Candidates: -conf, mv, +-A, +-An, +-e, and the rank average
of -conf with each (ranks within the sequence). Target: |s D - D_gt| / D_gt, one median scale per frame.
Metrics: AUSE (mean over sequences), mean error of the kept pixels at 50 / 70 / 90 % kept, by class.
With --dev, the best single and combined candidates are chosen on the dev files (scene class, AUSE) and reported
first; test numbers for every candidate follow. Sequence level: AUROC print vs scene of mean A and mean An (low =
print) by s."""
import argparse, glob, json, os
import numpy as np
from scipy.stats import rankdata
from refine_mc import quat_to_R
from p2_auroc import auroc

FR = np.linspace(0, 0.9, 19)
TAU = 1.0


def feats(z, step=4):
    D = z["depth_z"].astype(np.float64); S, h, w = D.shape
    Dcf = z["depth0_cf"].astype(np.float64)
    f = z["focal_px"].astype(np.float64) * w / float(z["res"]); c = np.array([w / 2, h / 2])
    yy, xx = np.mgrid[step // 2:h:step, step // 2:w:step]
    b = 0.05
    keep = (xx >= b * w) & (xx < (1 - b) * w) & (yy >= b * h) & (yy < (1 - b) * h)
    xx, yy = xx[keep], yy[keep]
    d0, dcf = D[0][yy, xx], Dcf[yy, xx]
    ok = (d0 > 0) & (dcf > 0)
    dn = z["depth0_null"].astype(np.float64)[yy, xx] if "depth0_null" in z else d0
    ok &= dn > 0
    A = np.abs(np.log(d0 / np.median(d0[ok])) - np.log(dcf / np.median(dcf[ok])))
    A0 = np.abs(np.log(d0 / np.median(d0[ok])) - np.log(dn / np.median(dn[ok])))      # noise-only response
    ray = np.stack([(xx + 0.5 - c[0]) / f[0], (yy + 0.5 - c[1]) / f[0], np.ones(len(xx))], 1)
    X = ray * d0[:, None]; Xp = ray * float(z["plane_d"])
    Rm = [quat_to_R(q) for q in z["cam_quats"].astype(np.float64)]
    e = np.zeros(len(xx)); mv = []
    for k in range(1, S):
        Rk = Rm[k].T @ Rm[0]; tk = Rm[k].T @ (z["cam_trans"][0] - z["cam_trans"][k])
        P1, P2 = X @ Rk.T + tk, Xp @ Rk.T + tk
        u1 = f[k] * P1[:, :2] / P1[:, 2:3] + c; u2 = f[k] * P2[:, :2] / P2[:, 2:3] + c
        e = np.maximum(e, np.linalg.norm(u1 - u2, axis=1))
        ui = np.clip(np.round(u1 - 0.5).astype(int), 0, [w - 1, h - 1])
        dk = D[k][ui[:, 1], ui[:, 0]]
        inside = (u1[:, 0] >= 0) & (u1[:, 0] < w) & (u1[:, 1] >= 0) & (u1[:, 1] < h) & (P1[:, 2] > 0)
        mv.append(np.where(inside & (dk > 0), np.abs(P1[:, 2] - dk) / np.maximum(dk, 1e-9), np.nan))
    conf = z["conf"][0].astype(np.float64)[yy, xx]
    return xx, yy, ok, {"neg_conf": -conf, "mv": np.nanmedian(np.stack(mv), 0), "A": A, "negA": -A,
                        "An": A / (e + TAU), "negAn": -A / (e + TAU), "e": e, "nege": -e,
                        "Anull": A0, "Aex": A - A0, "negAex": A0 - A,
                        "dext": np.abs(np.log(d0 / np.median(d0[ok])))}, d0


def sparsification(score, err):
    o_s, o_e = np.argsort(-score), np.argsort(-err)
    n = len(err); cur, ora = [], []
    for fr in FR:
        k = int(round(fr * n)); cur.append(err[o_s[k:]].mean()); ora.append(err[o_e[k:]].mean())
    return np.array(cur), np.array(ora)


def seq_rows(files):
    rows = []
    for fpath in files:
        z = dict(np.load(fpath, allow_pickle=True)); sd = str(z["seq_dir"]); p = sd.rstrip("/").split("/")
        cls, s = p[-3], float(p[-2][1:])
        xx, yy, ok, F, d0 = feats(z)
        gt = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float64)
        g = cv2_resize(gt, z["depth_z"].shape[1:])[yy, xx]
        m = ok & (g > 1e-4) & np.isfinite(g)
        for v in F.values():
            m &= np.isfinite(v)
        row = {"seq": sd, "cls": cls, "s": s, "meanA": float(np.mean(F["A"][ok])), "meanAn": float(np.mean(F["An"][ok])),
               "meane": float(np.mean(F["e"][ok])),
               "meanA0": float(np.mean(F["Anull"][ok])), "meanAex": float(np.mean(F["Aex"][ok]))}
        if m.sum() < 500:
            rows.append(row); continue
        sc = np.median(g[m] / d0[m]); err = np.abs(sc * d0[m] - g[m]) / g[m]
        R = {k: rankdata(v[m]) / m.sum() for k, v in F.items()}
        cand = dict((k, v[m]) for k, v in F.items())
        for k in list(F):
            if k != "neg_conf":
                cand[f"conf+{k}"] = R["neg_conf"] + R[k]
        for k in ("A", "e", "Anull", "Aex"):                      # does the counterfactual add beyond depth extremeness?
            cand[f"conf+dext+{k}"] = R["neg_conf"] + R["dext"] + R[k]
        for k, v in cand.items():
            cur, ora = sparsification(v, err)
            row[f"ause_{k}"] = float(np.trapezoid(cur - ora, FR))
            row[f"acc_{k}"] = [float(cur[list(np.round(FR, 2)).index(fr)]) for fr in (0.5, 0.3, 0.1)]   # 50/70/90 % kept
        row["err_mean"] = float(err.mean())
        rows.append(row)
    return rows


def cv2_resize(a, hw):
    import cv2
    return a if a.shape == tuple(hw) else cv2.resize(a, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)


def table(rows, keys, title):
    print(f"\n{title}")
    for cls in ("scene", "print"):
        R = [r for r in rows if r["cls"] == cls and "ause_neg_conf" in r]
        base = np.mean([r["ause_neg_conf"] for r in R])
        print(f"  {cls} (n={len(R)})   AUSE (rel. to -conf)   mean err kept 50/70/90 %")
        for k in keys:
            au = np.mean([r[f"ause_{k}"] for r in R]); acc = np.mean([r[f"acc_{k}"] for r in R], 0)
            print(f"    {k:14s} {au:.4f} ({100 * (au / base - 1):+5.1f} %)   {acc[0]:.4f} {acc[1]:.4f} {acc[2]:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="p2_cf.py output dir")
    ap.add_argument("--test", required=True, help="test sequence list"); ap.add_argument("--dev", default=None, help="dev sequence list")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pick = lambda lst: [f for f in (os.path.join(a.dir, l.strip().rstrip("/").replace("/", "__")[-180:] + ".npz")
                                    for l in open(lst) if l.strip()) if os.path.exists(f)]
    test = seq_rows(pick(a.test))
    keys = list(dict.fromkeys(k[5:] for r in test for k in r if k.startswith("ause_")))
    print(f"test seqs {len(test)}")
    if a.dev:
        dev = seq_rows(pick(a.dev))
        Rd = [r for r in dev if r["cls"] == "scene" and "ause_neg_conf" in r]
        au = {k: np.mean([r[f"ause_{k}"] for r in Rd]) for k in keys}
        single = min((k for k in keys if not k.startswith("conf+") and k != "neg_conf"), key=au.get)
        comb = min((k for k in keys if k.startswith("conf+")), key=au.get)
        table(dev, keys, "DEV, all candidates")
        print(f"dev ({len(Rd)} scene seqs): -conf {au['neg_conf']:.4f}; best single {single} {au[single]:.4f}; "
              f"best combined {comb} {au[comb]:.4f}  -> frozen for test")
        table(test, ["neg_conf", "mv", single, comb, "conf+mv"], "TEST, dev-chosen candidates")
    table(test, keys, "TEST, all candidates")
    S = sorted({r["s"] for r in test})
    print("\nprint detector, AUROC print vs scene (low mean A / An = print):")
    print("  noise floor: mean A / mean A_null by class and s: " + " ".join(
        f"{c[0]}{s}:{np.mean([r['meanA'] for r in test if r['s'] == s and r['cls'] == c]):.3f}/{np.mean([r['meanA0'] for r in test if r['s'] == s and r['cls'] == c]):.3f}"
        for c in ("scene", "print") for s in S))
    for k in ("meanA", "meanAn", "meane", "meanAex"):
        print(f"  {k:7s} " + " ".join(f"s={s}:{auroc([-r[k] for r in test if r['s'] == s and r['cls'] == 'print'], [-r[k] for r in test if r['s'] == s and r['cls'] == 'scene']):.3f}" for s in S))
    if a.out:
        json.dump(test, open(a.out, "w"))


if __name__ == "__main__":
    main()
