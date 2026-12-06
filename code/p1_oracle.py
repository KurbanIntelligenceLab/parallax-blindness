"""P1 step 0: oracle ceiling of low-dimensional corrections of a model's frame depth, and the model's camera error.

For each real-scene window and frame, fit (to GT, i.e. an oracle) a correction of the model's inverse depth rho0 in a
family that is linear in its parameters, by weighted least squares on relative inverse-depth error, then report AbsRel /
delta<1.25 (median alignment) of the corrected depth. Families (u, v normalised image coordinates; B_r smooth hat weights):
  med        median scale only (the standard evaluation of the raw model)
  ss         a rho0 + d                                  (scale + shift in inverse depth)
  plane      a rho0 + b u + c v + d                      (refine_ba's relief family with a free global gain)
  gain3      sum_r B_r a_r rho0 + b u + c v + d          (3x3 smooth region gains + plane)
  loc3       sum_r B_r (a_r rho0 + d_r)                  (locally affine, 3x3 nodes)
  loc5       sum_r B_r (a_r rho0 + d_r)                  (5x5 nodes)
  loc9       9x9 nodes (a reference for what 'smooth' can do at all)
Usage: p1_oracle.py --list L --model_dir D --out J [--max N]
"""
import argparse, json, os
import numpy as np
from p1_common import load_gt, key_of, model_rel_cams, cam_errors, depth_metrics, hat_basis

FAMS = ["med", "ss", "plane", "gain3", "loc3", "loc5", "loc9"]


def design(rho0, U, V, fam, bases):
    one = np.ones_like(rho0)
    if fam == "ss":
        cols = [rho0, one]
    elif fam == "plane":
        cols = [rho0, U, V, one]
    elif fam == "gain3":
        cols = [b * rho0 for b in bases[3]] + [U, V, one]
    else:
        n = int(fam[3:]); cols = [b * rho0 for b in bases[n]] + list(bases[n])
    return np.stack([c.ravel() for c in cols], 1)


def oracle_frame(D, G, f):
    h, w = D.shape
    yy, xx = np.mgrid[0:h, 0:w]
    U, V = (xx - (w - 1) / 2) / f, (yy - (h - 1) / 2) / f
    rho0 = 1.0 / np.maximum(D.astype(np.float64), 1e-6)
    m = (G > 1e-3) & np.isfinite(D)
    rg = np.where(m, 1.0 / np.maximum(G, 1e-3), 0)
    bases = {n: hat_basis(h, w, n) for n in (3, 5, 9)}
    out = {"med": depth_metrics(D, G)}
    mm = m.ravel()
    sub = np.flatnonzero(mm)[::7]                      # fit on a subsample (speed), evaluate on all pixels
    for fam in FAMS[1:]:
        A = design(rho0, U, V, fam, bases)
        wgt = 1.0 / rg.ravel()[sub]                     # relative inverse-depth error
        coef = np.linalg.lstsq(A[sub] * wgt[:, None], rg.ravel()[sub] * wgt, rcond=None)[0]
        rho = (A @ coef).reshape(h, w)
        out[fam] = depth_metrics(1.0 / np.maximum(rho, 1e-4), G)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--frames", default="0,1,2,3")
    a = ap.parse_args()
    seqs = [l.strip() for l in open(a.list) if l.strip()]
    if a.max:
        seqs = seqs[:a.max]
    rows = []
    for sd in seqs:
        f = os.path.join(a.model_dir, key_of(sd) + ".npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        G, K, gt, meta = load_gt(sd)
        Dm = z["depth_z"]
        hm = Dm.shape[1]
        wm = float(z["res_hw"][1]) if "res_hw" in z else float(z["res"])
        row = {"seq": sd, "s": float(meta["s"]), "src": meta["src_scene"], "frames": {}}
        for k in [int(x) for x in a.frames.split(",")]:
            D = Dm[k].astype(np.float64)
            Gk = G[k]
            if Gk.shape != D.shape:
                import cv2
                Gk = cv2.resize(Gk, D.shape[::-1], interpolation=cv2.INTER_NEAREST)
            fk = float(z["focal_px"][k]) * D.shape[1] / wm
            row["frames"][k] = oracle_frame(D, Gk, fk)
        row["cam"] = cam_errors(model_rel_cams(z), gt)
        rows.append(row)
    json.dump(rows, open(a.out, "w"))
    agg = {fam: np.nanmean([[r["frames"][k][fam][0] for k in r["frames"]] for r in rows]) for fam in FAMS}
    print("n", len(rows), "AbsRel", {k: round(v, 4) for k, v in agg.items()})
    ce = np.array([c for r in rows for c in r["cam"]])
    print("cam rot med %.3f  tdir med %.2f" % (np.nanmedian(ce[:, 0]), np.nanmedian(ce[:, 1])))


if __name__ == "__main__":
    main()
