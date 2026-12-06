"""F8 diagnostic (not pre-registered): is the bimodal camera error of flattened prints the two-fold ambiguity of a plane-induced
homography? For each frame k of a full-sequence output (rba_fullseq.py), the plane n . X = 1 and the camera x_k = R_k X + t_k give
H_k = K (R_k + t_k n^T) K^-1; cv2.decomposeHomographyMat(H_k, K) returns its decompositions (R_i, t_i / d, n_i). For the output
and for the best OTHER decomposition (the one matching the output itself excluded) the rotation and translation-direction errors
against GT are reported: if the bad frames have a good other decomposition, the flat fit picked the wrong member of the pair.
Usage: f8_twin_check.py --rows 'ROWS_GLOB' --full_dir F --out J [--n 400] [--seed 0]   (rows of f8_eval.py ood)
"""
import argparse, glob, json, os
import numpy as np
import cv2


def ang(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def dang(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float("nan") if na < 1e-12 or nb < 1e-12 else float(np.degrees(np.arccos(np.clip(a @ b / na / nb, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--full_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for f in sorted(glob.glob(a.rows)) for l in open(f)]
    F = [r for r in rows if r["set"] in ("oodtum", "oodeth") and r["switch"] and r["cls"] == "print" and r["s"] >= 0.04]
    F = [F[i] for i in np.random.default_rng(a.seed).choice(len(F), min(a.n, len(F)), replace=False)]
    out = []
    for r in F:
        zo = np.load(os.path.join(a.full_dir, r["file"]), allow_pickle=True)
        meta = json.load(open(str(zo["seq_dir"]) + "/meta.json"))
        n = np.asarray(zo["rba_plane_n"], float); f = float(zo["rba_focal_grid_px"]); h, w = zo["depth_z"].shape[1:]
        K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        for k, c in enumerate(np.asarray(zo["rba_cams_rel"], float)):
            R = cv2.Rodrigues(c[:3].reshape(3, 1))[0]; t = c[3:]
            Rg, tg = np.array(meta["cams"][k + 1]["R_cw"]), np.array(meta["cams"][k + 1]["t_cw"])
            _, Rs, ts, _ = cv2.decomposeHomographyMat(K @ (R + np.outer(t, n)) @ np.linalg.inv(K), K)
            sols = [(ang(Ri, Rg), dang(ti.ravel(), tg)) for Ri, ti in zip(Rs, ts)]
            d_own = [ang(Ri, R) + np.nan_to_num(dang(ti.ravel(), t), nan=180.0) for Ri, ti in zip(Rs, ts)]
            i_own = int(np.argmin(d_own))
            others = [s for i, s in enumerate(sols) if i != i_own]
            best = min(others, key=lambda s: s[0] + s[1] / 10) if others else (float("nan"), float("nan"))
            out.append({"set": r["set"], "item": r["item"], "s": r["s"], "k": k + 1, "own_rot": ang(R, Rg), "own_tdir": dang(t, tg),
                        "self_match": d_own[i_own], "alt_rot": best[0], "alt_tdir": best[1], "n_sol": len(sols)})
    o = np.array([[x["own_rot"], x["own_tdir"], x["alt_rot"], x["alt_tdir"]] for x in out if x["n_sol"] >= 2], float)
    bad, good = o[:, 1] > 30, o[:, 1] < 10
    res = {"n_seq": len(F), "n_frames": len(o), "n_single_solution": sum(1 for x in out if x["n_sol"] < 2),
           "bad": {"n": int(bad.sum()), "own_median": np.median(o[bad, :2], 0).tolist(), "alt_median": np.median(o[bad, 2:], 0).tolist(),
                   "alt_tdir_below_10": float(np.mean(o[bad, 3] < 10))},
           "good": {"n": int(good.sum()), "own_median": np.median(o[good, :2], 0).tolist(), "alt_median": np.median(o[good, 2:], 0).tolist()},
           "frames": out}
    json.dump(res, open(a.out, "w"))
    print({k: v for k, v in res.items() if k != "frames"})


if __name__ == "__main__":
    main()
