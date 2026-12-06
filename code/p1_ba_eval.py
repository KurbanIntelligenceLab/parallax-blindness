"""P1 Q2: camera errors of VGGT + official BA (vggt_ba_baseline.py run outputs) on P1 windows, in p1_solve.py's row format,
so p1_summary.py can put them next to the P1 variants. Variants: 'ba_init' = the VGGT cameras of the BA pipeline before BA
(extr_init), 'ba' = after BA (cams_M); a window where BA failed (no npz or no cams_M) falls back to its VGGT cameras and is
flagged. Depth fields are left empty (frame metrics copied from the matching p1_solve row's 'base' when --join is given).
Usage: p1_ba_eval.py --list L --ba_dir D --out J [--join 'out/v3/vggt_*.json']
"""
import argparse, glob, json, os
import numpy as np
from p1_common import load_gt, key_of, rot_err, tdir_err


def rel_cams(M):
    M = np.asarray(M, float); R0, t0 = M[0, :, :3], M[0, :, 3]
    out = []
    for k in range(len(M)):
        R = M[k, :, :3] @ R0.T
        out.append((R, M[k, :, 3] - R @ t0))
    return out


def cam_rows(cams, gt):
    pc = []
    for i in range(len(gt)):
        for j in range(i + 1, len(gt)):
            Rij = cams[j][0] @ cams[i][0].T; tij = cams[j][1] - Rij @ cams[i][1]
            Gij = gt[j][0] @ gt[i][0].T; gij = gt[j][1] - Gij @ gt[i][1]
            pc.append((rot_err(Rij, Gij), tdir_err(tij, gij), float(np.linalg.norm(gij))))
    return {"cam": [(rot_err(cams[k][0], gt[k][0]), tdir_err(cams[k][1], gt[k][1])) for k in range(1, len(gt))], "pair_cam": pc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--ba_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--join", default=None)
    a = ap.parse_args()
    base = {}
    if a.join:
        for f in glob.glob(a.join):
            for r in json.load(open(f)):
                base[r["seq"]] = r
    rows = []
    for sd in [l.strip() for l in open(a.list) if l.strip()]:
        G, K, gt, meta = load_gt(sd)
        f = os.path.join(a.ba_dir, key_of(sd) + ".npz")
        z = dict(np.load(f, allow_pickle=True)) if os.path.exists(f) else {}
        ok = "cams_M" in z and len(z["cams_M"]) == len(gt)
        init = rel_cams(z["extr_init"]) if "extr_init" in z else None
        res = {}
        if init is not None:
            res["ba_init"] = cam_rows(init, gt)
            res["ba"] = cam_rows(rel_cams(z["cams_M"]) if ok else init, gt)
            res["ba"]["fail"] = int(not ok)
        if sd in base:
            r = base[sd]
            for v in r["res"]:
                res[v] = r["res"][v]
            for v in ("ba_init", "ba"):
                if v in res:
                    res[v]["frame"] = r["res"]["base"]["frame"]
        if "ba" in res and "base" in res:
            rows.append({"seq": sd, "s": float(meta["s"]), "src": meta["src_scene"], "res": res})
    json.dump(rows, open(a.out, "w"))
    print(len(rows), "rows;", sum(r["res"]["ba"].get("fail", 0) for r in rows), "BA failures")


if __name__ == "__main__":
    main()
