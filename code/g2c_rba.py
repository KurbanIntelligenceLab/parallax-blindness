"""G2.c x RBA-select: does replacing frame 0's depth change ETH3D kf5 depth accuracy?   (prep | eval | compare)

Why a square protocol: refine_ba.py and run_models.py assume square frames with the principal point at the centre, while
the G2.c benchmark (eval_nonreg.py, pi3 kf5) feeds VGGT 518x350 frames. `prep` cuts every kf5 frame (every 5th image of a
scene, the G2.c frame set) to the central square of the 518x350 evaluation grid (columns 84..433 of the GT depth grid) and
resizes it to 518x518, the way real_tum.py centre-crops real frames. `eval` crops the GT the same way (350x350) and computes
the eval_nonreg metrics for any directory of run_models / refine_ba / rba_apply npz files:
  depth_*     one median scale per sequence over the valid pixels, per-view AbsRel, mean over views (depth_metrics);
              depth_f0_*  the same for frame 0 alone (its own median scale), the only frame RBA can change;
  depthcam_*  depth unprojected with the predicted cameras (cam2world quaternion + translation, f from rays), Umeyama + ICP.
`compare` pairs two json files over the 13 scenes (bootstrap over scenes, as eval_nonreg --compare).
Usage:  g2c_rba.py prep --out_root $O/frames
        g2c_rba.py eval --frames_root $O/frames --npz_dir $O/base/vggt --out $O/base_eth3d.json [--no_points] [--scenes a,b]
        g2c_rba.py compare $O/base_eth3d.json $O/final_eth3d.json
"""
import argparse, json, os
import numpy as np
from eval_nonreg import ETH3D_SCENES, ETH3D_ROOT, PI3_KF5_N, depth_metrics, pointmap_metrics, resize_to, summarize_eth3d

GW, GH = 518, 350
X0 = (GW - GH) // 2                                   # 84: first column of the central square of the evaluation grid


def seq_key(sd):                                      # same file name as run_models.py / refine_ba.py
    return sd.rstrip("/").replace("/", "__")[-180:]


def quat_to_R(q):                                     # refine_mc.quat_to_R (x, y, z, w), copied: refine_mc imports cv2
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def prep(a):
    import cv2
    os.makedirs(a.out_root, exist_ok=True)
    lst = []
    for sc in ETH3D_SCENES:
        names = [str(x) for x in np.load(os.path.join(a.eth3d_root, sc, "gt_eval518.npz"))["names"]]
        ids = list(range(0, len(names), 5))
        assert len(ids) == PI3_KF5_N[sc], sc
        sd = os.path.join(a.out_root, sc); os.makedirs(sd, exist_ok=True)
        for j, i in enumerate(ids):
            of = os.path.join(sd, f"{j:02d}.png")
            if os.path.exists(of):
                continue
            im = cv2.imread(os.path.join(a.eth3d_root, sc, "images", "custom_undistorted", names[i]), cv2.IMREAD_COLOR)
            W = im.shape[1]
            x0, x1 = round(X0 * W / GW), round((X0 + GH) * W / GW)
            cv2.imwrite(of, cv2.resize(im[:, x0:x1], (518, 518), interpolation=cv2.INTER_AREA))
        json.dump({"scene": sc, "ids": ids, "names": [names[i] for i in ids], "grid_cols": [X0, X0 + GH]},
                  open(os.path.join(sd, "g2c.json"), "w"))
        lst.append(os.path.abspath(sd))
        print("prep", sc, len(ids), flush=True)
    open(os.path.join(os.path.dirname(os.path.abspath(a.out_root)), "seqs.txt"), "w").write("\n".join(lst) + "\n")


def evaluate(a):
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    rows = []
    for sc in (a.scenes.split(",") if a.scenes else ETH3D_SCENES):
        sd = os.path.join(a.frames_root, sc)
        z = np.load(os.path.join(a.npz_dir, seq_key(os.path.abspath(sd)) + ".npz"), allow_pickle=True)
        ids = json.load(open(os.path.join(sd, "g2c.json")))["ids"]
        gt = np.load(os.path.join(a.eth3d_root, sc, "gt_eval518.npz"))
        gd = gt["depth"][ids][:, :, X0:X0 + GH]
        valid = gd > 1e-4
        pd = resize_to(z["depth_z"].astype(np.float32), gd.shape[1:])
        assert pd.shape[0] == len(ids), (sc, pd.shape)
        row = {"scene": sc, "setting": "pi3_kf5", "draw": 0, "ids": ids, "n_valid": int(valid.sum())}
        row.update({f"depth_{k}": v for k, v in depth_metrics(pd, gd, valid).items()})
        row.update({f"depth_f0_{k}": v for k, v in depth_metrics(pd[:1], gd[:1], valid[:1]).items() if k in ("absrel", "d125", "d103")})
        for k in ("ra_flag", "rba_gate", "rba_decision"):
            if k in z.files:
                row[k] = float(z[k])
        if "rba_hyp" in z.files:
            row["rba_lr0"], row["rba_lrm1"] = float(z["rba_hyp"][5]), float(z["rba_hyp"][6])
        if not a.no_points:
            S = len(ids)
            Rc = np.stack([quat_to_R(q) for q in z["cam_quats"].astype(np.float64)])        # cam2world
            Rw = Rc.transpose(0, 2, 1)
            ext = np.concatenate([Rw, -np.einsum("sij,sj->si", Rw, z["cam_trans"].astype(np.float64))[:, :, None]], 2)
            K = np.zeros((S, 3, 3)); K[:, 2, 2] = 1
            K[:, 0, 0] = K[:, 1, 1] = z["focal_px"].astype(np.float64) * GH / float(z["res"])
            K[:, 0, 2] = K[:, 1, 2] = GH / 2
            pp = unproject_depth_map_to_point_map(pd[..., None], ext, K).astype(np.float32)
            gK = gt["K"][ids].copy(); gK[:, 0, 2] -= X0
            gp = unproject_depth_map_to_point_map(gd[..., None], gt["extrinsics_w2c"][ids][:, :3], gK)
            row.update({f"depthcam_{k}": v for k, v in pointmap_metrics(pp, gp, valid, icp=True).items()})
        rows.append(row)
        print(f"[g2c_rba] {sc} absrel={row['depth_absrel']:.4f} f0={row['depth_f0_absrel']:.4f} "
              f"overall_icp={row.get('depthcam_icp_overall', float('nan')):.3f} flag={row.get('ra_flag')}", flush=True)
    json.dump({"bench": "eth3d", "meta": {"npz_dir": a.npz_dir, "protocol": "central square of the 518x350 grid"},
               "summary": summarize_eth3d(rows) if not a.scenes else {}, "rows": rows}, open(a.out, "w"))


def compare(a, B=2000, seed=0):
    ra, rb = (json.load(open(f))["rows"] for f in a.files)
    assert [r["scene"] for r in ra] == [r["scene"] for r in rb]
    n = len(ra)
    sw = [r["scene"] for r in rb if r.get("ra_flag") == 1]
    print(f"scenes={n} switched={len(sw)} {sw}")
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    for k, name in (("depth_absrel", "AbsRel all frames"), ("depth_f0_absrel", "AbsRel frame 0"),
                    ("depthcam_icp_overall", "depthcam Overall ICP"), ("depthcam_overall", "depthcam Overall (Umeyama)")):
        if k not in ra[0] or k not in rb[0]:
            continue
        va, vb = np.array([r[k] for r in ra]), np.array([r[k] for r in rb])
        d = vb - va
        rel, relb = vb.mean() / va.mean() - 1, vb[idx].mean(1) / va[idx].mean(1) - 1
        print(f"{name}: base {va.mean():.4f} rba {vb.mean():.4f} diff {d.mean():+.5f} "
              f"(paired CI {np.percentile(vb[idx].mean(1) - va[idx].mean(1), 2.5):+.5f}, "
              f"{np.percentile(vb[idx].mean(1) - va[idx].mean(1), 97.5):+.5f}) rel {100 * rel:+.2f}% "
              f"[{100 * np.percentile(relb, 2.5):+.2f}, {100 * np.percentile(relb, 97.5):+.2f}] changed_scenes={int((np.abs(d) > 1e-12).sum())}")
        for r, x, y in zip(ra, va, vb):
            if abs(y - x) > 1e-12:
                print(f"    {r['scene']}: {x:.4f} -> {y:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("--out_root", required=True); p.add_argument("--eth3d_root", default=ETH3D_ROOT)
    e = sub.add_parser("eval"); e.add_argument("--frames_root", required=True); e.add_argument("--npz_dir", required=True)
    e.add_argument("--out", required=True); e.add_argument("--eth3d_root", default=ETH3D_ROOT)
    e.add_argument("--no_points", action="store_true"); e.add_argument("--scenes", default=None)
    c = sub.add_parser("compare"); c.add_argument("files", nargs=2)
    a = ap.parse_args()
    {"prep": prep, "eval": evaluate, "compare": compare}[a.cmd](a)
