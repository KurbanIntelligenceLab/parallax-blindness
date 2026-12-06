"""G2.c on protocol for RBA-select (F8): ETH3D kf5 at the native 518 x 350 VGGT frames (run | eval | compare).

G2c_rba.py ran on central 350 x 350 crops because refine_ba.py took square frames only; refine_ba.py has handled non-square
frames (principal point (cx, cy), frames at the depth grid) since 23 Oct, so the benchmark now runs as eval_nonreg.py does.
run (GPU)  for each of the 13 ETH3D scenes, the kf5 frame set (every 5th image, pi3 protocol) is loaded and VGGT is called
           exactly as eval_nonreg.VGGTRunner (vggt load_and_preprocess_images, crop mode, width 518 -> 518 x 350; VGGT-1B
           safetensors; bf16 autocast; float32 matmul 'highest', no TF32). Written per scene: frames <out>/frames/<scene>/NN.png
           (the preprocessed images as uint8, for RAFT), meta.json (GT cameras relative to frame 0, refine_ba's pose-error
           field), and <out>/base/vggt/<key>.npz in run_models.py's format for refine_ba.py: depth_z (depth head), conf (depth
           confidence), cam_quats / cam_trans (cam2world from the predicted extrinsics), focal_px = (fx + fy) / 2 of the
           predicted intrinsics, res = 518, res_hw = [350, 518], plus the raw extrinsic / intrinsic (vggt_extrinsic,
           vggt_intrinsic) for the eval_nonreg depthcam. The base metrics are computed in the same pass (reproduction check of
           G2.c: AbsRel 0.0525, depthcam ICP Overall 0.288).
eval (CPU) eval_nonreg metrics per scene for the base npz and for the output of rba_fullseq.py (--write_all, so every scene
           has an output file): depth (one median scale per scene, per-view AbsRel, delta < 1.25 / 1.03), frame 0 alone,
           depthcam (depth unprojected with the output's cameras: VGGT's own extrinsic / intrinsic when not switched, as
           eval_nonreg; the RBA cameras and shared focal when switched), Umeyama + ICP 0.1 m; camera errors per pair 0 -> k
           against GT (rotation angle, translation-direction angle, refine_mc.pose_error convention); the rule's outcome.
compare    paired bootstrap over the 13 scenes (2000 draws), output - base.
Usage:  f8_g2c.py run --out $O       f8_g2c.py eval --out $O        f8_g2c.py compare --out $O
"""
import argparse, json, os, time
import numpy as np
from eval_nonreg import ETH3D_SCENES, ETH3D_ROOT, PI3_KF5_N, depth_metrics, pointmap_metrics, resize_to, eth3d_frames, summarize_eth3d

GH, GW = 350, 518


def seq_key(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def gt_rel(E, k):
    """GT relative camera frame 0 -> k from world-to-camera extrinsics E [S,3|4,4]."""
    R0, t0, Rk, tk = E[0][:3, :3], E[0][:3, 3], E[k][:3, :3], E[k][:3, 3]
    R = Rk @ R0.T
    return R, tk - R @ t0


def run(a):
    import torch, cv2
    from eval_nonreg import VGGTRunner
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from rba_fullseq import R_to_quat
    runner = VGGTRunner()
    fr_root = os.path.join(a.out, "frames"); bdir = os.path.join(a.out, "base", "vggt")
    os.makedirs(fr_root, exist_ok=True); os.makedirs(bdir, exist_ok=True)
    rows, seqs = [], []
    for si, sc in enumerate(ETH3D_SCENES):
        gt = np.load(os.path.join(a.eth3d_root, sc, "gt_eval518.npz"))
        names = [str(x) for x in gt["names"]]
        ids = eth3d_frames(len(names), "pi3_kf5", 0, si, 0)
        assert len(ids) == PI3_KF5_N[sc], (sc, len(ids))
        paths = [os.path.join(a.eth3d_root, sc, "images", "custom_undistorted", names[i]) for i in ids]
        images = runner.load(paths, "eth3d").to(runner.device)                      # VGGTRunner.infer, step by step
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=runner.dtype):
                pred = runner.model(images)
        torch.cuda.synchronize(); dt = time.time() - t0
        ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
        ext, intr = ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
        depth = pred["depth"][0].float().cpu().numpy()                               # [S,H,W,1]
        conf = pred["depth_conf"][0].float().cpu().numpy()
        depthcam = unproject_depth_map_to_point_map(depth, ext, intr).astype(np.float32)
        S_, H_, W_ = depth.shape[:3]
        assert (H_, W_) == (GH, GW), (sc, depth.shape)
        sd = os.path.abspath(os.path.join(fr_root, sc)); os.makedirs(sd, exist_ok=True)
        im8 = (images.float().cpu().numpy().transpose(0, 2, 3, 1) * 255.0).round().clip(0, 255).astype(np.uint8)
        for j in range(S_):
            cv2.imwrite(os.path.join(sd, f"{j:02d}.png"), cv2.cvtColor(im8[j], cv2.COLOR_RGB2BGR))
        E = gt["extrinsics_w2c"][ids].astype(np.float64)
        cams = [{"R_cw": gt_rel(E, k)[0].tolist(), "t_cw": gt_rel(E, k)[1].tolist()} for k in range(S_)]
        json.dump({"scene": sc, "ids": ids, "names": [names[i] for i in ids], "cams": cams, "protocol": "native 518x350 kf5"},
                  open(os.path.join(sd, "meta.json"), "w"))
        Rw = ext[:, :, :3].astype(np.float64); tw = ext[:, :, 3].astype(np.float64)
        Rc = Rw.transpose(0, 2, 1); tc = -np.einsum("sij,sj->si", Rc, tw)                 # cam2world
        np.savez_compressed(os.path.join(bdir, seq_key(sd) + ".npz"), depth_z=depth[..., 0].astype(np.float32), conf=conf.astype(np.float32),
                            cam_quats=np.stack([R_to_quat(R) for R in Rc]).astype(np.float32), cam_trans=tc.astype(np.float32),
                            focal_px=0.5 * (intr[:, 0, 0] + intr[:, 1, 1]).astype(np.float64), res=GW, res_hw=np.array([GH, GW]),
                            vggt_extrinsic=ext, vggt_intrinsic=intr, runtime_s=dt, seq_dir=sd, gpu=torch.cuda.get_device_name(0))
        seqs.append(sd)
        gd = gt["depth"][ids]; valid = gd > 1e-4
        gpts = unproject_depth_map_to_point_map(gd[..., None], gt["extrinsics_w2c"][ids][:, :3], gt["K"][ids])
        row = {"scene": sc, "setting": "pi3_kf5", "draw": 0, "ids": ids, "fwd_s": dt, "n_valid": int(valid.sum())}
        row.update({f"depthcam_{k}": v for k, v in pointmap_metrics(resize_to(depthcam, gd.shape[1:]), gpts, valid, icp=True).items()})
        row.update({f"depth_{k}": v for k, v in depth_metrics(resize_to(depth[..., 0], gd.shape[1:]), gd, valid).items()})
        rows.append(row)
        print(f"[f8_g2c] {sc} n={len(ids)} absrel={row['depth_absrel']:.4f} depthcam_icp_overall={row['depthcam_icp_overall']:.4f} {dt:.2f}s", flush=True)
    open(os.path.join(a.out, "seqs.txt"), "w").write("\n".join(seqs) + "\n")
    summ = summarize_eth3d(rows)
    json.dump({"bench": "eth3d", "meta": {"protocol": "native 518x350, eval_nonreg VGGTRunner call", "gpu": torch.cuda.get_device_name(0)},
               "summary": summ, "rows": rows}, open(os.path.join(a.out, "base_native_eth3d.json"), "w"))
    print(f"[f8_g2c] base native: AbsRel {summ['pi3_kf5/depth_absrel']['mean']:.5f} depthcam ICP Overall "
          f"{summ['pi3_kf5/depthcam_icp_overall']['mean']:.5f}", flush=True)


def scene_eval(z, gt, ids, out_cams):
    """Metrics of one output (z: npz dict) against ETH3D GT. out_cams: None -> VGGT's own extrinsic / intrinsic (eval_nonreg),
    else ([(R_k, t_k)] relative cameras 0 -> k, focal f in grid px, principal point c)."""
    import cv2
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    gd = gt["depth"][ids]; valid = gd > 1e-4
    pd = resize_to(z["depth_z"].astype(np.float32), gd.shape[1:])
    row = {f"depth_{k}": v for k, v in depth_metrics(pd, gd, valid).items()}
    row.update({f"depth_f0_{k}": v for k, v in depth_metrics(pd[:1], gd[:1], valid[:1]).items() if k in ("absrel", "d125", "d103")})
    if out_cams is None:
        ext, intr = z["vggt_extrinsic"].astype(np.float32), z["vggt_intrinsic"].astype(np.float32)
        # VGGT's relative cameras straight from its extrinsics (the quaternion fields are float32 copies of the same)
        E = np.concatenate([ext.astype(np.float64), np.tile(np.array([[[0, 0, 0, 1.0]]]), (len(ext), 1, 1))], 1)
        rel = [gt_rel(E, k) for k in range(1, len(E))]
    else:
        rel, f, c = out_cams
        S_ = len(rel) + 1
        ext = np.zeros((S_, 3, 4), np.float32); ext[0, :, :3] = np.eye(3)
        for k, (R, t) in enumerate(rel):
            ext[k + 1, :, :3] = R; ext[k + 1, :, 3] = t
        intr = np.tile(np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]], np.float32), (S_, 1, 1))
    pp = unproject_depth_map_to_point_map(pd[..., None], ext, intr).astype(np.float32)
    gp = unproject_depth_map_to_point_map(gd[..., None], gt["extrinsics_w2c"][ids][:, :3], gt["K"][ids])
    row.update({f"depthcam_{k}": v for k, v in pointmap_metrics(pp, gp, valid, icp=True).items()})
    Eg = gt["extrinsics_w2c"][ids].astype(np.float64)
    errs = []
    for k, (R, t) in enumerate(rel):
        Rg, tg = gt_rel(Eg, k + 1)
        er = float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))
        et = float(np.degrees(np.arccos(np.clip(t @ tg / max(np.linalg.norm(t) * np.linalg.norm(tg), 1e-12), -1, 1))))
        errs.append((er, et))
    row["cam_rot_err"] = float(np.mean([e[0] for e in errs])); row["cam_tdir_err"] = float(np.mean([e[1] for e in errs]))
    row["cam_rot_err_k"] = [e[0] for e in errs]; row["cam_tdir_err_k"] = [e[1] for e in errs]
    return row


def evaluate(a):
    import cv2
    from a6_common import rule_record
    rows = {"base": [], "rba": []}
    for sc in ETH3D_SCENES:
        sd = os.path.abspath(os.path.join(a.out, "frames", sc)); key = seq_key(sd) + ".npz"
        ids = json.load(open(os.path.join(sd, "meta.json")))["ids"]
        gt = np.load(os.path.join(a.eth3d_root, sc, "gt_eval518.npz"))
        zb = dict(np.load(os.path.join(a.out, "base", "vggt", key), allow_pickle=True))
        zd = dict(np.load(os.path.join(a.out, "rba_selinf", "vggt", key), allow_pickle=True))
        zo = dict(np.load(os.path.join(a.out, "fullseq", "vggt", key), allow_pickle=True))
        assert np.array_equal(zd["depth_z"], zb["depth_z"]), f"{sc}: decision-free depth differs from the base run"
        rb = scene_eval(zb, gt, ids, None)
        sw = int(zo.get("rba_fullseq", 0)) == 1
        if sw:
            rel = [(cv2.Rodrigues(c[:3].reshape(3, 1))[0], c[3:]) for c in np.asarray(zo["rba_cams_rel"], np.float64)]
            h, w = zo["depth_z"].shape[1:]
            ro = scene_eval(zo, gt, ids, (rel, float(zo["rba_focal_grid_px"]), ((w - 1) / 2, (h - 1) / 2)))
        else:
            assert np.array_equal(zo["depth_z"], zb["depth_z"]), f"{sc}: unswitched output differs from the base"
            ro = scene_eval(zo, gt, ids, None)
        rec = rule_record(zd)
        for tag, r in (("base", rb), ("rba", ro)):
            r.update(scene=sc, setting="pi3_kf5", draw=0, ids=ids, switched=sw, outcome=rec["outcome"], gate=rec.get("gate"),
                     lr0=rec.get("lr0"), lrm=rec.get("lrm"), rmax=rec.get("rmax"), rot=rec.get("rot"), fit=rec.get("fit"),
                     n_frames=len(ids))
            rows[tag].append(r)
        print(f"[f8_g2c] {sc}: outcome {rec['outcome']} switched {sw} absrel {rb['depth_absrel']:.4f} -> {ro['depth_absrel']:.4f} "
              f"depthcam_icp {rb['depthcam_icp_overall']:.4f} -> {ro['depthcam_icp_overall']:.4f} rot {rb['cam_rot_err']:.2f} -> "
              f"{ro['cam_rot_err']:.2f} tdir {rb['cam_tdir_err']:.2f} -> {ro['cam_tdir_err']:.2f}", flush=True)
    for tag in rows:
        json.dump({"bench": "eth3d", "meta": {"protocol": "native 518x350", "out": a.out}, "summary": summarize_eth3d(rows[tag]),
                   "rows": rows[tag]}, open(os.path.join(a.out, f"{tag}_eval.json"), "w"))


def compare(a, B=2000, seed=0):
    ra = json.load(open(os.path.join(a.out, "base_eval.json")))["rows"]; rb = json.load(open(os.path.join(a.out, "rba_eval.json")))["rows"]
    assert [r["scene"] for r in ra] == [r["scene"] for r in rb]
    n = len(ra); idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    out = {"n_scenes": n, "switched": [r["scene"] for r in rb if r["switched"]],
           "outcomes": {o: [r["scene"] for r in rb if r["outcome"] == o] for o in sorted({r["outcome"] for r in rb})}, "metrics": {}}
    for k in ("depth_absrel", "depth_d125", "depth_d103", "depth_f0_absrel", "depthcam_icp_overall", "depthcam_overall", "cam_rot_err", "cam_tdir_err"):
        va, vb = np.array([r[k] for r in ra], float), np.array([r[k] for r in rb], float)
        d = vb[idx].mean(1) - va[idx].mean(1)
        out["metrics"][k] = {"base": float(va.mean()), "rba": float(vb.mean()), "diff": float((vb - va).mean()),
                             "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "changed_scenes": int((np.abs(vb - va) > 1e-12).sum())}
        print(f"{k}: base {va.mean():.5f} rba {vb.mean():.5f} diff {(vb - va).mean():+.6f} CI [{out['metrics'][k]['ci'][0]:+.6f}, "
              f"{out['metrics'][k]['ci'][1]:+.6f}] changed {out['metrics'][k]['changed_scenes']}")
    print("switched:", out["switched"]); print("outcomes:", out["outcomes"])
    json.dump(out, open(os.path.join(a.out, "compare.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval", "compare"]); ap.add_argument("--out", required=True)
    ap.add_argument("--eth3d_root", default=ETH3D_ROOT)
    a = ap.parse_args()
    {"run": run, "eval": evaluate, "compare": compare}[a.cmd](a)
