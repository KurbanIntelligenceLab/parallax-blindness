"""Known-camera condition: give a model the ground-truth intrinsics and camera poses as inputs.

Question: is the 3D answer on flat prints a pose-estimation failure, or does the depth prior win even when
the cameras are given? Models that accept camera inputs:
  mapanything : model.infer with 'intrinsics' and 'camera_poses' (OpenCV cam2world, README "Multi-Modal
                Inference"); is_metric_scale = True by default (Hypersim and TUM poses are in metres; F3 units are the
                generator's, dist = 1). Same infer flags as the pilot (no masking, bf16).
  pi3x        : Pi3X conditioning (intrinsics in pixels, poses = OpenCV cam2world), through MapAnything's
                Pi3X wrapper with its geometric-input probabilities set to 1 (depth input off). Pi3X
                normalises the pose translations itself (scale-free).
  dust3r      : the network is unchanged; the global alignment gets the known poses, focals and principal
                points (preset_*, init 'known_poses'), i.e. the classical "known cameras" use of DUSt3R.
--cond kpose: intrinsics + poses (default); k: intrinsics only. --metric false (follow-up 21 Oct): MapAnything
gets is_metric_scale = False with the poses (and, for --cond k, explicitly with the intrinsics).
GT: meta.json 'K' at the stimulus resolution and 'cams' (R_cw, t_cw: OpenCV camera-from-world; frame 0 =
identity). Synthetic stimuli (F1, F3) use continuous pixel coordinates (pixel i covers [i, i+1]); TUM K is
OpenCV (pixel centre i); TUM poses come from groundtruth.txt (real_tum.load_seq) for meta['frames'].
Every model's own pixel convention is respected (MapAnything and DUSt3R: centre i; Pi3X: centre i + 0.5).
Output: run_models.py's npz layout (depth_z, conf, cam_trans, cam_quats, focal_px, ...) plus gt_c2w, K_in.

--unit_test: on given sequences, run no-input / GT poses / deliberately inverted poses (world-to-camera
fed as cam2world) and report the predicted relative rotation error, translation direction error, translation
scale ratio (pred / GT) and the scale-aligned depth AbsRel of frame 0. The convention is right when the GT
input gives near-zero pose error and clearly beats the inverted input.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from run_models import MODEL_CONFIG, load_views, focal_from_rays

R3D = os.environ.get("R3D_ROOT", "<project_root>")
PIX_CENTRE = {"mapanything": 0.0, "dust3r": 0.0, "pi3x": 0.5}   # model's coordinate of pixel 0's centre


def gt_cameras(sd, meta):
    """-> K (stimulus pixels, continuous convention: centre of pixel i at i + 0.5), c2w [V,4,4] rel. to frame 0."""
    K = np.array(meta["K"], np.float64)
    if meta.get("family") == "real_tum":
        from real_tum import load_seq
        fr = load_seq(os.path.join(R3D, "data", "tum", meta["seq"]))
        c2w = []
        for j in meta["frames"]:
            T = np.eye(4); T[:3, :3] = fr[j]["R_wc"]; T[:3, 3] = fr[j]["C"]; c2w.append(T)
        c2w = np.stack(c2w)
        K = K.copy(); K[0, 2] += 0.5; K[1, 2] += 0.5          # OpenCV -> continuous convention
    else:
        c2w = []
        for c in meta["cams"]:
            Rcw, tcw = np.array(c["R_cw"]), np.array(c["t_cw"])
            T = np.eye(4); T[:3, :3] = Rcw.T; T[:3, 3] = -Rcw.T @ tcw; c2w.append(T)
        c2w = np.stack(c2w)
    c2w = np.linalg.inv(c2w[0])[None] @ c2w
    return K, c2w


def K_model(K, stim_res, res, model):
    s = res / stim_res
    Km = K.copy(); Km[0, 0] *= s; Km[1, 1] *= s
    Km[0, 2] = K[0, 2] * s - 0.5 + PIX_CENTRE[model]; Km[1, 2] = K[1, 2] * s - 0.5 + PIX_CENTRE[model]
    return Km


def stim_res_of(sd):
    import cv2
    return cv2.imread(os.path.join(sd, "00.png")).shape[0]


def load_model(name, device):
    if name == "mapanything":
        from mapanything.models import MapAnything
        return MapAnything.from_pretrained("facebook/map-anything").to(device).eval()
    if name == "pi3x":
        from mapanything.models import init_model_from_config
        return init_model_from_config("pi3x", device=device).eval()
    if name == "dust3r":
        from ext_models import load_ext_model
        return load_ext_model("dust3r", device)
    raise ValueError(name)


def run_one(model, name, views, Km, c2w, cond, device, metric=True):
    V = len(views)
    Kt = torch.tensor(Km, dtype=torch.float32, device=device)[None]
    Pt = torch.tensor(c2w, dtype=torch.float32, device=device)
    if name == "mapanything":
        for i, v in enumerate(views):
            if cond in ("k", "kpose", "kpose_inv"):
                v["intrinsics"] = Kt
            if cond in ("kpose", "kpose_inv"):
                v["camera_poses"] = Pt[i:i + 1]
                v["is_metric_scale"] = torch.tensor([metric], device=device)
            elif cond == "k" and not metric:          # follow-up 21 Oct: explicit non-metric flag also for K only
                v["is_metric_scale"] = torch.tensor([False], device=device)
        return model.infer(views, memory_efficient_inference=False, use_amp=True, amp_dtype="bf16",
                           apply_mask=False, mask_edges=False, apply_confidence_mask=False)
    if name == "pi3x":
        use = cond != "none"
        model.geometric_input_config = {"overall_prob": 1.0 if use else 0.0, "ray_dirs_prob": 1.0, "depth_prob": 0.0,
                                        "cam_prob": 1.0 if cond in ("kpose", "kpose_inv") else 0.0}
        for i, v in enumerate(views):
            v["camera_intrinsics"] = Kt
            v["camera_pose"] = Pt[i:i + 1]
        return model(views)
    if name == "dust3r":
        model.known = None if cond == "none" else {"c2w": Pt, "focal": [float(Km[0, 0])] * V,
                                                    "pp": [[float(Km[0, 2]), float(Km[1, 2])]] * V}
        assert cond in ("none", "kpose", "kpose_inv"), "dust3r: only full known cameras are implemented"
        return model(views)


def quat_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_errors(cam_trans, cam_quats, c2w_gt):
    P = []
    for t, q in zip(cam_trans, cam_quats):
        T = np.eye(4); T[:3, :3] = quat_to_R(q); T[:3, 3] = t; P.append(T)
    P = np.linalg.inv(P[0])[None] @ np.stack(P)
    rot, tdir, scl = [], [], []
    for k in range(1, len(P)):
        dR = P[k, :3, :3] @ c2w_gt[k, :3, :3].T
        rot.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        tp, tg = P[k, :3, 3], c2w_gt[k, :3, 3]
        if np.linalg.norm(tg) > 1e-9 and np.linalg.norm(tp) > 1e-12:
            tdir.append(np.degrees(np.arccos(np.clip(tp @ tg / np.linalg.norm(tp) / np.linalg.norm(tg), -1, 1))))
            scl.append(np.linalg.norm(tp) / np.linalg.norm(tg))
    return {"rot_err_deg_max": float(np.max(rot)), "tdir_err_deg_max": float(np.max(tdir)) if tdir else None,
            "t_scale_ratio_median": float(np.median(scl)) if scl else None}


def depth_absrel(pred, gt):
    import cv2
    g = cv2.resize(gt.astype(np.float32), pred.shape[::-1], interpolation=cv2.INTER_NEAREST)
    m = (g > 0) & (pred > 0) & np.isfinite(pred)
    s = np.median(g[m]) / np.median(pred[m])
    return float(np.mean(np.abs(s * pred[m] - g[m]) / g[m]))


def outputs_to_arrays(res):
    depth, conf, ct, cq, foc = [], [], [], [], []
    for r in res:
        pc = r["pts3d_cam"][0].float().cpu().numpy()
        if pc.ndim == 4:
            pc = pc[0]
        depth.append(pc[..., 2].astype(np.float32))
        c = r.get("conf")
        cc = c[0].float().cpu().numpy().astype(np.float32) if c is not None else np.ones_like(pc[..., 2])
        conf.append(cc.reshape(pc.shape[:2]))
        ct.append(r["cam_trans"][0].float().cpu().numpy()); cq.append(r["cam_quats"][0].float().cpu().numpy())
        foc.append(focal_from_rays(r["ray_directions"][0].float().cpu().numpy()))
    return np.stack(depth), np.stack(conf), np.stack(ct), np.stack(cq), np.array(foc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mapanything", "pi3x", "dust3r"])
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--out_root", default=None)
    ap.add_argument("--cond", default="kpose", choices=["kpose", "k"])
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--metric", default="true", choices=["true", "false"],
                    help="MapAnything is_metric_scale (follow-up 21 Oct: 'false' for F3, whose units are arbitrary); "
                         "'true' reproduces the original runs exactly")
    ap.add_argument("--unit_test", default=None, help="write the unit-test JSON here instead of running the list")
    a = ap.parse_args()
    device = "cuda"
    cfg = MODEL_CONFIG[a.model]
    model = load_model(a.model, device)
    gpu = torch.cuda.get_device_name(0)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()]
    print(f"[known_pose] model={a.model} cond={a.cond} gpu={gpu} n_seq={len(seqs)}", flush=True)

    if a.unit_test:
        rep = []
        for sd in seqs:
            meta = json.load(open(os.path.join(sd, "meta.json")))
            K, c2w = gt_cameras(sd, meta)
            Km = K_model(K, stim_res_of(sd), cfg["resolution"], a.model)
            gtd = (np.load(os.path.join(sd, "gt_depth_ref.npz"))["depth"] if meta.get("family") == "real_tum"
                   else np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0]).astype(np.float32)
            row = {"seq": sd, "gt_baseline_over_depth": float(np.linalg.norm(c2w[-1, :3, 3]))}
            for cond in ["none", "kpose", "kpose_inv"]:
                P = c2w if cond != "kpose_inv" else np.linalg.inv(c2w)
                views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
                with torch.no_grad():
                    res = run_one(model, a.model, views, Km, P, cond, device)
                d, c, ct, cq, foc = outputs_to_arrays(res)
                row[cond] = {**pose_errors(ct, cq, c2w), "depth_absrel_f0": depth_absrel(d[0], gtd),
                             "focal_px_f0": float(foc[0]), "focal_px_gt": float(Km[0, 0])}
            print(json.dumps(row), flush=True)
            rep.append(row)
        json.dump(rep, open(a.unit_test, "w"), indent=1)
        return

    out_dir = os.path.join(a.out_root, a.model)
    os.makedirs(out_dir, exist_ok=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        K, c2w = gt_cameras(sd, meta)
        Km = K_model(K, stim_res_of(sd), cfg["resolution"], a.model)
        views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            res = run_one(model, a.model, views, Km, c2w, a.cond, device, metric=(a.metric == "true"))
        torch.cuda.synchronize(); dt = time.time() - t0
        d, c, ct, cq, foc = outputs_to_arrays(res)
        np.savez_compressed(of, depth_z=d, conf=c, cam_trans=ct, cam_quats=cq, focal_px=foc, res=cfg["resolution"],
                            runtime_s=dt, seq_dir=sd, gpu=gpu, gt_c2w=c2w.astype(np.float32), K_in=Km.astype(np.float32),
                            cond=a.cond, is_metric_scale=(a.metric == "true"))
        if i % 100 == 0:
            print(f"  {i}/{len(seqs)} {key} {dt:.2f}s", flush=True)
    print("[known_pose] done", flush=True)


if __name__ == "__main__":
    main()
