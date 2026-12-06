"""T5a model wrappers for models that MapAnything's harness does not run as-is: DUSt3R, MASt3R, CUT3R.

All wrappers return MapAnything's per-view output format, which run_models.py saves unchanged:
  pts3d_cam [1,H,W,3] (camera frame), conf [1,H,W] (higher = more confident), cam_trans [1,3] and
  cam_quats [1,4] (cam2world, quaternion xyzw as mat_to_quat), ray_directions [1,H,W,3] (unit).

dust3r : DUSt3R ViT-L/BaseDecoder 512 DPT, pairwise inference on the complete symmetric graph and the
         PointCloudOptimizer global alignment (MST init, 300 iterations, cosine, lr 0.01): the settings of
         MapAnything's DUSt3RBAWrapper. Added: conf = PointCloudOptimizer.im_conf (per-pixel maximum of the
         pairwise confidences of that view). OpenCV-5 SQPnP assertions on degenerate points are treated as
         a failed PnP (DUSt3R's own fallback; see _CV2PnPGuard). Optional known cameras (preset_pose / preset_focal, init
         'known_poses') for the known-pose condition; the principal point stays at DUSt3R's fixed (W/2, H/2),
         0.5 px from the true centre of our square stimuli.
mast3r : MASt3R ViT-L 512 catmlpdpt metric + sparse global alignment with MapAnything's MASt3RSGAWrapper
         settings (complete graph, lr1 0.07 x 300, lr2 0.01 x 300, 'refine+depth', matching conf thr 5).
         Fixed vs the MapAnything wrapper: the sparse GA caches pairwise results on disk keyed by image name;
         the wrapper reused one cache dir and run_models gives every view of a sequence the same name, which
         would silently reuse stale or wrong pairs. Here every call gets a fresh temporary cache dir and
         unique view names, removed afterwards. Added: conf = the dense confidences of get_dense_pts3d.
cut3r  : CUT3R 512 DPT (official repo, cut3r_512_dpt_4_64.pth). CUT3R is causal: in one online pass the output
         for frame 0 is made before any other frame is seen, i.e. it is a single-image prediction (the smoke
         test confirmed identical frame-0 relief at every s). We therefore use the official 'revisit' input
         of demo.py (prepare_input(revisit=2, update=False)): pass 1 reads all frames into the state, pass 2
         re-queries every frame with the state frozen; the outputs of pass 2 are kept (as demo.py's
         prepare_output does). depth / conf from pts3d_in_self_view / conf_self, cam2world from
         pose_encoding_to_camera(camera_pose). RoPE: the compiled cuRoPE2D kernel (the PyTorch fallback
         cannot index the pose token's position -1).
Single-image sequences (illusion 'mono'): DUSt3R and MASt3R need a pair, so the image is paired with a copy
of itself, as their official demos do; only the first view's output is returned.
Images: square stimuli resized to 512 x 512 (MapAnything's benchmark feeds DUSt3R/MASt3R 512 x 512; the
official loaders would crop a square image to 512 x 384, which would change the field of view the analysis
assumes).

Also: weight verification helpers (state-dict comparison against the checkpoint file, sha256).
"""
import hashlib, os, shutil, sys, tempfile, warnings
import numpy as np
import torch

R3D = os.environ.get("R3D_ROOT", "<project_root>")
CKPT = {"dust3r": f"{R3D}/ckpt_ext/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth",
        "mast3r": f"{R3D}/ckpt_ext/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
        "cut3r": f"{R3D}/ckpt_ext/cut3r_512_dpt_4_64.pth"}
CUT3R_REPO = f"{R3D}/code/third_party/CUT3R"
EXT_MODELS = ("dust3r", "mast3r", "cut3r")


def _ma_outputs(depth_z, K, c2w, conf, H, W):
    """MapAnything-format outputs from z-depth [H,W], intrinsics [3,3], cam2world [4,4], conf [H,W]."""
    from mapanything.models.external.vggt.utils.rotation import mat_to_quat
    from mapanything.utils.geometry import depthmap_to_camera_frame, get_rays_in_camera_frame
    with torch.autocast("cuda", enabled=False):
        K = K.float()[None]; c2w = c2w.float()[None]
        pc, _ = depthmap_to_camera_frame(depth_z.float()[None], K)
        _, rd = get_rays_in_camera_frame(K, H, W, normalize_to_unit_sphere=True)
        return {"pts3d_cam": pc, "ray_directions": rd, "cam_trans": c2w[..., :3, 3],
                "cam_quats": mat_to_quat(c2w[..., :3, :3]), "conf": conf.float()[None]}


class _CV2PnPGuard:
    """DUSt3R's fast_pnp treats an unsuccessful cv2.solvePnPRansac as 'try the next focal' (and falls back to
    an identity pose when every focal fails). OpenCV 5's SQPnP raises an assertion instead of returning
    success = False when the 3D points are nearly degenerate (point variance below its threshold), which
    crashed some F1 sequences. This proxy turns that cv2.error into success = False; nothing else changes."""
    def __init__(self, cv2):
        self._cv2, self.n_caught = cv2, 0

    def __getattr__(self, k):
        return getattr(self._cv2, k)

    def solvePnPRansac(self, *a, **kw):
        try:
            return self._cv2.solvePnPRansac(*a, **kw)
        except self._cv2.error as e:
            self.n_caught += 1
            print(f"[ext_models] SQPnP assertion caught ({self.n_caught}) -> treated as PnP failure: {str(e)[-80:]}", flush=True)
            return False, None, None, None


def _align_multiple_poses_zero_baseline_safe(src_poses, target_poses):
    """dust3r.cloud_opt.init_im_poses.align_multiple_poses registers camera centres plus points eps along each
    camera's z axis, eps = median distance between cameras / 100. With known poses at zero baseline (s = 0,
    pure rotation) eps = 0 and the registration is degenerate. Unchanged when both baselines are > 0;
    otherwise centres + points along z AND x (eps = 0.01 for a zero-baseline set), which fixes the rotation;
    the scale of a zero-baseline set is arbitrary anyway (no translation to measure it)."""
    import roma
    from dust3r.utils.geometry import get_med_dist_between_poses
    m_s, m_t = float(get_med_dist_between_poses(src_poses)), float(get_med_dist_between_poses(target_poses))
    if m_s > 1e-9 and m_t > 1e-9:
        pts = lambda P, e: torch.cat((P[:, :3, 3], P[:, :3, 3] + e * P[:, :3, 2]))
        a, b = pts(src_poses, m_s / 100), pts(target_poses, m_t / 100)
    else:
        pts = lambda P, e: torch.cat((P[:, :3, 3], P[:, :3, 3] + e * P[:, :3, 2], P[:, :3, 3] + e * P[:, :3, 0]))
        a, b = pts(src_poses, m_s / 100 if m_s > 1e-9 else 0.01), pts(target_poses, m_t / 100 if m_t > 1e-9 else 0.01)
    R, T, sc = roma.rigid_points_registration(a, b, compute_scaling=True)
    return sc, R, T


class DUSt3RConf(torch.nn.Module):
    def __init__(self, ckpt_path=CKPT["dust3r"], niter=300, lr=0.01, schedule="cosine", batch_size=32):
        super().__init__()
        from mapanything.models.external.dust3r import load_model
        import dust3r.cloud_opt.init_im_poses as iip
        if not isinstance(iip.cv2, _CV2PnPGuard):
            iip.cv2 = _CV2PnPGuard(iip.cv2)
        iip.align_multiple_poses = _align_multiple_poses_zero_baseline_safe   # used only by init 'known_poses'
        self.model = load_model(ckpt_path, device="cpu")
        self.niter, self.lr, self.schedule, self.bs = niter, lr, schedule, batch_size
        self.known = None                      # optional dict(c2w [V,4,4], focal [V], pp [V,2]) for the next call

    def forward(self, views):
        from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
        from dust3r.image_pairs import make_pairs
        from dust3r.inference import inference
        n_in = len(views)
        if n_in == 1:                          # official demo: pair a single image with a copy of itself
            views = [views[0], views[0]]
        _, _, H, W = views[0]["img"].shape
        dev = views[0]["img"].device
        assert views[0]["data_norm_type"][0] == "dust3r"
        imgs = [dict(img=v["img"], idx=i, instance=str(i)) for i, v in enumerate(views)]
        pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            out = inference(pairs, self.model, dev, batch_size=self.bs, verbose=False)
        with torch.enable_grad():
            scene = global_aligner(out, device=dev, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
            if self.known is None:
                scene.compute_global_alignment(init="mst", niter=self.niter, schedule=self.schedule, lr=self.lr)
            else:
                scene.preset_pose([p for p in self.known["c2w"]])
                scene.preset_focal([float(f) for f in self.known["focal"]])
                if scene.im_pp.requires_grad:   # PointCloudOptimizer keeps pp fixed at (W/2, H/2) by default
                    scene.preset_principal_point([torch.as_tensor(p, dtype=torch.float32) for p in self.known["pp"]])
                scene.compute_global_alignment(init="known_poses", niter=self.niter, schedule=self.schedule, lr=self.lr)
        K, c2w, dep = scene.get_intrinsics(), scene.get_im_poses(), scene.get_depthmaps()
        conf = [c.detach() for c in scene.im_conf]
        return [_ma_outputs(dep[i].detach(), K[i].detach(), c2w[i].detach(), conf[i], H, W) for i in range(n_in)]


class MASt3RConf(torch.nn.Module):
    def __init__(self, ckpt_path=CKPT["mast3r"], lr1=0.07, niter1=300, lr2=0.01, niter2=300,
                 optim_level="refine+depth", shared_intrinsics=False, matching_conf_thr=5.0):
        super().__init__()
        from mast3r.model import load_model
        self.model = load_model(ckpt_path, device="cpu")
        self.kw = dict(lr1=lr1, niter1=niter1, lr2=lr2, niter2=niter2, opt_depth="depth" in optim_level,
                       shared_intrinsics=shared_intrinsics, matching_conf_thr=matching_conf_thr)

    def forward(self, views):
        from dust3r.image_pairs import make_pairs
        from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
        n_in = len(views)
        if n_in == 1:                          # official demo: pair a single image with a copy of itself
            views = [views[0], views[0]]
        _, _, H, W = views[0]["img"].shape
        dev = views[0]["img"].device
        assert views[0]["data_norm_type"][0] == "dust3r"
        cache = tempfile.mkdtemp(prefix="mast3r_", dir=os.environ.get("TMPDIR", "/tmp"))
        names = [os.path.join(cache, f"view{i:02d}") for i in range(len(views))]   # unique per call
        imgs = [dict(img=v["img"].cpu(), idx=i, instance=str(i), true_shape=np.int32([[H, W]])) for i, v in enumerate(views)]
        pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
        try:
            with torch.enable_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore", category=FutureWarning)
                scene = sparse_global_alignment(names, pairs, cache, self.model, device=dev, verbose=False, **self.kw)
            K, c2w = scene.intrinsics, scene.get_im_poses()
            _, dep, conf = scene.get_dense_pts3d()
            res = [_ma_outputs(dep[i].detach().reshape(H, W), K[i].detach(), c2w[i].detach(),
                               conf[i].detach().reshape(H, W), H, W) for i in range(n_in)]
        finally:
            shutil.rmtree(cache, ignore_errors=True)
        return res


def _import_cut3r():
    """CUT3R ships its own 'dust3r' and croco 'models' packages; make sure those, not the pip-installed
    DUSt3R used by the other wrappers, are imported."""
    for m in list(sys.modules):
        if m.split(".")[0] in ("dust3r", "croco", "models"):
            del sys.modules[m]
    src = os.path.join(CUT3R_REPO, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    if CUT3R_REPO not in sys.path:
        sys.path.insert(1, CUT3R_REPO)
    import dust3r
    assert os.path.abspath(dust3r.__file__).startswith(os.path.abspath(src)), dust3r.__file__
    import dust3r.utils.path_to_croco  # noqa: F401  (puts CUT3R's croco on sys.path)
    from models.pos_embed import RoPE2D
    assert "cuRoPE2D" in RoPE2D.__name__, "CUT3R needs the compiled cuRoPE2D (croco/models/curope)"
    from dust3r.model import load_model
    from dust3r.inference import inference
    from dust3r.utils.camera import pose_encoding_to_camera
    return load_model, inference, pose_encoding_to_camera


class CUT3RWrap(torch.nn.Module):
    def __init__(self, ckpt_path=CKPT["cut3r"], revisit=2):
        super().__init__()
        self.revisit = revisit
        load_model, self._inference, self._pose = _import_cut3r()
        self.model = load_model(ckpt_path, device="cpu")

    def forward(self, views):
        _, _, H, W = views[0]["img"].shape
        dev = views[0]["img"].device
        assert views[0]["data_norm_type"][0] == "dust3r"
        V = len(views)
        cv = [{"img": v["img"], "ray_map": torch.full((1, 6, H, W), torch.nan, device=dev),
               "true_shape": torch.tensor([[H, W]], dtype=torch.int32), "idx": r * V + i, "instance": str(r * V + i),
               "camera_pose": torch.eye(4, device=dev)[None], "img_mask": torch.tensor([True], device=dev),
               "ray_mask": torch.tensor([False], device=dev), "update": torch.tensor([r == 0], device=dev),
               "reset": torch.tensor([False], device=dev)} for r in range(self.revisit) for i, v in enumerate(views)]
        from mapanything.models.external.vggt.utils.rotation import mat_to_quat
        out, _ = self._inference(cv, self.model, dev, verbose=False)
        res = []
        for p in out["pred"][-V:]:                                             # last pass only
            pc = p["pts3d_in_self_view"].float().to(dev)                       # [1,H,W,3]
            c2w = self._pose(p["camera_pose"].float().clone()).to(dev)         # [1,4,4]
            res.append({"pts3d_cam": pc, "ray_directions": pc / pc.norm(dim=-1, keepdim=True).clamp_min(1e-9),
                        "cam_trans": c2w[:, :3, 3], "cam_quats": mat_to_quat(c2w[:, :3, :3]),
                        "conf": p["conf_self"].float().to(dev)})
        return res


def load_ext_model(name, device="cuda"):
    m = {"dust3r": DUSt3RConf, "mast3r": MASt3RConf, "cut3r": CUT3RWrap}[name]()
    return m.to(device).eval()


# ----------------------------------------------------------------------------- weight verification

def sha256(path, bs=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def compare_state_dict(model_sd, ckpt_sd):
    """Match checkpoint tensors to model tensors (exact key, else a unique model key that ends with
    '.'+key or a key with a common prefix stripped). Returns counts and the max abs difference."""
    msd = {k: v for k, v in model_sd.items()}
    out = {"n_ckpt": len(ckpt_sd), "n_model": len(msd), "matched": 0, "shape_mismatch": 0, "max_abs_diff": 0.0,
           "n_unequal": 0}
    used, unmatched = set(), []
    ends = {}
    for k in msd:
        parts = k.split(".")
        for i in range(len(parts)):
            ends.setdefault(".".join(parts[i:]), []).append(k)
    for k, v in ckpt_sd.items():
        kk = k[7:] if k.startswith("module.") else k
        cand = [kk] if kk in msd else ends.get(kk, [])
        cand = [c for c in cand if c not in used]
        if len(cand) != 1:
            unmatched.append(k); continue
        mk = cand[0]; used.add(mk); mv = msd[mk]
        if tuple(mv.shape) != tuple(v.shape):
            out["shape_mismatch"] += 1; continue
        d = (mv.detach().float().cpu() - v.detach().float().cpu()).abs().max().item() if v.numel() else 0.0
        out["matched"] += 1; out["max_abs_diff"] = max(out["max_abs_diff"], d); out["n_unequal"] += int(d > 0)
    out["ckpt_unmatched"] = len(unmatched); out["ckpt_unmatched_examples"] = unmatched[:5]
    rest = [k for k in msd if k not in used]
    # a model tensor that shares storage with a matched tensor is an alias (e.g. DPT 'scratch.layer_rn.0' =
    # 'scratch.layer1_rn'); safetensors stores shared tensors once, so aliases have no key of their own
    ptrs = {msd[k].data_ptr() for k in used if msd[k].numel()}
    alias = [k for k in rest if msd[k].numel() and msd[k].data_ptr() in ptrs]
    rest = [k for k in rest if k not in set(alias)]
    out["model_aliases_of_matched"] = len(alias)
    out["model_not_in_ckpt"] = len(rest); out["model_not_in_ckpt_examples"] = rest[:10]
    return out
