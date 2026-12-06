"""V1: run a learned video depth model on the OOD v2 twin sequences (E3 subset) and save, per sequence, the raw model output plus
everything refine_ba.py needs, in the layout of run_models.py (so refine_ba.py / rba_apply.py run unchanged on the result).

Models (--model):
  vda_l         Video Depth Anything ViT-L, relative disparity (Video-Depth-Anything-Large). 4 frames are padded by the model's own code to
                its 32-frame window by repeating the last frame; fp32 (not the repo's default fp16 autocast).
  vda_metric_l  the same network, metric depth (Metric-Video-Depth-Anything-Large).
  depthcrafter  DepthCrafter (SVD-based, 5 denoising steps, guidance 1.0, repo defaults), 512 x 512 input; the 4 frames are one window;
                the output of the clip is min-max normalised to [0, 1] as in the repo's inference.py (relative disparity).
Output per sequence (npz, name = run_models key): raw [V,518,518] (model output), kind ('disp' | 'depth'), depth_z [V,518,518] (rba_depth:
GT-free, median 1 per frame), conf (ones), cam_quats / cam_trans (start cameras from RAFT + essential matrix, vd_common.init_camera),
focal_px [V] (the constant --focal, in 518-px units), res, res_hw, init_ok, init_rot_err (deg vs GT rotation, diagnostics only),
runtime_s.
Usage: python vd_infer.py --subset subset.json --model vda_l --out_dir D --focal F [--shard k/n] [--skip_existing] [--smoke N]
"""
import argparse, glob, json, os, sys, time
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vd_common as V

R = "<project_root>"
CODE = f"{R}/code/third_party"
CKPT = f"{R}/ckpt_ext/video_depth"
RES = 518


def key_of(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def seq_dirs(subset, smoke=0):
    pairs = subset["pairs"]
    if smoke:
        pairs = pairs[::max(1, len(pairs) // smoke)][:smoke]
    out = []
    for p in pairs:
        out += [p["rn"]["scene"], p["rn"]["print"]]
    return out


def load_frames(sd):
    fs = sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
    ims = [cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for f in fs]
    return np.stack([im if im.shape[:2] == (RES, RES) else cv2.resize(im, (RES, RES), interpolation=cv2.INTER_AREA) for im in ims])


# ------------------------------------------------------------------------------------------------------------------ models
class VDA:
    def __init__(self, metric, device):
        sys.path.insert(0, f"{CODE}/Video-Depth-Anything")
        from video_depth_anything.video_depth import VideoDepthAnything
        cfg = {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]}
        self.m = VideoDepthAnything(**cfg, metric=metric)
        ck = f"{CKPT}/Metric-Video-Depth-Anything-Large/metric_video_depth_anything_vitl.pth" if metric else \
             f"{CKPT}/Video-Depth-Anything-Large/video_depth_anything_vitl.pth"
        self.m.load_state_dict(torch.load(ck, map_location="cpu"), strict=True)
        self.m = self.m.to(device).eval(); self.device = device; self.kind = "depth" if metric else "disp"

    def __call__(self, frames):
        d, _ = self.m.infer_video_depth(frames, 1, input_size=RES, device=self.device, fp32=True)
        return np.asarray(d, np.float32)


class DepthCrafter:
    kind = "disp"

    def __init__(self, device, steps=5, guidance=1.0):
        sys.path.insert(0, f"{CODE}/DepthCrafter")
        from depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
        from depthcrafter.unet import DiffusersUNetSpatioTemporalConditionModelDepthCrafter
        unet = DiffusersUNetSpatioTemporalConditionModelDepthCrafter.from_pretrained(
            f"{CKPT}/DepthCrafter", low_cpu_mem_usage=True, torch_dtype=torch.float16)
        self.pipe = DepthCrafterPipeline.from_pretrained(f"{CKPT}/stable-video-diffusion-img2vid-xt", unet=unet,
                                                         torch_dtype=torch.float16, variant="fp16").to(device)
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
        except Exception as e:
            print("[vd_infer] xformers off:", type(e).__name__, flush=True)
        self.steps, self.guidance = steps, guidance

    def __call__(self, frames):
        from diffusers.training_utils import set_seed
        set_seed(42)
        x = np.stack([cv2.resize(f, (512, 512), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32) / 255.0
        with torch.inference_mode():
            res = self.pipe(x, height=512, width=512, output_type="np", guidance_scale=self.guidance,
                            num_inference_steps=self.steps, window_size=110, overlap=25, track_time=False).frames[0]
        res = res.sum(-1) / res.shape[-1]
        res = (res - res.min()) / max(res.max() - res.min(), 1e-12)
        return np.stack([cv2.resize(r.astype(np.float32), (RES, RES), interpolation=cv2.INTER_LINEAR) for r in res])


def load_model(name, device):
    if name == "vda_l":
        return VDA(False, device)
    if name == "vda_metric_l":
        return VDA(True, device)
    if name == "depthcrafter":
        return DepthCrafter(device)
    raise ValueError(name)


# --------------------------------------------------------------------------------------------------------------- cameras
def start_cameras(flow, ims, depth0, f, n_corr=1500, seed=0):
    """RAFT frame 0 -> k, essential-matrix start cameras (vd_common.init_camera). Returns Rs, ts, ok list."""
    from refine_ra import textured_sample
    rng = np.random.default_rng(seed)
    c = np.array([(RES - 1) / 2, (RES - 1) / 2])
    Rs, ts, oks = [], [], []
    for k in range(1, len(ims)):
        fl, ok = flow(ims[0], ims[k])
        fl, ok = fl.cpu().numpy(), ok.cpu().numpy()
        p0 = textured_sample(ims[0], ok)
        if len(p0) > n_corr:
            p0 = p0[rng.choice(len(p0), n_corr, replace=False)]
        xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
        q = p0 + fl[yi, xi].astype(np.float64)
        Rk, tk, okk = V.init_camera(p0, q, depth0[yi, xi].astype(np.float64), f, c)
        Rs.append(Rk); ts.append(tk); oks.append(okk)
    return Rs, ts, oks


def gt_rot_err(sd, Rs):
    try:
        m = json.load(open(os.path.join(sd, "meta.json")))
        cs = m["cams"]
        return np.array([V.rot_angle_deg(Rs[k - 1], np.array(cs[k]["R_cw"])) for k in range(1, len(cs))], np.float32)
    except Exception:
        return np.full(len(Rs), np.nan, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--focal", type=float, required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="N pairs spread over the subset instead of all")
    a = ap.parse_args()
    from refine_mc import Flow
    device = "cuda"
    k, n = (int(v) for v in a.shard.split("/"))
    subset = json.load(open(a.subset))
    seqs = seq_dirs(subset, a.smoke)[k::n]
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"[vd_infer] model={a.model} focal={a.focal} n_seq={len(seqs)} shard={a.shard} gpu={torch.cuda.get_device_name(0)}", flush=True)
    model = load_model(a.model, device); flow = Flow(device)
    t_all = time.time()
    for i, sd in enumerate(seqs):
        of = os.path.join(a.out_dir, key_of(sd) + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        t0 = time.time()
        frames = load_frames(sd)
        raw = model(frames)
        assert raw.shape == (len(frames), RES, RES), raw.shape
        depth_z = np.stack([V.rba_depth(r, model.kind) for r in raw])
        Rs, ts, oks = start_cameras(flow, list(frames), depth_z[0], a.focal)
        cq, ct = V.cams_to_quat_trans(Rs, ts)
        np.savez_compressed(of, raw=raw, kind=model.kind, depth_z=depth_z, conf=np.ones(raw.shape, np.float16), cam_quats=cq, cam_trans=ct,
                            focal_px=np.full(len(frames), a.focal, np.float32), res=RES, res_hw=np.array([RES, RES]),
                            init_ok=np.array(oks), init_rot_err=gt_rot_err(sd, Rs), runtime_s=np.float32(time.time() - t0))
        if i % 25 == 0:
            print(f"  {i}/{len(seqs)} {os.path.basename(sd)} {time.time() - t0:.1f}s init_ok={oks}", flush=True)
    print(f"[vd_infer] done {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
