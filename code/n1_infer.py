"""N1/N2 GPU pass: one model on the N1 twin items; the base outputs plus the self-check signals that need extra forwards.

Per sequence (all on one GPU type; the 3drec-blind family is pinned to Big Red A100):
  base   : the model exactly as run_models.py runs it (same loader, wrapper, resolution, normalisation, output format),
           saved to <out>/base/<model>/<key>.npz -> input of refine_ba.py (RBA evidence) and of n1_signals.py.
  reorder: (order-dependent models: vggt, mapanything, da3, cut3r, dust3r) the same frames with frame k = 1..S-1 moved to the
           front (ReVar3R-style re-ordering; the rest keep their order); outputs mapped back to the original frame order.
  noise  : (pi3, pi3x, which are order-invariant by design; vggt as a cross-check) 3 passes with fresh Gaussian pixel noise
           (seeded by the sequence key; sigma 2/255 on [0,1] pixels, clamped, quantised to 8 bit; the twin processing's own noise level), seeds 1..3.
  Each perturbed run is Sim(3)-aligned to the base run (Umeyama on the world points of all frames, stride-8 pixel grid; the
  pixels correspond exactly) and summarised:
    dstd  = per-pixel std of log depth over {base, perturbed runs} after each run's Sim(3) scale (stride-4 grid);
            sequence value = mean over frames and pixels; frame-0 map kept
    cdisp = mean over frames of the RMS distance of the aligned camera centres to the base centre / median base depth
    rdisp = mean over frames and runs of the angle (deg) between the aligned and the base camera rotation
  pmap   : (vggt) the point head's world points vs depth head + camera head unprojected (VERA's 'depth-vs-point-map'
           raw signal), |P_point - P_depth| / depth; per-frame median, frame-0 map (stride 4). Separate raw VGGT forward
           (bf16 autocast, as the VGGT demo), since the MapAnything wrapper does not return the point head.
  attn   : (vggt, pi3) Pilot 2's attention readout (p2_attn_corr.py, imported unchanged): global layer 15, head 8, captured
           inside the base forward; frame-0 patch centres -> pos / window mass / forward-backward check per frame k.
Output: <out>/pert/<model>/<key>.npz (small). Usage:
  n1_infer.py --model vggt --seq_list L --out $S/n1 [--shard k/n] [--skip_existing] [--check_dir STORED_BASE_DIR]"""
import argparse, os, time, zlib
import numpy as np
import torch
from run_models import MODEL_CONFIG, load_views, focal_from_rays, DINO_MEAN, DINO_STD
from refine_mc import quat_to_R

REORDER = {"vggt", "mapanything", "da3", "cut3r", "dust3r"}
NOISE = {"pi3", "pi3x", "vggt"}
ATTN = {"vggt": (15, 8), "pi3": (15, 8)}
SIGMA = 2.0 / 255


def load_model(name, device):
    from mapanything.models import init_model_from_config
    if name == "mapanything":
        from mapanything.models import MapAnything
        return MapAnything.from_pretrained("facebook/map-anything").to(device).eval()
    if name in ("dust3r", "mast3r", "cut3r"):
        from ext_models import load_ext_model
        return load_ext_model(name, device)
    return init_model_from_config(name, device=device).eval()


@torch.no_grad()
def infer(model, name, views):
    if name == "mapanything":
        res = model.infer(views, memory_efficient_inference=False, use_amp=True, amp_dtype="bf16",
                          apply_mask=False, mask_edges=False, apply_confidence_mask=False)
    else:
        res = model(views)
    depth, conf, ct, cq, foc = [], [], [], [], []
    for r in res:                                                       # run_models.py's conversion, unchanged
        pc = r["pts3d_cam"][0].float().cpu().numpy()
        if pc.ndim == 4:
            pc = pc[0]
        depth.append(pc[..., 2].astype(np.float32))
        c = r.get("conf")
        cc = c[0].float().cpu().numpy().astype(np.float32) if c is not None else np.ones_like(pc[..., 2])
        conf.append(cc.reshape(pc.shape[:2]))
        ct.append(r["cam_trans"][0].float().cpu().numpy()); cq.append(r["cam_quats"][0].float().cpu().numpy())
        foc.append(focal_from_rays(r["ray_directions"][0].float().cpu().numpy()))
    return {"depth_z": np.stack(depth), "conf": np.stack(conf), "cam_trans": np.stack(ct), "cam_quats": np.stack(cq),
            "focal_px": np.array(foc)}


def noisy(views, norm, seed):
    """Fresh pixel noise on the [0,1] image, clamped and quantised to 8 bit, then the model's normalisation again."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for v in views:
        t = v["img"].cpu()
        if norm == "dinov2":
            t = t * DINO_STD + DINO_MEAN
        elif norm == "dust3r":
            t = t * 0.5 + 0.5
        t = torch.round((t + SIGMA * torch.randn(t.shape, generator=g)).clamp(0, 1) * 255) / 255
        if norm == "dinov2":
            t = (t - DINO_MEAN) / DINO_STD
        elif norm == "dust3r":
            t = (t - 0.5) / 0.5
        out.append({**v, "img": t.to(v["img"].device)})
    return out


def world_points(o, step):
    """World points [S, n, 3] of the stride-`step` pixel grid (camera z-depth, pinhole at the grid centre, cam2world)."""
    D = o["depth_z"].astype(np.float64); S, h, w = D.shape
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]; xs, ys = xs.ravel(), ys.ravel()
    c = ((w - 1) / 2, (h - 1) / 2); out = []
    for i in range(S):
        d = D[i, ys, xs]; f = float(o["focal_px"][i])
        Xc = np.stack([(xs - c[0]) / f * d, (ys - c[1]) / f * d, d], 1)
        out.append(Xc @ quat_to_R(o["cam_quats"][i].astype(np.float64)).T + o["cam_trans"][i].astype(np.float64))
    return np.stack(out), D[:, ys, xs]


def umeyama(src, dst):
    """Sim(3) with dst ~ s R src + t (least squares)."""
    ms, md = src.mean(0), dst.mean(0); a, b = src - ms, dst - md
    U, sv, Vt = np.linalg.svd(b.T @ a / len(src))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt; s = (sv * np.diag(E)).sum() / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def dispersion(base, runs):
    """Re-ordering / noise dispersion of `runs` around `base` after a per-run Sim(3) alignment (see module doc)."""
    Xb, db = world_points(base, 8)
    S = Xb.shape[0]
    ld, cd, rd, sc = [np.log(np.where(base["depth_z"] > 0, base["depth_z"], np.nan)[:, 2::4, 2::4])], [], [], []
    Cb = base["cam_trans"].astype(np.float64); Rb = [quat_to_R(q.astype(np.float64)) for q in base["cam_quats"]]
    zmed = float(np.nanmedian(np.where(db > 0, db, np.nan)))
    for o in runs:
        Xp, dp = world_points(o, 8)
        m = (db > 0) & (dp > 0) & np.all(np.isfinite(Xb), -1) & np.all(np.isfinite(Xp), -1)
        s, R, t = umeyama(Xp[m], Xb[m]); sc.append(s)
        ld.append(np.log(np.where(o["depth_z"] > 0, s * o["depth_z"], np.nan)[:, 2::4, 2::4]))
        C = (s * o["cam_trans"].astype(np.float64) @ R.T) + t
        cd.append(np.linalg.norm(C - Cb, axis=1) ** 2)
        rd.append([np.degrees(np.arccos(np.clip((np.trace(Rb[i].T @ R @ quat_to_R(o["cam_quats"][i].astype(np.float64))) - 1) / 2, -1, 1)))
                   for i in range(S)])
    sd = np.nanstd(np.stack(ld), 0)                                      # [S, h/4, w/4]
    return {"dstd": float(np.nanmean(sd)), "dstd_f": np.nanmean(sd.reshape(S, -1), 1).astype(np.float32),
            "dstd_map0": sd[0].astype(np.float16), "cdisp": float(np.mean(np.sqrt(np.mean(cd, 0))) / zmed),
            "rdisp": float(np.mean(rd)), "scales": np.array(sc, np.float32)}


@torch.no_grad()
def vggt_pointmap(model, views):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    imgs = torch.cat([v["img"] for v in views])                          # identity norm: [S, 3, H, W] in [0, 1]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = model.model(imgs)
    E, K = pose_encoding_to_extri_intri(p["pose_enc"], imgs.shape[-2:])
    dep = p["depth"][0].float().cpu().numpy()                             # [S, H, W, 1]
    Pd = unproject_depth_map_to_point_map(dep, E[0].float().cpu().numpy(), K[0].float().cpu().numpy())
    Pw = p["world_points"][0].float().cpu().numpy()
    z = dep[..., 0]
    r = np.linalg.norm(Pw - Pd, axis=-1) / np.where(z > 1e-6, z, np.nan)
    return {"pm_f": np.nanmedian(r.reshape(len(r), -1), 1).astype(np.float32), "pm_map0": r[0, 2::4, 2::4].astype(np.float16)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--seq_list", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--check_dir", default=None, help="stored base outputs (run_models layout) to compare the first items with")
    ap.add_argument("--time_limit_s", type=float, default=0, help="stop cleanly after this many seconds (0 = no limit)")
    a = ap.parse_args()
    device = "cuda"; t_start = time.time()
    cfg = MODEL_CONFIG[a.model]
    model = load_model(a.model, device)
    store = None
    if a.model in ATTN:
        from p2_attn_corr import patch_attention, correspondences
        L, Hd = ATTN[a.model]
        store, _, ps = patch_attention(model, [L], a.model)
    gpu = torch.cuda.get_device_name(0)
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    bdir, pdir = os.path.join(a.out, "base", a.model), os.path.join(a.out, "pert", a.model)
    os.makedirs(bdir, exist_ok=True); os.makedirs(pdir, exist_ok=True)
    print(f"[n1_infer] model={a.model} gpu={gpu} n_seq={len(seqs)} shard={a.shard}", flush=True)
    n_check = 0
    for i, sd in enumerate(seqs):
        if a.time_limit_s and time.time() - t_start > a.time_limit_s:
            print(f"[n1_infer] time limit reached after {i} items", flush=True); break
        key = sd.rstrip("/").replace("/", "__")[-180:]
        bf, pf = os.path.join(bdir, key + ".npz"), os.path.join(pdir, key + ".npz")
        if a.skip_existing and os.path.exists(bf) and os.path.exists(pf):
            continue
        views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
        S = len(views)
        torch.cuda.synchronize(); t0 = time.time()
        if store is not None:
            store.clear()
        base = infer(model, a.model, views)
        torch.cuda.synchronize(); dt = time.time() - t0
        extra = {}
        if store is not None:
            g = cfg["resolution"] // 14; P = g * g
            pos, mass, bwd = correspondences(*store[L], ps, P, S, g, sel=[Hd])
            extra.update(attn_pos=pos[0].half().cpu().numpy(), attn_mass=mass[0].half().cpu().numpy(),
                         attn_bwd=bwd[0].to(torch.uint8).cpu().numpy())
        if a.model in REORDER:
            runs = []
            for k in range(1, S):
                perm = [k] + [j for j in range(S) if j != k]
                o = infer(model, a.model, [views[j] for j in perm])
                inv = np.argsort(perm)
                runs.append({kk: v[inv] for kk, v in o.items()})
            for kk, v in dispersion(base, runs).items():
                extra["reo_" + kk] = v
            extra["reo_runs_cam_trans"] = np.stack([r["cam_trans"] for r in runs]); extra["reo_runs_cam_quats"] = np.stack([r["cam_quats"] for r in runs])
        if a.model in NOISE:
            runs = [infer(model, a.model, noisy(views, cfg["norm_type"], zlib.crc32(key.encode()) * 4 + j)) for j in range(1, 4)]
            for kk, v in dispersion(base, runs).items():
                extra["noi_" + kk] = v
        if a.model == "vggt":
            extra.update(vggt_pointmap(model, views))
        torch.cuda.synchronize(); dt_all = time.time() - t0
        np.savez_compressed(bf, **base, res=cfg["resolution"], runtime_s=dt, seq_dir=sd, gpu=gpu)
        np.savez_compressed(pf, **extra, seq_dir=sd, gpu=gpu, runtime_all_s=dt_all)
        if a.check_dir and n_check < 5:
            cf = os.path.join(a.check_dir, key + ".npz")
            if os.path.exists(cf):
                zc = np.load(cf); n_check += 1
                r = np.nanmedian(np.abs(base["depth_z"] / np.nanmedian(base["depth_z"]) - zc["depth_z"] / np.nanmedian(zc["depth_z"])))
                print(f"  check vs stored ({zc['gpu']}): median |rel depth diff| {r:.2e}, focal {base['focal_px'][0]:.1f} vs "
                      f"{float(zc['focal_px'][0]):.1f}, |dt| {np.abs(base['cam_trans'] - zc['cam_trans']).max():.2e}", flush=True)
        if i % 20 == 0:
            print(f"  {i}/{len(seqs)} {key[-50:]} base {dt:.2f}s all {dt_all:.2f}s avg {(time.time() - t_start) / (i + 1):.2f}s/seq "
                  f"mem={torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB", flush=True)
    print("[n1_infer] done", flush=True)


if __name__ == "__main__":
    main()
