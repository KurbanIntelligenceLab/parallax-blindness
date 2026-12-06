"""P3 fallback: camera-token inversion (training-free pose conditioning by optimising tokens, weights frozen).

Given known cameras, optimise an additive offset to the special tokens of every frame at the input of global layer l
(VGGT: the camera token, optionally also the 4 registers; pi3: its 5 registers, pi3 has no camera token) for a few
Adam steps, until the model's own camera head outputs the known relative poses (and, for VGGT, the known field of
view). Then read every head of that final forward pass. The idea: the model's internal camera hypothesis feeds the
later layers and the dense heads, so forcing it to the truth may let the later layers use consistent geometry.

Loss (scale-free): relative poses to frame 0, R_j R_0^T (Frobenius) and t_j - R_rel t_0 normalised by its mean norm,
for predicted and GT; VGGT also the FoV (radians). Data, metrics and outputs as p3_run.py (rows per config).
Configs: base | inv:l<l>:n<steps>[:lr<lr>][:all][:noise<deg>][:K][:Konly] (Konly: intrinsics only, no pose term;
VGGT: FoV, pi3: focal + principal point from its local points; kscale<f>: control, focal target x f; kself: control, the model's own pass-1 intrinsics as target; fonly: pi3
focal terms only; kmean: GT-free, target = the mean of the model's own per-frame intrinsics (one shared camera)) (all: every special token, else VGGT camera token
only; noise: control, target cameras perturbed by deg; K: pi3 also matches the intrinsics implied by its local points) | rnd:l<l>:n0:mag<m>[:all] (control: random offset of
per-token norm m, no optimisation).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_nonreg as EN
import p3_run as PR
from p3_episteer import N_SPECIAL, PATCH, intrinsics_from_local_points


def pred_cams(name, runner, images, pred):
    """-> w2c [S,4,4] torch float32 (differentiable), fov [S,2] (VGGT) or None."""
    if name == "vggt":
        pe = pred["pose_enc"][0].float()                                      # [S, 9]: T, quat (xyzw), fov_h, fov_w
        from vggt.utils.rotation import quat_to_mat
        R = quat_to_mat(pe[:, 3:7]); t = pe[:, :3]
        w2c = torch.zeros(len(pe), 4, 4, device=pe.device); w2c[:, :3, :3] = R; w2c[:, :3, 3] = t; w2c[:, 3, 3] = 1
        return w2c, pe[:, 7:9]
    c2w = pred["camera_poses"][0].float()
    R = c2w[:, :3, :3].transpose(1, 2); t = -(R @ c2w[:, :3, 3:])[..., 0]
    w2c = torch.zeros_like(c2w); w2c[:, :3, :3] = R; w2c[:, :3, 3] = t; w2c[:, 3, 3] = 1
    return w2c, None


def pi3_intr(lp):
    """pi3 local points [S,H,W,3] -> (fx, fy, cx, cy) [S, 4], differentiable LS fit (integer pixel convention)."""
    S, H, W, _ = lp.shape
    v, u = torch.meshgrid(torch.arange(H, device=lp.device, dtype=torch.float32),
                          torch.arange(W, device=lp.device, dtype=torch.float32), indexing="ij")
    Z = lp[..., 2].clamp_min(1e-6)
    out = []
    for s in range(S):
        x = (lp[s, ..., 0] / Z[s]).reshape(-1); y = (lp[s, ..., 1] / Z[s]).reshape(-1)
        r = []
        for a, t in ((x, u.reshape(-1)), (y, v.reshape(-1))):
            am, tm = a.mean(), t.mean()
            f = ((a - am) * (t - tm)).sum() / ((a - am) ** 2).sum().clamp_min(1e-12)
            r += [f, tm - f * am]
        out.append(torch.stack([r[0], r[2], r[1], r[3]]))
    return torch.stack(out)


def rel(w2c):
    R0, t0 = w2c[0, :3, :3], w2c[0, :3, 3]
    Rr = w2c[1:, :3, :3] @ R0.T
    tr = w2c[1:, :3, 3] - (Rr @ t0[:, None])[..., 0]
    return Rr, tr / tr.norm(dim=-1).mean().clamp_min(1e-8)


def pose_loss(w2c, fov, gt_w2c, gt_fov):
    Rp, tp = rel(w2c); Rg, tg = rel(gt_w2c)
    L = ((Rp - Rg) ** 2).sum((1, 2)).mean() + ((tp - tg) ** 2).sum(-1).mean()
    if fov is not None and gt_fov is not None:
        L = L + ((fov - gt_fov) ** 2).sum(-1).mean()
    return L


def run_model(name, runner, images):
    with torch.amp.autocast("cuda", dtype=runner.dtype):
        return runner.model(images) if name == "vggt" else runner.model(images[None])


def to_np(name, runner, images, pred):
    """Same output dict as p3_run.forward from a prediction."""
    if name == "vggt":
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"].detach(), images.shape[-2:])
        ext = ext[0].double().cpu().numpy()
        return {"w2c": np.concatenate([ext, np.tile([[[0, 0, 0, 1.0]]], (len(ext), 1, 1))], 1),
                "K": intr[0].double().cpu().numpy(), "off": 7.0, "depth": pred["depth"][0, ..., 0].detach().float().cpu().numpy()}
    c2w = pred["camera_poses"][0].detach().double().cpu().numpy()
    lp = pred["local_points"][0].detach().float()
    return {"w2c": np.linalg.inv(c2w), "K": intrinsics_from_local_points(lp).cpu().numpy(), "off": 6.5,
            "depth": lp[..., 2].cpu().numpy()}


def invert(name, runner, images, item, layer, steps, lr, all_special, rnd_mag=None, noise_deg=0.0, seed=0, use_k=False,
           target=None, use_fov=True, k_only=False, kscale=1.0, kself=False, fonly=False, ppshift=0.0, kmean=False):
    """target: None (GT cameras), 'shuf' (GT cameras assigned to the wrong frames: frames 1..S-1 permuted cyclically),
    or 'self' (the model's own base cameras: a do-nothing control)."""
    """rnd_mag: control, no optimisation, a random offset with this per-token norm. noise_deg: control, invert to GT
    cameras whose rotations are perturbed by a random rotation of this angle (and translations by the same angle)."""
    model = runner.model
    S = images.shape[0]
    blk = model.aggregator.global_blocks[layer] if name == "vggt" else model.decoder[2 * layer + 1]
    ns = (N_SPECIAL if all_special else 1) if name == "vggt" else N_SPECIAL
    C = blk.norm1.normalized_shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    if rnd_mag is not None:
        d0 = torch.randn(S, ns, C, generator=g)
        d0 = d0 / d0.norm(dim=-1, keepdim=True) * rnd_mag
        delta = d0.to(runner.device).requires_grad_(True)
        steps = 0
    else:
        delta = torch.zeros(S, ns, C, device=runner.device, requires_grad=True)
    gh, gw = images.shape[-2] // PATCH, images.shape[-1] // PATCH
    T = N_SPECIAL + gh * gw

    def hook(mod, args):
        x = args[0]
        x = x.view(x.shape[0], S, T, C)
        x = torch.cat([x[:, :, :ns] + delta[None].to(x.dtype), x[:, :, ns:]], 2).view(x.shape[0], S * T, C)
        return (x,) + tuple(args[1:])

    h = blk.register_forward_pre_hook(hook)
    gt = torch.as_tensor(item["w2c"], dtype=torch.float32, device=runner.device).clone()
    if target == "shuf" and S > 2:
        gt[1:] = torch.roll(gt[1:], 1, 0)
    elif target == "self":
        with torch.no_grad():
            gt = pred_cams(name, runner, images, run_model(name, runner, images))[0].detach()
    if noise_deg > 0:
        from scipy.spatial.transform import Rotation as Rot
        rng = np.random.default_rng(seed)
        for j in range(1, S):
            ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
            dR = torch.as_tensor(Rot.from_rotvec(np.deg2rad(noise_deg) * ax).as_matrix(), dtype=torch.float32, device=runner.device)
            C_ = -(gt[j, :3, :3].T @ gt[j, :3, 3])
            ax2 = rng.normal(size=3); ax2 /= np.linalg.norm(ax2)
            dT = torch.as_tensor(Rot.from_rotvec(np.deg2rad(noise_deg) * ax2).as_matrix(), dtype=torch.float32, device=runner.device)
            C0 = -(gt[0, :3, :3].T @ gt[0, :3, 3])
            C_ = C0 + dT @ (C_ - C0)                                  # baseline direction rotated about camera 0
            gt[j, :3, :3] = dR @ gt[j, :3, :3]
            gt[j, :3, 3] = -(gt[j, :3, :3] @ C_)
    gt_fov = None
    if name == "vggt" and item["K"] is not None and use_fov:
        H, W = images.shape[-2:]
        K = torch.as_tensor(item["K"], dtype=torch.float32, device=runner.device).clone()
        K[:, :2, :2] *= kscale                         # control: a wrong focal target
        gt_fov = torch.stack([2 * torch.atan(H / 2 / K[:, 1, 1]), 2 * torch.atan(W / 2 / K[:, 0, 0])], -1)
    gt_k = None
    if name == "pi3" and use_k and item["K"] is not None:
        Kg = torch.as_tensor(item["K"], dtype=torch.float32, device=runner.device)
        Kg = Kg.clone(); Kg[:, :2, :2] *= kscale
        Kg[:, 0, 2] += ppshift * images.shape[-1]; Kg[:, 1, 2] += ppshift * images.shape[-2]   # control: wrong pp
        gt_k = torch.stack([Kg[:, 0, 0], Kg[:, 1, 1], Kg[:, 0, 2] - (item["off"] - 6.5), Kg[:, 1, 2] - (item["off"] - 6.5)], -1)
    if kmean:                                          # GT-free: one shared camera, the mean of the model's own
        with torch.no_grad():                          # per-frame pass-1 intrinsics as the target for every frame
            p0 = run_model(name, runner, images)
            if name == "vggt":
                f0 = pred_cams(name, runner, images, p0)[1].detach()
                gt_fov = f0.mean(0, keepdim=True).expand_as(f0).clone()
            else:
                k0 = pi3_intr(p0["local_points"][0].float()).detach()
                gt_k = k0.mean(0, keepdim=True).expand_as(k0).clone()
            del p0
    if kself:                                          # control: the model's own pass-1 intrinsics as the target
        with torch.no_grad():
            p0 = run_model(name, runner, images)
            if gt_fov is not None:
                gt_fov = pred_cams(name, runner, images, p0)[1].detach().clone()
            if gt_k is not None:
                gt_k = pi3_intr(p0["local_points"][0].float()).detach()
            del p0
    kw = torch.ones(4, device=runner.device)
    if fonly:
        kw[2:] = 0                                     # pi3: focal terms only, principal point free
    opt = torch.optim.Adam([delta], lr=lr)
    hist = []
    try:
        for it in range(steps + 1):
            pred = run_model(name, runner, images)
            w2c, fov = pred_cams(name, runner, images, pred)
            if k_only:                                 # intrinsics only (A1): VGGT FoV term, pi3 K term below
                L = ((fov - gt_fov) ** 2).sum(-1).mean() if gt_fov is not None else w2c.sum() * 0
            else:
                L = pose_loss(w2c, fov, gt, gt_fov)
            if gt_k is not None:                       # pi3: intrinsics implied by the local points
                kp = pi3_intr(pred["local_points"][0].float())
                L = L + ((((kp - gt_k) / gt_k[:, :1]) ** 2) * kw).sum(-1).mean()
            hist.append(float(L))
            if it == steps:
                break
            opt.zero_grad(); L.backward(); opt.step()
            del pred
    finally:
        h.remove()
    out = to_np(name, runner, images, pred)
    out["loss"] = hist
    out["delta_norm"] = float(delta.detach().norm(dim=-1).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["vggt", "pi3"])
    ap.add_argument("--data", required=True, choices=["eth3d", "ood", "win", "items"])
    ap.add_argument("--configs", default="base,inv:l12:n30")
    ap.add_argument("--seq_list", nargs="*", default=[])
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runner = (EN.VGGTRunner if a.model == "vggt" else EN.Pi3Runner)()
    for p in runner.model.parameters():
        p.requires_grad_(False)
    if a.data == "eth3d":
        items = list(PR.eth3d_items(EN.ETH3D_ROOT, a.scenes.split(",") if a.scenes else None))
    elif a.data == "ood":
        items = list(PR.ood_items(a.seq_list))
    elif a.data == "items":
        items = list(PR.json_items(a.seq_list))
    else:
        items = list(PR.win_items(a.seq_list))
    k_, n_ = map(int, a.shard.split("/"))
    items = items[k_::n_][:a.limit] if a.limit else items[k_::n_]
    print(f"[p3_invert] {a.model} {a.data} n={len(items)} cfgs={a.configs} gpu={torch.cuda.get_device_name(0)}", flush=True)
    rows, t0 = [], time.time()
    for n, item in enumerate(items):
        images = runner.load(item["paths"], item["bench"]).to(runner.device)
        for c in a.configs.split(","):
            ts = time.time()
            if c == "base":
                with torch.no_grad():
                    pred = to_np(a.model, runner, images, run_model(a.model, runner, images))
            else:
                p = c.split(":")
                layer = int(p[1][1:]); steps = int(p[2][1:])
                lr = float(next((t[2:] for t in p if t.startswith("lr")), 0.02))
                mag = next((float(t[3:]) for t in p if t.startswith("mag")), None)
                noise = next((float(t[5:]) for t in p if t.startswith("noise")), 0.0)
                pred = invert(a.model, runner, images, item, layer, steps, lr, "all" in p,
                              rnd_mag=mag if p[0] == "rnd" else None, noise_deg=noise, use_k=("K" in p or "Konly" in p),
                              k_only="Konly" in p, kself="kself" in p, fonly="fonly" in p, kmean="kmean" in p,
                              ppshift=float(next((t[7:] for t in p if t.startswith("ppshift")), 0.0)), kscale=float(next((t[6:] for t in p if t.startswith("kscale")), 1.0)),
                              target="shuf" if "shuf" in p else ("self" if "self" in p else None),
                              use_fov="nofov" not in p)
            pred["fwd_s"] = time.time() - ts
            row = {"key": item["key"], "cfg": c, "S": images.shape[0], **{kk: item[kk] for kk in ("s", "src_scene") if kk in item}}
            row.update(PR.metrics(pred, item))
            if "loss" in pred:
                row.update(loss0=pred["loss"][0], loss1=pred["loss"][-1], delta_norm=pred["delta_norm"])
            rows.append(row)
            print(f"  {n}/{len(items)} {item['key']} {c}: absrel={row.get('depth_absrel', float('nan')):.4f} auc5={row['auc5']:.1f} "
                  f"auc30={row['auc30']:.1f} rmed={row['rerr_med']:.2f} tmed={row['terr_med']:.2f}"
                  + (f" loss {row['loss0']:.4f}->{row['loss1']:.4f} |d|={row['delta_norm']:.2f}" if "loss0" in row else "")
                  + f" {row['fwd_s']:.1f}s", flush=True)
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"meta": {"model": a.model, "data": a.data, "argv": sys.argv, "gpu": torch.cuda.get_device_name(0),
                        "slurm_job": os.environ.get("SLURM_JOB_ID"), "wall_s": time.time() - t0}, "rows": rows}, open(a.out, "w"))
    print(f"[p3_invert] -> {a.out} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
