"""P3 EpiSteer driver: reproduction check, on-line attention mass, known-pose / self-steered depth and pose.

Models: native VGGT-1B and pi3 through eval_nonreg's runners (VGGT crop-mode preprocessing at width 518, pi3 LANCZOS
at width 518 (ETH3D, OOD) / 512 (CO3D); bf16 autocast). Steering: p3_episteer.Steerer.

Datasets
  eth3d   ETH3D high-res, 13 scenes, pi3_kf5 frames (every 5th image), GT depth / cameras at 518x350
          (gt_eval518.npz; intrinsics re-derived per axis, the npz K uses pi3's one-scale rule).
  ood     OOD-real v2 scene twins (TUM + ETH3D SLAM real frames, 4 views at 518x518), --seq_list files.
  canon<deg>[:fill<v>]       A2: FoV canonicalisation to <deg> horizontal (crop / pad with grey level v), depth
                             mapped back; metrics on the hybrid full image and on the overlap (ov_*, also for base)
  win     full-frame TUM / ETH3D SLAM 8-frame windows (p3_build_win.py), --seq_list dev.txt / test.txt.
  items   p2b / p4 item JSON lists (7-Scenes, DTU), --seq_list FILE.json ...
  co3d    CO3D fast-eval subset (10 frames per sequence; GT cameras only, for pose AUC).
Configs (--configs, comma list)
  base                       unmodified forward
  inf                        steering hooks active with sigma = 1e9 at every layer (reproduction check)
  infre                      the same through the reallocation path (explicit fp32 attention)
  ...:re                     reallocation variant (each query keeps its attention mass per view; the bias only
                             redistributes it inside the view)
  ...:a<alpha>               blend the steered heads' output with the original: o + alpha (o_steered - o)
  ...:h<thr>                 steer only heads whose base on-line share (2 patches) exceeds thr (--heads_json)
  gt:s<sigma>:l<l0>[:u<l1>][:seg<r>]   GT cameras (eth3d, ood); seg<r>: depth segment [D/r, D r] from the base pass
                                        (scaled to GT units by the camera-centre Sim(3) scale)
  self:s<sigma>:l<l0>[:u<l1>][:seg<r>][:it<n>]  cameras (and depth) of the previous pass, n rounds (default 1)
Modes
  run     per (sequence, config): depth AbsRel / d1.25 (one median scale per sequence), pose errors vs GT (all
          pairs; AUC@5/15/30 per sequence), runtime; also max |diff| to base for 'inf'.
  attn    per layer x head: cross-view mass of patch queries within 1/2/4 patches of the GT epipolar segment and of
          the GT match (GT depth), with chance rates; configs as in run (base and steered).
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_nonreg as EN
from p3_episteer import (Steerer, seg_dist, match_dist, patch_depth, build_bias, intrinsics_from_local_points,
                         umeyama_scale, centres, PATCH)


# ----------------------------------------------------------------------------- data

def eth3d_items(root, scenes=None):
    for sc in scenes or EN.ETH3D_SCENES:
        gt = np.load(os.path.join(root, sc, "gt_eval518.npz"))
        names = [str(x) for x in gt["names"]]
        ids = list(range(0, len(names), 5))
        W0, H0 = [float(v) for v in gt["full_size"]]
        Hm, Wm = gt["depth"].shape[1:]
        m = max(Wm / W0, Hm / H0)
        Ks = []
        for K in gt["K"][ids].astype(np.float64):
            Kf = K.copy(); Kf[0, 2] += 0.5; Kf[1, 2] += 0.5; Kf[:2] /= m           # full-res, continuous pp
            Kf[0] *= Wm / W0; Kf[1] *= Hm / H0                                      # per-axis resize
            Kf[0, 2] -= 0.5; Kf[1, 2] -= 0.5
            Ks.append(Kf)
        yield {"key": f"eth3d/{sc}", "paths": [os.path.join(root, sc, "images", "custom_undistorted", names[i]) for i in ids],
               "K": np.stack(Ks), "w2c": gt["extrinsics_w2c"][ids].astype(np.float64), "depth": gt["depth"][ids],
               "off": 6.5, "bench": "eth3d"}


def ood_items(lists):
    for f in lists:
        for sd in [l.strip() for l in open(f) if l.strip()]:
            m = json.load(open(os.path.join(sd, "meta.json")))
            K = np.array(m["K"], np.float64)
            w2c = np.stack([np.r_[np.c_[np.array(c["R_cw"]), np.array(c["t_cw"])], [[0, 0, 0, 1]]] for c in m["cams"]])
            D = np.load(os.path.join(sd, "gt_depth.npz"))["depth"].astype(np.float32)
            yield {"key": "ood/" + "/".join(sd.rstrip("/").split("/")[-3:]), "paths": sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png"))),
                   "K": np.stack([K] * len(m["cams"])), "w2c": w2c, "depth": D, "off": 7.0, "bench": "eth3d",
                   "s": m["s"], "src_scene": m["src_scene"]}


def win_items(lists):
    """Full-frame TUM / ETH3D SLAM windows (p3_build_win.py)."""
    for f in lists:
        for sd in [l.strip() for l in open(f) if l.strip()]:
            m = json.load(open(os.path.join(sd, "meta.json")))
            S = len(m["paths"])
            yield {"key": "win/" + os.path.basename(sd), "paths": m["paths"], "K": np.stack([np.array(m["K"])] * S),
                   "w2c": np.array(m["w2c"], np.float64), "off": 6.5, "bench": "eth3d", "src_scene": m["src"],
                   "depth": np.load(os.path.join(sd, "gt_depth.npz"))["depth"].astype(np.float32),
                   "s": round(m["baseline_over_depth"], 3)}


def json_items(files):
    """p2b / p4 item lists (7-Scenes kf40 / rand10, DTU kf5, ...): GT K (at gt_hw, integer pixel-centre convention) and
    GT depth resized (nearest) to the model grid 518 x round(h 518 / w / 14) 14 (the VGGT / pi3 preprocessing of the
    full image). 7-Scenes depth: PNG in mm, 0 / 65535 invalid. DTU: rendered depth (mm) x eroded mask (pi3 dtu.py)."""
    import cv2
    for f in files:
        for it in json.load(open(f)):
            h0, w0 = it["gt_hw"]
            W = 518; H = round(h0 * (W / w0) / 14) * 14
            sx, sy = W / w0, H / h0
            Ks = []
            for K in np.array(it["gt_K"], np.float64):
                K = K.copy(); K[0, 0] *= sx; K[1, 1] *= sy
                K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5; K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
                Ks.append(K)
            E = np.array(it["gt_w2c"], np.float64)
            if E.shape[1] == 3:
                E = np.concatenate([E, np.tile([[[0, 0, 0, 1.0]]], (len(E), 1, 1))], 1)
            D = []
            dk = it["depth"]["kind"]
            for i, df in enumerate(it["depth"]["files"]):
                if dk == "7s":
                    d = cv2.imread(df, cv2.IMREAD_UNCHANGED).astype(np.float32)
                    d[(d == 65535)] = 0; d /= 1000.0
                elif dk == "dtu":
                    d = np.nan_to_num(np.load(df).astype(np.float32), nan=0.0)
                    m = (cv2.imread(it["depth"]["masks"][i], cv2.IMREAD_UNCHANGED) / 255.0 > 0.5).astype(np.float32)
                    if m.ndim == 3:
                        m = m[..., 0]
                    m = cv2.resize(m, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
                    d = d * cv2.erode(m, np.ones((10, 10), np.uint8), iterations=1)
                else:
                    raise ValueError(dk)
                D.append(cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST))
            yield {"key": it["id"], "paths": it["paths"], "K": np.stack(Ks), "w2c": E, "depth": np.stack(D), "off": 6.5,
                   "bench": "eth3d", "src_scene": it.get("group")}


def co3d_items(subset, limit=None):
    sub = json.load(open(subset))
    rows = sub["rows"][:limit] if limit else sub["rows"]
    for r in rows:
        yield {"key": f"co3d/{r['category']}/{r['seq']}", "paths": [os.path.join(sub["image_root"], p) for p in r["filepaths"]],
               "w2c": np.asarray(r["extri_opencv"], np.float64), "K": None, "depth": None, "bench": "co3d",
               "category": r["category"]}


# ----------------------------------------------------------------------------- forward

def forward(runner, name, images):
    """-> dict w2c [S,4,4], K [S,3,3] (model px), off, depth [S,H,W], fwd_s (numpy, float64 cams)."""
    images = images.to(runner.device)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=runner.dtype, enabled=runner.dtype != torch.float32):
        if name == "vggt":
            pred = runner.model(images)
        else:
            pred = runner.model(images[None])
    torch.cuda.synchronize(); dt = time.time() - t0
    if name == "vggt":
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
        ext = ext[0].double().cpu().numpy()
        w2c = np.concatenate([ext, np.tile([[[0, 0, 0, 1.0]]], (len(ext), 1, 1))], 1)
        return {"w2c": w2c, "K": intr[0].double().cpu().numpy(), "off": 7.0, "fwd_s": dt,
                "depth": pred["depth"][0, ..., 0].float().cpu().numpy()}
    c2w = pred["camera_poses"][0].double().cpu().numpy()
    lp = pred["local_points"][0].float()
    return {"w2c": np.linalg.inv(c2w), "K": intrinsics_from_local_points(lp).cpu().numpy(), "off": 6.5, "fwd_s": dt,
            "depth": lp[..., 2].cpu().numpy()}


def canon_paths(item, theta_deg, tmpdir, fill=0):
    """A2 FoV canonicalisation: per frame, centre crop (true FoV wider than theta) or pad (narrower) the original image so
    that its horizontal FoV equals theta, keeping the aspect ratio; written as PNG for the runner's own preprocessing.
    Returns the new paths and the per-frame factor c (canonical half-width / original half-width)."""
    from PIL import Image
    os.makedirs(tmpdir, exist_ok=True)
    W_m = None
    out, cs = [], []
    for i, p in enumerate(item["paths"]):
        im = Image.open(p).convert("RGB")
        if im.size[0] > 4 * 518:                                  # speed: the model input is 518 wide anyway
            im = im.resize((4 * 518, round(im.size[1] * 4 * 518 / im.size[0])), Image.Resampling.LANCZOS)
        W0, H0 = im.size
        K = item["K"][i]
        W_m = W_m or 518
        hfov = 2 * np.arctan(W_m / (2 * K[0, 0]))                  # K at the model resolution (width 518)
        c = np.tan(np.deg2rad(theta_deg) / 2) / np.tan(hfov / 2)
        W1, H1 = int(round(W0 * c)), int(round(H0 * c))
        canvas = Image.new("RGB", (max(W0, W1), max(H0, H1)), (fill, fill, fill))
        canvas.paste(im, ((canvas.size[0] - W0) // 2, (canvas.size[1] - H0) // 2))
        x0, y0 = (canvas.size[0] - W1) // 2, (canvas.size[1] - H1) // 2
        im2 = canvas.crop((x0, y0, x0 + W1, y0 + H1))
        q = os.path.join(tmpdir, f"{i:03d}.png"); im2.save(q)
        out.append(q); cs.append(W1 / W0)
    return out, np.array(cs)


def canon_back(depth_c, cs, hw):
    """Depth [S,h,w] predicted on canonical images -> original model grid hw (nan outside the canonical view):
    original normalised coordinate u maps to u / c in the canonical image (centre-aligned)."""
    import torch.nn.functional as F
    S = depth_c.shape[0]; H, W = hw
    ys, xs = torch.meshgrid(torch.linspace(-1 + 1 / H, 1 - 1 / H, H), torch.linspace(-1 + 1 / W, 1 - 1 / W, W), indexing="ij")
    out = []
    for s in range(S):
        g = torch.stack([xs / cs[s], ys / cs[s]], -1)[None].float()
        d = F.grid_sample(torch.as_tensor(depth_c[s])[None, None].float(), g, mode="bilinear", align_corners=False)[0, 0]
        d[(g[0, ..., 0].abs() > 1) | (g[0, ..., 1].abs() > 1)] = float("nan")
        out.append(d.numpy())
    return np.stack(out)


def parse_cfg(c):
    if c in ("base", "inf", "infre"):
        return {"kind": c}
    p = c.split(":")
    d = {"kind": p[0], "sigma": None, "l0": 0, "l1": None, "seg": None, "it": 1, "re": False, "hthr": None, "alpha": 1.0}
    for t in p[1:]:
        if t == "re": d["re"] = True
        elif t.startswith("h"): d["hthr"] = float(t[1:])
        elif t.startswith("a"): d["alpha"] = float(t[1:])
        elif t.startswith("seg"): d["seg"] = float(t[3:])
        elif t.startswith("s"): d["sigma"] = float(t[1:])
        elif t.startswith("l"): d["l0"] = int(t[1:])
        elif t.startswith("u"): d["l1"] = int(t[1:])
        elif t.startswith("it"): d["it"] = int(t[2:])
        else: raise ValueError(c)
    return d


HEADS_JSON = None


def select_heads(thr):
    """{layer: [heads]} whose base share of cross-view mass within 2 patches of the GT epipolar segment exceeds thr
    (from an attn-mode JSON of the same model, --heads_json)."""
    d = json.load(open(HEADS_JSON))["attn"]["base"]
    out = {}
    for l, a in d.items():
        ef = np.array(a["epi_frac2"]) / np.array(a["n"])
        out[int(l)] = [int(h) for h in np.where(ef > thr)[0]]
    return out


def cams_dist(K, w2c, off, gh, gw, dev, zrange=None):
    return seg_dist(torch.as_tensor(K, dtype=torch.float64, device=dev), torch.as_tensor(w2c, dtype=torch.float64, device=dev),
                    gh, gw, off=off, zrange=zrange)


def zrange_from(depth, gh, gw, r, scale, dev):
    D = patch_depth(depth, gh, gw).to(dev) * scale
    D = torch.where(torch.isfinite(D), D, torch.nanmedian(D))
    return D / r, D * r


def run_cfg(runner, name, st, images, item, cfg, base, gh, gw, dev):
    """One configuration -> prediction dict (and the cameras used for steering)."""
    k = cfg["kind"]
    if k == "base":
        return base
    if k in ("inf", "infre"):
        st.set(build_bias(torch.zeros(1, gh * gw, 1, gh * gw, device=dev).expand(images.shape[0], -1, images.shape[0], -1).contiguous(),
                          1e9, runner.dtype), l0=0, realloc=(k == "infre"), P=gh * gw)
        out = forward(runner, name, images); st.set(None); return out
    prev = base
    for it in range(cfg["it"] if k == "self" else 1):
        if k == "gt":
            K, w2c, off = item["K"], item["w2c"], item["off"]
            scale = umeyama_scale(centres(base["w2c"]), centres(item["w2c"])) if cfg["seg"] else 1.0
        else:
            K, w2c, off, scale = prev["K"], prev["w2c"], prev["off"], 1.0
        zr = zrange_from(prev["depth"], gh, gw, cfg["seg"], scale, dev) if cfg["seg"] else None
        dist = cams_dist(K, w2c, off, gh, gw, dev, zr)
        heads = select_heads(cfg["hthr"]) if cfg["hthr"] is not None else None
        st.set(build_bias(dist, cfg["sigma"], runner.dtype), l0=cfg["l0"], l1=cfg["l1"], realloc=cfg["re"], P=gh * gw, heads=heads,
               alpha=cfg["alpha"])
        prev = forward(runner, name, images)
        st.set(None)
        del dist
    return prev


def metrics(pred, item, base=None):
    row = {"fwd_s": pred["fwd_s"]}
    if item["depth"] is not None:
        gd = item["depth"]
        pd = EN.resize_to(pred["depth"], gd.shape[1:])
        row.update({f"depth_{k}": v for k, v in EN.depth_metrics(pd, gd, gd > 1e-4).items()})
    re_, te_ = EN.rel_pose_errors(pred["w2c"][:, :3], item["w2c"][:, :3])
    row.update(r_err=re_.tolist(), t_err=te_.tolist(), auc5=EN.auc_np(re_, te_, 5) * 100, auc15=EN.auc_np(re_, te_, 15) * 100,
               auc30=EN.auc_np(re_, te_, 30) * 100, rerr_med=float(np.median(re_)), terr_med=float(np.median(te_)))
    if pred.get("K") is not None and item.get("K") is not None:
        fp = np.asarray(pred["K"])[:, [0, 1], [0, 1]].mean(1); fg = np.asarray(item["K"])[:, [0, 1], [0, 1]].mean(1)
        row.update(focal_ratio=float(np.mean(fp / fg)), focal_ratio_v=(fp / fg).tolist(), focal_gt=float(fg.mean()))
    if base is not None:
        row.update(maxdiff_depth_rel=float(np.max(np.abs(pred["depth"] - base["depth"]) / np.abs(base["depth"]).clip(1e-6))),
                   maxdiff_w2c=float(np.max(np.abs(pred["w2c"] - base["w2c"]))))
    return row


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["vggt", "pi3"])
    ap.add_argument("--data", required=True, choices=["eth3d", "ood", "win", "co3d", "items"])
    ap.add_argument("--mode", default="run", choices=["run", "attn"])
    ap.add_argument("--configs", default="base")
    ap.add_argument("--seq_list", nargs="*", default=[])
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp32", action="store_true", help="no bf16 autocast (exact-reproduction check)")
    ap.add_argument("--tmp", default="<scratch_root>/p5/tmp", help="canonicalised images (A2)")
    ap.add_argument("--heads_json", default=None, help="attn-mode JSON for :h<thr> head selection")
    a = ap.parse_args()
    global HEADS_JSON
    HEADS_JSON = a.heads_json

    torch.backends.cuda.matmul.allow_tf32 = False
    runner = (EN.VGGTRunner if a.model == "vggt" else EN.Pi3Runner)()
    if a.fp32:
        runner.dtype = torch.float32
    model = runner.model
    st = Steerer(a.model, model)
    dev = runner.device
    cfgs = [c for c in a.configs.split(",") if c]
    if a.data == "eth3d":
        items = list(eth3d_items(EN.ETH3D_ROOT, a.scenes.split(",") if a.scenes else None))
    elif a.data == "ood":
        items = list(ood_items(a.seq_list))
    elif a.data == "win":
        items = list(win_items(a.seq_list))
    elif a.data == "items":
        items = list(json_items(a.seq_list))
    else:
        items = list(co3d_items(EN.CO3D_SUBSET, a.limit))
    k_, n_ = map(int, a.shard.split("/"))
    items = items[k_::n_]
    if a.limit and a.data != "co3d":
        items = items[:a.limit]
    gpu = torch.cuda.get_device_name(0)
    print(f"[p3_run] model={a.model} data={a.data} mode={a.mode} n={len(items)} cfgs={cfgs} gpu={gpu} "
          f"global_layers={st.n_layers}", flush=True)
    rows, attn = [], {}
    t_start = time.time()
    for n, item in enumerate(items):
        images = runner.load(item["paths"], item["bench"])
        S, _, H, W = images.shape
        gh, gw = H // PATCH, W // PATCH
        if item["depth"] is not None and item["depth"].shape[1:] != (H, W):
            raise ValueError(f"GT depth {item['depth'].shape} vs model image {(H, W)}")
        base = forward(runner, a.model, images)
        if a.mode == "attn":
            Kt = torch.as_tensor(item["K"], dtype=torch.float64, device=dev)
            Et = torch.as_tensor(item["w2c"], dtype=torch.float64, device=dev)
            epi = seg_dist(Kt, Et, gh, gw, off=item["off"])
            mat = match_dist(Kt, Et, patch_depth(item["depth"], gh, gw).to(dev), gh, gw, off=item["off"])
            for c in cfgs:
                st.capture = {"S": S, "P": gh * gw, "epi": epi, "match": mat, "bands": (1, 2, 4), "cap": 64.0}
                st.stats = {}
                st.set(None)                                  # active (capture), no bias
                if c == "base":
                    forward(runner, a.model, images)
                else:
                    cf = parse_cfg(c)
                    assert cf["kind"] == "gt" and cf["seg"] is None and cf["it"] == 1 and not cf["re"]
                    st.set(build_bias(epi, cf["sigma"], runner.dtype), l0=cf["l0"], l1=cf["l1"])
                    forward(runner, a.model, images)
                st.capture = None; st.set(None)
                rec = attn.setdefault(c, {})
                for l, acc in st.stats.items():
                    for kk, v in acc.items():
                        rec.setdefault(f"{l}", {}).setdefault(kk, []).append(v.cpu().numpy())
            del epi, mat
            print(f"  {n}/{len(items)} {item['key']} S={S} {time.time() - t_start:.0f}s", flush=True)
            continue
        for c in cfgs:
            row = {"key": item["key"], "cfg": c, "S": S, **{kk: item[kk] for kk in ("s", "src_scene", "category") if kk in item}}
            if c.startswith("canon"):                       # A2: canon<deg>[:fill<v>]
                tp = c.split(":")
                theta = float(tp[0][5:]); fill = int(next((t[4:] for t in tp if t.startswith("fill")), 0))
                pc, cs = canon_paths(item, theta, os.path.join(a.tmp, f"{os.getpid()}"), fill)
                pr = forward(runner, a.model, runner.load(pc, item["bench"]))
                dmap = canon_back(pr["depth"], cs, (H, W))
                valid = np.isfinite(dmap)
                # the same pixels for base (overlap) and a hybrid full image (base fills the uncovered border,
                # scaled to the canonical prediction on the overlap)
                gd = item["depth"]
                ov = valid & (gd > 1e-4)
                bd = EN.resize_to(base["depth"], (H, W))
                sc = np.nanmedian(dmap[ov] / bd[ov]) if ov.any() else 1.0
                hyb = np.where(valid, dmap, bd * sc)
                mo = EN.depth_metrics(np.where(valid, dmap, 1.0), gd, ov); mb = EN.depth_metrics(bd, gd, ov)
                row.update(canon_c=cs.tolist(), overlap=float(valid.mean()),
                           ov_absrel=mo["absrel"], ov_d125=mo["d125"], ov_base_absrel=mb["absrel"], ov_base_d125=mb["d125"])
                pr["depth"] = hyb; pr["K"] = None                  # predicted K refers to the canonical image
                row.update(metrics(pr, item))
            else:
                cf = parse_cfg(c)
                pred = run_cfg(runner, a.model, st, images, item, cf, base, gh, gw, dev)
                row.update(metrics(pred, item, base if c.startswith("inf") else None))
            rows.append(row)
            msg = f"absrel={row.get('depth_absrel', float('nan')):.4f} " if "depth_absrel" in row else ""
            print(f"  {n}/{len(items)} {item['key']} {c}: {msg}auc5={row['auc5']:.1f} auc30={row['auc30']:.1f} "
                  f"rmed={row['rerr_med']:.2f} tmed={row['terr_med']:.2f}"
                  + (f" maxdiff_d={row['maxdiff_depth_rel']:.2e} maxdiff_w2c={row['maxdiff_w2c']:.2e}" if c.startswith("inf") else ""), flush=True)
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta = {"dtype": str(runner.dtype), "model": a.model, "data": a.data, "mode": a.mode, "cfgs": cfgs, "gpu": gpu, "argv": sys.argv,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "date": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": time.time() - t_start,
            "max_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    if a.mode == "attn":
        out = {c: {l: {kk: np.sum(v, 0).tolist() for kk, v in d.items()} for l, d in rec.items()} for c, rec in attn.items()}
        json.dump({"meta": meta, "attn": out}, open(a.out, "w"))
    else:
        json.dump({"meta": meta, "rows": rows}, open(a.out, "w"))
    print(f"[p3_run] -> {a.out} {meta['wall_s']:.0f}s mem {meta['max_mem_gb']:.1f}GB", flush=True)


if __name__ == "__main__":
    main()
