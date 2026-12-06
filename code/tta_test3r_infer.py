"""TTA baseline: Test3R (Yuan et al., NeurIPS 2025; github.com/nopQAQ/Test3R @ a2eb94bc) on DUSt3R, OOD v2 real-frame twins.

Per window (4 frames; the harness input: run_models.load_views, 512 x 512, dust3r normalisation) three networks, each followed by
DUSt3R's global alignment (GA):
  base : DUSt3R ViT-L/BaseDecoder 512 DPT (ckpt_ext .pth, the Table 3 weights) without prompts, run as ext_models.DUSt3RConf
         (complete symmetric pair graph, pairwise inference batch 32, PointCloudOptimizer, MST init, 300 iterations, lr 0.01,
         cosine; SQPnP guard; conf = im_conf).
  zp   : the same weights with Test3R's deep prompt tokens (24 layers x 32 tokens) at their initial value (zeros), no adaptation.
         Diagnostic only: separates inserting the prompt tokens from the test-time training.
  t3r  : Test3R's own test-time training, code unchanged, default settings of eval/mv_recon/run.sh (7-Scenes): make_pairs_tri on all
         ordered triplets (i, j, k) of the window's frames (4^3 = 64, shuffled by Python's random seeded 42, as launch.py's
         seed_torch(42)); dust3r.inference.inference_ttt: 1 epoch, AdamW lr 1e-5, betas (0.9, 0.95), weight decay 0, accum_iter 2,
         loss mean |X_i^(i,j) - X_i^(i,k)| (view i's point map from the two pairs); only the prompt embeddings train. Prompts are
         reset to zero and the seeds re-set before every window (Test3R adapts per scene; launch.py runs one process per scene).
         Then the adapted model's pairwise inference (batch 1, as launch.py; the prompt code needs batch 1) and the same GA as base.
GA: 'cos' = the harness GA above (primary: only the network differs between conditions); 'lin' = schedule 'linear', as Test3R's
launch.py (sensitivity; base and t3r only).
Self-consistency, before GA, from the 12 pairwise outputs of each network: for every reference view i and unordered pair j < k of the
other views, D = |X_i^(i,j) - X_i^(i,k)| (Test3R's objective on distinct triplets). tri_l1 = mean D (the loss in the network's own
units), tri_rel = mean D / mean(|X_i^(i,j)|, |X_i^(i,k)|) (scale-free); both averaged over the 12 triplets. ga_loss = the GA's final
objective (pairwise point maps vs the aligned global maps).
q (harness measure, harness_report.f1_table): plane residual of frame 0's predicted inverse depth / the scene twin's GT one, central 80 %.
Outputs: <out>/<cond>_<ga>/<key>.npz (run_models format; cam_quats = cam2world quaternion, scalar last; focal_px = GA focal) and
<out>/rows/<key>.json (one row per condition: q, GT relief, self-consistency, timings; plus q of stored base outputs if --check_dirs).
Test3R's dust3r/inference.py imports wandb without using it: a stub module must be on PYTHONPATH (tta_test3r.sbatch).
Usage: tta_test3r_infer.py --repo DIR --seq_list L --out DIR [--shard k/n] [--skip_existing] [--time_limit_s T]
                           [--check_dirs name=DIR ...] [--conds base,zp,t3r]"""
import argparse, copy, json, os, random, sys, time, warnings
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_models import load_views
from analyze_all import plane_resid, central_mask, resize_to

R3D = os.environ.get("R3D_ROOT", "<project_root>")
CKPT = f"{R3D}/ckpt_ext/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
TTT = dict(epoches=1, lr=1e-5, accum_iter=2, prompt=32, seed=42)        # eval/mv_recon/run.sh (7-Scenes), launch.py seed_torch(42)
GA = dict(init="mst", niter=300, lr=0.01)


def import_test3r(repo):
    """Test3R ships a modified dust3r (prompt tokens) and croco ('models' namespace); import those, not the env's pip DUSt3R / CroCo
    (as ext_models._import_cut3r). croco.utils.misc resolves to the env's copy, which is byte-identical (md5 202b821c)."""
    for m in list(sys.modules):
        if m.split(".")[0] in ("dust3r", "croco", "models"):
            del sys.modules[m]
    repo = os.path.abspath(repo)
    sys.path.insert(0, repo)
    import dust3r
    assert os.path.abspath(dust3r.__file__).startswith(repo), dust3r.__file__
    import dust3r.model, dust3r.inference, dust3r.image_pairs, dust3r.cloud_opt
    import dust3r.cloud_opt.init_im_poses as iip
    import models.croco
    assert os.path.abspath(models.croco.__file__).startswith(repo), models.croco.__file__
    from ext_models import _CV2PnPGuard
    if not isinstance(iip.cv2, _CV2PnPGuard):
        iip.cv2 = _CV2PnPGuard(iip.cv2)
    import croco.utils.misc as cm
    return {"dust3r": dust3r.__file__, "models.croco": models.croco.__file__, "croco.utils.misc": cm.__file__,
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "guard": iip.cv2}


def load_dust3r(prompt):
    """dust3r.model.load_model (Test3R copy) on the Table 3 checkpoint; with prompt=True the same architecture string plus Test3R's
    deep prompt (use_prompt=True, is_shallow=False, prompt_size=32). Only 'prompt_embeddings' may be missing from the checkpoint."""
    import dust3r.model as dm
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    args = ck["args"].model.replace("ManyAR_PatchEmbed", "PatchEmbedDust3R")
    if "landscape_only" not in args:
        args = args[:-1] + ", landscape_only=False)"
    else:
        args = args.replace(" ", "").replace("landscape_only=True", "landscape_only=False")
    if prompt:
        args = args[:-1] + f", use_prompt=True, is_shallow=False, prompt_size={TTT['prompt']})"
    net = eval(args, vars(dm))
    s = net.load_state_dict(ck["model"], strict=False)
    assert set(s.missing_keys) <= {"prompt_embeddings"} and not s.unexpected_keys, s
    assert ("prompt_embeddings" in s.missing_keys) == prompt
    return net


def pairwise(model, views, batch_size):
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    imgs = [dict(img=v["img"], idx=i, instance=str(i)) for i, v in enumerate(views)]
    pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        return inference(pairs, model, views[0]["img"].device, batch_size=batch_size, verbose=False)


def adapt(model, views):
    """Test3R's test-time training for one window (functions of the Test3R repo, unchanged)."""
    from dust3r.image_pairs import make_pairs_tri
    from dust3r.inference import inference_ttt
    with torch.no_grad():
        model.prompt_embeddings.zero_()
    random.seed(TTT["seed"]); np.random.seed(TTT["seed"]); torch.manual_seed(TTT["seed"]); torch.cuda.manual_seed_all(TTT["seed"])
    imgs = [dict(img=v["img"], idx=i, instance=str(i)) for i, v in enumerate(views)]
    pairs_tri, idx_tri = make_pairs_tri(imgs, prefilter=None, symmetrize=True)
    with torch.enable_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = inference_ttt(pairs_tri, idx_tri, model, views[0]["img"].device, batch_size=1, epoches=TTT["epoches"],
                              lr=TTT["lr"], accum_iter=TTT["accum_iter"], verbose=False)
    model.eval()
    return model, float(model.prompt_embeddings.detach().abs().mean())


def tri_consistency(i1, i2, pts1):
    """i1, i2: view indices of each pair; pts1 [P, H, W, 3]: pred1 point maps (view i1's points in its own frame).
    Returns (tri_l1, tri_rel, n_triplets) over all i and unordered j < k (j, k != i) present in the pair list."""
    P = {(int(a), int(b)): np.asarray(pts1[n], np.float64) for n, (a, b) in enumerate(zip(i1, i2))}
    V = sorted({k[0] for k in P})
    l1, rel = [], []
    for i in V:
        others = sorted(j for (a, j) in P if a == i)
        for a in range(len(others)):
            for b in range(a + 1, len(others)):
                A, B = P[(i, others[a])], P[(i, others[b])]
                d = np.abs(A - B).mean()
                l1.append(d); rel.append(d / max(0.5 * (np.abs(A).mean() + np.abs(B).mean()), 1e-12))
    return float(np.mean(l1)), float(np.mean(rel)), len(l1)


def consistency_of(out):
    i1 = [int(x) for x in out["view1"]["idx"]]; i2 = [int(x) for x in out["view2"]["idx"]]
    return tri_consistency(i1, i2, out["pred1"]["pts3d"].float().numpy())


def global_align(out, device, schedule):
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
    from scipy.spatial.transform import Rotation
    with torch.enable_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        scene = global_aligner(out, device=device, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
        loss = scene.compute_global_alignment(schedule=schedule, **GA)
    K, c2w, dep = scene.get_intrinsics(), scene.get_im_poses(), scene.get_depthmaps()
    c2w = c2w.detach().cpu().numpy().astype(np.float64)
    return {"depth_z": np.stack([d.detach().cpu().numpy() for d in dep]).astype(np.float32),
            "conf": np.stack([c.detach().cpu().numpy() for c in scene.im_conf]).astype(np.float32),
            "cam_trans": c2w[:, :3, 3].astype(np.float32),
            "cam_quats": Rotation.from_matrix(c2w[:, :3, :3]).as_quat().astype(np.float32),
            "focal_px": K[:, 0, 0].detach().cpu().numpy().astype(np.float32)}, float(loss)


def q_of(depth0, scene_sd):
    """harness_report.f1_table: (q, GT relative relief of the scene twin)."""
    gt = np.load(os.path.join(scene_sd, "gt_depth.npz"))["depth"][0].astype(np.float32)
    h, w = depth0.shape
    gt = resize_to(gt, h, w)
    m = central_mask(h, w) & (gt > 0) & (depth0 > 0)
    rg = plane_resid(1 / gt, m)
    return plane_resid(1 / depth0, m) / max(rg, 1e-9), rg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Test3R checkout (a2eb94bc)")
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--time_limit_s", type=float, default=0, help="stop cleanly when the next window may not fit (0 = no limit)")
    ap.add_argument("--check_dirs", nargs="*", default=[], help="name=DIR of stored base DUSt3R outputs (run_models layout)")
    ap.add_argument("--conds", default="base,zp,t3r")
    a = ap.parse_args()
    t_start = time.time(); dev = "cuda"
    info = import_test3r(a.repo)
    conds = a.conds.split(",")
    gpu = torch.cuda.get_device_name(0)
    print(f"[tta_test3r] gpu={gpu} imports={ {k: v for k, v in info.items() if k != 'guard'} }", flush=True)
    base = load_dust3r(False).to(dev).eval() if "base" in conds else None
    pm = load_dust3r(True).to(dev).eval() if ("zp" in conds or "t3r" in conds) else None
    chk = dict(kv.split("=", 1) for kv in a.check_dirs)
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    rdir = os.path.join(a.out, "rows"); os.makedirs(rdir, exist_ok=True)
    print(f"[tta_test3r] shard={a.shard} n_seq={len(seqs)} conds={conds}", flush=True)
    t_win, n_done = [], 0
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        rf = os.path.join(rdir, key + ".json")
        if a.skip_existing and os.path.exists(rf):
            continue
        el = time.time() - t_start
        if a.time_limit_s and t_win and el + 1.5 * max(t_win) > a.time_limit_s:
            print(f"[tta_test3r] time limit: stopping after {n_done} new windows ({el:.0f} s)", flush=True); break
        t0 = time.time()
        views = load_views(sd, 512, "dust3r", dev)
        scene_sd = sd.replace("/print/", "/scene/")
        meta = json.load(open(os.path.join(sd, "meta.json")))
        rows = {"seq_dir": sd, "key": key, "cls": meta.get("cls"), "s": meta.get("s"), "gpu": gpu, "cond": {}}
        nets = []
        if "base" in conds:
            nets.append(("base", base, 32, ["cos", "lin"], 0.0))
        if "zp" in conds:
            with torch.no_grad():
                pm.prompt_embeddings.zero_()
            nets.append(("zp", pm, 1, ["cos"], 0.0))
        for name, net, bs, gas, t_ad in nets:
            torch.cuda.synchronize(); ta = time.time()
            out = pairwise(net, views, bs); torch.cuda.synchronize(); t_net = time.time() - ta
            rows["cond"].update(run_ga(a, name, out, gas, dev, key, sd, scene_sd, gpu, t_net, t_ad))
        if "t3r" in conds:
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); ta = time.time()
            pm, pmag = adapt(pm, views); torch.cuda.synchronize(); t_ad = time.time() - ta
            ta = time.time(); out = pairwise(pm, views, 1); torch.cuda.synchronize(); t_net = time.time() - ta
            r = run_ga(a, "t3r", out, ["cos", "lin"], dev, key, sd, scene_sd, gpu, t_net, t_ad)
            for v in r.values():
                v["prompt_abs_mean"] = pmag; v["ttt_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            rows["cond"].update(r)
        if "base_cos" in rows["cond"]:
            d0 = np.load(os.path.join(a.out, "base_cos", key + ".npz"))["depth_z"][0]
            for nm, dd in chk.items():
                f = os.path.join(dd, key + ".npz")
                if os.path.exists(f):
                    ref = np.load(f)["depth_z"][0]
                    rows[f"q_{nm}"] = q_of(ref, scene_sd)[0]
                    rows[f"maxrel_{nm}"] = float(np.max(np.abs(d0 - ref) / np.maximum(np.abs(ref), 1e-9)))
        rows["pnp_caught_total"] = info["guard"].n_caught
        rows["t_window_s"] = time.time() - t0
        json.dump(rows, open(rf + ".tmp", "w"), default=float); os.replace(rf + ".tmp", rf)
        t_win.append(rows["t_window_s"]); n_done += 1
        if n_done <= 3 or n_done % 10 == 0:
            q = {c: round(v["q"], 3) for c, v in rows["cond"].items()}
            print(f"  {i + 1}/{len(seqs)} {key[-48:]} {rows['t_window_s']:.1f}s mem={torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB "
                  f"pnp_caught={info['guard'].n_caught}" + (f" q={q}" if os.environ.get("TTA_PRINT_Q") == "1" else ""), flush=True)
    print(f"[tta_test3r] done: {n_done} new windows in {time.time() - t_start:.0f} s", flush=True)


def run_ga(a, name, out, gas, dev, key, sd, scene_sd, gpu, t_net, t_ad):
    l1, rel, ntri = consistency_of(out)
    res = {}
    for g in gas:
        ta = time.time()
        o, gl = global_align(copy.deepcopy(out) if len(gas) > 1 else out, dev, "cosine" if g == "cos" else "linear")
        t_ga = time.time() - ta
        d = os.path.join(a.out, f"{name}_{g}"); os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, key + ".npz"), **o, res=512, runtime_s=t_net + t_ga + t_ad, seq_dir=sd, gpu=gpu)
        q, rg = q_of(o["depth_z"][0], scene_sd)
        res[f"{name}_{g}"] = {"q": q, "rel_gt": rg, "tri_l1": l1, "tri_rel": rel, "n_tri": ntri, "ga_loss": gl,
                              "t_net": t_net, "t_ga": t_ga, "t_adapt": t_ad}
    return res


if __name__ == "__main__":
    main()
