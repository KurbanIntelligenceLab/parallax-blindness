"""T4: counterfactual twin training of VGGT-1B + LoRA with an evidence gate.

Each step sees P twin pairs (a 3D scene and its appearance-identical flat print, same cameras) and
R ordinary replay sequences. Loss:
  L = L_geo(replay) + lambda_twin * mean_pairs[ g * (L_geo(scene) + L_geo(print))
                                               + lambda_dist * (1 - g) * (L_dist(scene) + L_dist(print)) ]
L_geo is the official VGGT objective (camera + depth with the aleatoric confidence term, see
vggt_lora.geometry_loss), computed per sequence. L_dist pulls the student to the frozen base model
(the same network with the LoRA adapters disabled) on depth, pose encoding and log-confidence.
The gate g of a pair comes from the classical homography-vs-fundamental statistic of the SCENE
twin (classical_baseline.stat_pair on frames 0 and N-1): would a 3D scene's parallax be detectable
at this baseline? g ~ 0: the evidence cannot separate the twins, so no geometry penalty, only
distillation (the model keeps its prior); g ~ 1: full GT supervision on both twins. The print's
own statistic cannot serve as the gate (a flat print always looks planar). --gate none sets g = 1
(no-gate ablation); --gate s gates on the evidence level s instead, --gate oracle on the ground-truth
image-plane parallax (oracle_parallax.py; T6 ablations).

R2 (Route 2, 22 Oct): --twins_t7 adds the relief-family twins of relief_twins.py (T7; 'scene' = lam 1, 'print' = the lam'
twin) to the same loss and the same two target rules as v1d_s. s = 0 pairs are image-identical in every frame, so the
--s0_prior rule applies (scene GT on both members, g = 1). For s > 0 the evidence is the GT image-plane flow difference of
the pair (flow_obj_p90: object pixels, last frame; flow_p99 if it is missing; both in px at 518 resolution):
g = sigmoid((ln f - ln flow_tau) / flow_width), the form of the T6 oracle gate (g = 0.5 at 1 px). The (1 - g) branch is the
distillation to the frozen base model, as in v1. --src_frac mixes the v1 and T7 sources per step (default path unchanged).

R2b (23 Oct): --scene_weight w multiplies the twin-loss term (geometry branch and distillation branch) of the SCENE member of every
pair by w; the print member keeps weight 1, the replay term is untouched, and the normaliser (2 * pairs per step) is unchanged, so
w = 2 doubles the weight of the scene members relative to the prints and the replay (default 1.0 = the r2_mix loss, bit-identical).
The T7 gate centre is --flow_tau (r2g2: 2 px instead of 1 px, same width).
"""
import argparse, json, math, os, random, time
T_START = time.time()
import numpy as np
import torch
from vggt_lora import build_vggt, add_lora, param_report, load_seq, collate, geometry_loss, export_full_state_dict


def read_index(paths, id_max=None, id_mean=None):
    """Twin pairs from index_*.jsonl. If pair_diff.jsonl (pair_identity.py) exists next to the index
    and tolerances are given, mark pairs whose two sequences are identical (max and mean |diff| in
    uint8 units within tolerance): the D5 consistency rule gives them g = 0."""
    rows = []
    for p in paths:
        ident = {}
        orc = {}
        po = os.path.join(p, "oracle_parallax.jsonl")                   # GT image-plane parallax (oracle_parallax.py)
        if os.path.exists(po):
            for l in open(po):
                r = json.loads(l)
                orc[r["tag"]] = r.get("par_p90")
        pd = os.path.join(p, "pair_diff.jsonl")
        if id_max is not None and os.path.exists(pd):
            for l in open(pd):
                r = json.loads(l)
                ident[r["tag"]] = r["max_abs"] <= id_max and r["mean_abs"] <= id_mean
        for f in ([p] if p.endswith(".jsonl") else sorted(os.path.join(p, x) for x in os.listdir(p) if x.startswith("index_"))):
            for l in open(f):
                if l.strip():
                    r = json.loads(l)
                    r["identical"] = ident.get(r["tag"], False)
                    r["par_p90"] = orc.get(r["tag"])
                    r["src"] = "v1"
                    rows.append(r)
    return rows


def read_index_t7(paths):
    """R2: relief-family twin pairs (relief_twins.py index_*.jsonl). s = 0 pairs are image-identical in every frame (unit test),
    so identical = True (the v1 prior rule). The gate statistic, flow_obj_p90 (flow_p99 if missing), goes into t_scene, which the
    T7 index leaves empty; a missing statistic stays None and --nan_exclude drops the pair, as in v1."""
    rows = []
    for p in paths:
        for f in ([p] if p.endswith(".jsonl") else sorted(os.path.join(p, x) for x in os.listdir(p) if x.startswith("index_"))):
            for l in open(f):
                if l.strip():
                    r = json.loads(l)
                    st = r.get("flow_obj_p90")
                    if st is None or not np.isfinite(st):
                        st = r.get("flow_p99")
                    r.update(src="t7", identical=bool(r["s"] == 0), par_p90=None,
                             t_scene=(float(st) if st is not None and np.isfinite(st) else None))
                    rows.append(r)
    return rows


def gate_value(row, mode, tau, width, s_tau=0.02, s0_prior=False, flow_tau=1.0, flow_width=0.35):
    if row.get("identical") and s0_prior:
        return 1.0                                                    # prior target on both members (scene GT), see TwinData
    if mode == "none":
        return 1.0                                                    # no-gate ablation: every pair supervised, identical ones too
    if row.get("identical"):
        return 0.0                                                    # gate consistency rule: identical inputs are never supervised apart
    if mode == "s":
        s = row.get("s_achieved", row["s"])
        return 0.0 if s <= 0 else 1.0 / (1.0 + math.exp(-(math.log(s) - math.log(s_tau)) / 0.35))
    if mode == "oracle":                                              # T6: GT parallax, g = 0.5 at a 90th-percentile parallax of 1 px
        p = row.get("par_p90")
        return 0.0 if not p or p <= 0 else 1.0 / (1.0 + math.exp(-(math.log(p) - math.log(1.0)) / 0.35))
    t = row["t_scene"]
    if row.get("src") == "t7":                                        # R2: GT flow-difference gate (t_scene = flow statistic, px)
        if t is None or not np.isfinite(t) or t <= 0:
            return 0.0                                                # no flow evidence: no geometry penalty, distillation only
        return 1.0 / (1.0 + math.exp(-(math.log(t) - math.log(flow_tau)) / flow_width))
    if t is None or not np.isfinite(t):
        return 0.0                                                    # classical test undecided: no penalty
    return 1.0 / (1.0 + math.exp(-(t - tau) / width))


def twin_member_weight(i, P, scene_weight):
    """R2b: loss weight of member i of the batch [scene_1..scene_P, print_1..print_P] (--scene_weight; 1.0 = unchanged loss)."""
    return scene_weight if i < P else 1.0


def draw_pairs(rng, pairs, P, pools=None, s0_frac=None, src_pools=None, src_frac=None):
    """P twin pairs for one step. Default: uniform over all pairs (unchanged). s0_frac: round(P * s0_frac) pairs from the
    s = 0 pool (identical / rotation-only) and the rest from the s > 0 pool (stratified 1:1 for v1d_s, advisor 21 Oct);
    the s > 0 pairs are then reused more often, with fresh augmentation each step. src_frac (R2 mix, needs s0_frac and
    src_pools = {src: (s = 0 pool, s > 0 pool)}): round(P * src_frac) pairs from the T7 pools and the rest from the v1 pools;
    inside each source round(k * s0_frac) pairs come from its s = 0 pool (P = 4: one pair per cell)."""
    if src_frac is not None:
        k_t = int(round(P * src_frac)); out = []
        for src, k in (("v1", P - k_t), ("t7", k_t)):
            a, b = src_pools[src]; k0 = int(round(k * s0_frac))
            out += [a[rng.randrange(len(a))] for _ in range(k0)] + [b[rng.randrange(len(b))] for _ in range(k - k0)]
        return out
    if s0_frac is None:
        return [pairs[rng.randrange(len(pairs))] for _ in range(P)]
    k0 = int(round(P * s0_frac)); a, b = pools
    return [a[rng.randrange(len(a))] for _ in range(k0)] + [b[rng.randrange(len(b))] for _ in range(P - k0)]


class TwinData(torch.utils.data.Dataset):
    """Item = one step's worth of data is assembled in the main loop; here one item = one pair or one
    replay sequence, loaded with vggt_lora.load_seq (numpy)."""
    def __init__(self, pairs, replay, n_steps, P, Rr, seed, s0_prior=False, photo_aug=False, s0_frac=None, src_frac=None):
        self.pairs, self.replay, self.P, self.Rr = pairs, replay, P, Rr
        self.n, self.seed, self.s0_prior, self.photo_aug = n_steps, seed, s0_prior, photo_aug
        self.s0_frac, self.src_frac = s0_frac, src_frac
        self.pools = ([p for p in pairs if p["s"] == 0], [p for p in pairs if p["s"] > 0]) if s0_frac is not None else None
        self.src_pools = {src: ([p for p in pairs if p["src"] == src and p["s"] == 0], [p for p in pairs if p["src"] == src and p["s"] > 0])
                          for src in ("v1", "t7")} if src_frac is not None else None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1000003 + i)
        pr = draw_pairs(rng, self.pairs, self.P, self.pools, self.s0_frac, self.src_pools, self.src_frac)
        rp = [self.replay[rng.randrange(len(self.replay))] for _ in range(self.Rr)] if self.replay else []
        # s0_prior: an identical pair carries no evidence, so both members get the scene twin's GT (the prior
        # answer; images are identical up to rasterisation noise, so the scene sequence stands in for both)
        prn = [load_seq(p["scene_dir"] if (self.s0_prior and p.get("identical")) else p["print_dir"]) for p in pr]
        item = {"pairs": pr, "scene": [load_seq(p["scene_dir"]) for p in pr], "print": prn,
                "replay": [load_seq(r) for r in rp]}
        if self.photo_aug:                                            # D7: same per-frame jitter distribution for every sequence
            from photo_aug import jitter_seq_chw
            arng = np.random.default_rng(self.seed * 7919 + i)
            for k in ["scene", "print", "replay"]:
                for sq in item[k]:
                    sq["images"] = jitter_seq_chw(sq["images"], arng)
        return item


def _identity(x):
    return x


def slice_pred(pred, i):
    out = {}
    for k, v in pred.items():
        if k == "pose_enc_list":
            out[k] = [x[i:i + 1] for x in v]
        elif torch.is_tensor(v) and v.dim() >= 2:
            out[k] = v[i:i + 1]
    return out


def slice_batch(b, i):
    return {k: v[i:i + 1] for k, v in b.items()}


def distill_loss(sp, tp, mask):
    """L1 to the frozen base model: depth (valid pixels), pose encoding (all stages' final), log conf."""
    m = mask[..., None].float()
    ld = ((sp["depth"] - tp["depth"]).abs() * m).sum() / m.sum().clamp(min=1)
    lp = (sp["pose_enc"] - tp["pose_enc"]).abs().mean()
    lc = ((sp["depth_conf"].clamp(min=1e-6).log() - tp["depth_conf"].clamp(min=1e-6).log()).abs() * mask.float()).sum() / mask.float().sum().clamp(min=1)
    return ld + lp + 0.1 * lc, {"dist_depth": ld.detach(), "dist_pose": lp.detach(), "dist_logconf": lc.detach()}


LAM_BINS = [("<-1", -1e9, -1.0), ("[-1,-0.5)", -1.0, -0.5), ("[-0.5,0)", -0.5, 0.0), ("0", 0.0, 1e-9), ("(0,0.5)", 1e-9, 0.5),
            ("[0.5,1)", 0.5, 1.0), ("(1,1.5)", 1.0, 1.5), ("[1.5,2)", 1.5, 2.0), (">=2", 2.0, 1e9)]


def lam_bin(lam):
    for name, lo, hi in LAM_BINS:
        if lo <= lam < hi:
            return name
    return ">=2"


def gate_report(ds, n_steps):
    """R2: one epoch of the sampler (the first n_steps steps of the real run: same RNG stream, no images loaded). Per source, T7 family,
    T7 lam' bin and s: draws, share with g > 0.5 (gate open) and mean g. s = 0 identical pairs have g = 1 by the prior rule
    (scene GT on both members), not by evidence."""
    acc = {}
    for i in range(n_steps):
        rng = random.Random(ds.seed * 1000003 + i)
        for p in draw_pairs(rng, ds.pairs, ds.P, ds.pools, ds.s0_frac, ds.src_pools, ds.src_frac):
            keys = {"src_s": f"{p['src']}|s={p['s']:g}"}
            if p["src"] == "t7":
                keys["fam_s"] = f"{p['family']}|s={p['s']:g}"
                keys["lam_s"] = f"{lam_bin(p['lam'])}|s={p['s']:g}"
            for kind, key in keys.items():
                a_ = acc.setdefault(kind, {}).setdefault(key, [0, 0, 0.0])
                a_[0] += 1; a_[1] += int(p["g"] > 0.5); a_[2] += p["g"]
    return {"n_steps": n_steps, "pairs_per_step": ds.P,
            **{kind: {k: {"n": v[0], "open": round(v[1] / v[0], 3), "g_mean": round(v[2] / v[0], 3)} for k, v in sorted(d.items())}
               for kind, d in acc.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twins", nargs="+", default=[], help="twin roots (dirs with index_*.jsonl) or jsonl files")
    ap.add_argument("--twins_t7", nargs="+", default=[], help="R2: relief-family twin roots (relief_twins.py); gated on the GT flow difference")
    ap.add_argument("--replay", default=None, help="text file, one replay sequence dir per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--pairs_per_step", type=int, default=4)
    ap.add_argument("--replay_per_step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lambda_twin", type=float, default=1.0)
    ap.add_argument("--lambda_dist", type=float, default=1.0, help="weight of the distillation term on the (1 - g) branch")
    ap.add_argument("--gate", default="classical", choices=["classical", "none", "s", "oracle"])
    ap.add_argument("--gate_tau", type=float, required=True, help="classical statistic at g = 0.5 (from the print null distribution)")
    ap.add_argument("--gate_width", type=float, required=True)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_minutes", type=float, default=None, help="stop and save after this wall-clock budget")
    ap.add_argument("--exclude_volumes", default="", help="comma list of Hypersim volumes kept out of training (val split)")
    ap.add_argument("--identical_max", type=float, default=None, help="pair counts as identical if max |diff| (uint8) <= this ...")
    ap.add_argument("--identical_mean", type=float, default=None, help="... and mean |diff| <= this")
    ap.add_argument("--s0_prior", action="store_true", help="identical pairs: both members supervised with the scene GT (prior answer)")
    ap.add_argument("--gate_stat_file", nargs="*", default=None, help="classical_stats.py jsonl(s); gate on --gate_stat_key of the scene twin")
    ap.add_argument("--gate_stat_key", default="t_med", choices=["t_med", "t_p90", "off_plane"])
    ap.add_argument("--photo_aug", action="store_true", help="per-frame gain/gamma/blur-sharpen jitter, all sequences (D7)")
    ap.add_argument("--exclude_scenes_file", default=None, help="scene names to drop from twins and replay (pose-QC list)")
    ap.add_argument("--noise_jpeg", action="store_true", help="with --photo_aug: + fresh per-frame noise and JPEG re-encode")
    ap.add_argument("--s0_frac", type=float, default=None, help="stratified twin sampling: this share of each step's pairs from the s = 0 pool (default: uniform)")
    ap.add_argument("--nan_exclude", action="store_true", help="drop pairs whose classical statistic is NaN from the twin loss (D5, v1d on)")
    ap.add_argument("--flow_tau", type=float, default=1.0, help="R2 T7 gate: flow statistic (px, 518 resolution) at g = 0.5")
    ap.add_argument("--flow_width", type=float, default=0.35, help="R2 T7 gate: width of the logistic in ln(px)")
    ap.add_argument("--src_frac", type=float, default=None, help="R2 mix: this share of each step's pairs from --twins_t7, the rest from --twins (needs --s0_frac, which then applies inside each source)")
    ap.add_argument("--scene_weight", type=float, default=1.0, help="R2b: loss weight of the scene member of every twin pair (geometry and distillation terms); print members and replay keep weight 1 (default 1.0 = r2_mix)")
    ap.add_argument("--gate_report", action="store_true", help="R2: write gate_report.json (one sampler epoch, no images) and train on")
    ap.add_argument("--gate_report_only", action="store_true", help="R2: write gate_report.json and exit before the model is built (no GPU needed)")
    ap.add_argument("--no_save", action="store_true", help="smoke test: never write checkpoints")
    a = ap.parse_args()
    if not a.twins and not a.twins_t7:
        ap.error("give --twins and/or --twins_t7")
    if a.src_frac is not None and (a.s0_frac is None or not a.twins or not a.twins_t7):
        ap.error("--src_frac needs --s0_frac and both --twins and --twins_t7")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = "cuda"
    if a.noise_jpeg:
        import photo_aug
        photo_aug.NOISE_JPEG = True                                   # inherited by the DataLoader workers (fork)
    excl = {v for v in a.exclude_volumes.split(",") if v}
    xs = {l.strip() for l in open(a.exclude_scenes_file) if l.strip()} if a.exclude_scenes_file else set()   # pose-QC
    pairs = [r for r in read_index(a.twins, a.identical_max, a.identical_mean) + read_index_t7(a.twins_t7)
             if r["volume"] not in excl and r["src_scene"] not in xs]
    if a.gate_stat_file:                                              # D5-A: gate on the selected classical statistic
        st = {}
        for f in a.gate_stat_file:
            for l in open(f):
                x = json.loads(l); st[x["seq_dir"]] = x.get(a.gate_stat_key)
        for r in pairs:
            if r["src"] != "v1":
                continue                                              # T7 rows keep their own flow statistic in t_scene
            r["t_scene_median"] = r["t_scene"]
            r["t_scene"] = st.get(r["scene_dir"])
    replay = [l.strip() for l in open(a.replay) if l.strip()] if a.replay else []
    replay = [r for r in replay if os.path.basename(r.rstrip("/"))[3:6] not in excl and os.path.basename(r.rstrip("/"))[:10] not in xs]
    n_nan = sum(1 for r in pairs if not r.get("identical") and (r["t_scene"] is None or not np.isfinite(r["t_scene"])))
    if a.nan_exclude:
        pairs = [r for r in pairs if r.get("identical") or (r["t_scene"] is not None and np.isfinite(r["t_scene"]))]
    for r in pairs:
        r["g"] = gate_value(r, a.gate, a.gate_tau, a.gate_width, s0_prior=a.s0_prior, flow_tau=a.flow_tau, flow_width=a.flow_width)
    g_all = np.array([r["g"] for r in pairs])
    if a.gate_report or a.gate_report_only:                           # R2: gate-open rates for one epoch of the real sampler (no images)
        ds0 = TwinData(pairs, [], a.steps, a.pairs_per_step, a.replay_per_step, a.seed, a.s0_prior, False, a.s0_frac, a.src_frac)
        rep = {**gate_report(ds0, int(math.ceil(len(pairs) / a.pairs_per_step))), "n_pairs": len(pairs),
               "n_pairs_by_src": {s_: sum(1 for r in pairs if r["src"] == s_) for s_ in ("v1", "t7")},
               "flow_tau": a.flow_tau, "flow_width": a.flow_width}
        json.dump(rep, open(os.path.join(a.out, "gate_report.json"), "w"), indent=1)
        print(json.dumps({"gate_report": {k: v for k, v in rep.items() if k in ("n_steps", "n_pairs", "n_pairs_by_src", "src_s")}}), flush=True)
        if a.gate_report_only:
            return
    cfg = {**vars(a), "n_pairs": len(pairs), "n_replay": len(replay), "g_mean": float(g_all.mean()),
           "g_frac_lt_0.1": float((g_all < 0.1).mean()), "g_frac_gt_0.9": float((g_all > 0.9).mean()),
           "volumes_train": sorted({r["volume"] for r in pairs}), "volumes_excluded": sorted(excl),
           "n_identical_pairs": int(sum(r["identical"] for r in pairs)), "n_nan_stat_pairs": n_nan, "nan_excluded": bool(a.nan_exclude), "s0_frac": a.s0_frac, "n_pool_s0": sum(1 for r in pairs if r["s"] == 0), "n_pool_spos": sum(1 for r in pairs if r["s"] > 0),
           "n_pairs_by_src": {s_: sum(1 for r in pairs if r["src"] == s_) for s_ in ("v1", "t7")},
           "s0_prior": bool(a.s0_prior), "n_scenes_excluded_poseqc": len(xs),
           "identical_pairs_by_s": {str(s_): int(sum(r["identical"] for r in pairs if r["s"] == s_)) for s_ in sorted({r["s"] for r in pairs})},
           "gpu": torch.cuda.get_device_name(0)}
    pm = add_lora(build_vggt(), r=a.rank).to(dev)
    net = pm.base_model.model
    cfg.update(param_report(pm))
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in cfg.items() if k != "volumes_train"}), flush=True)

    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    warm = max(1, int(0.05 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, i - warm) / max(1, a.steps - warm)))))
    dl = torch.utils.data.DataLoader(TwinData(pairs, replay, a.steps, a.pairs_per_step, a.replay_per_step, a.seed, a.s0_prior, a.photo_aug, a.s0_frac, a.src_frac),
                                     batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=2, persistent_workers=True,
                                     collate_fn=_identity)                # keep numpy (no default tensor conversion)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    net.train(); t0 = time.time()
    for step, item in enumerate(dl):
        P = len(item["pairs"])
        tw = collate(item["scene"] + item["print"], dev)                # [scene_1..P, print_1..P]
        g = torch.tensor([r["g"] for r in item["pairs"]] * 2, device=dev)
        with torch.no_grad(), pm.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
            tp = net(images=tw["images"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sp = net(images=tw["images"])
        l_twin, parts = 0.0, {"geo": 0.0, "dist": 0.0}
        for i in range(2 * P):
            spi, bi = slice_pred(sp, i), slice_batch(tw, i)
            lg = geometry_loss(spi, bi)["objective"] if g[i] > 1e-3 else torch.zeros((), device=dev)
            ld, _ = distill_loss(spi, slice_pred(tp, i), bi["point_masks"]) if g[i] < 1 - 1e-3 else (torch.zeros((), device=dev), None)
            w_i = twin_member_weight(i, P, a.scene_weight)               # R2b: 1.0 for every member unless --scene_weight is set
            l_twin = l_twin + w_i * (g[i] * lg) + w_i * (a.lambda_dist * (1 - g[i]) * ld)
            parts["geo"] += float(lg) / (2 * P); parts["dist"] += float(ld) / (2 * P)
        loss = a.lambda_twin * l_twin / (2 * P)
        if item["replay"]:
            rb = collate(item["replay"], dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rp = net(images=rb["images"])
            lr_ = geometry_loss(rp, rb)
            loss = loss + lr_["objective"]
            parts["replay"] = float(lr_["objective"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step()
        rec = {"step": step + 1, "loss": float(loss), **parts, "g_mean": float(g[:P].mean()), "grad_norm": gn,
               "lr": sched.get_last_lr()[0], "sec": time.time() - t0, "mem_GB": torch.cuda.max_memory_allocated() / 2**30}
        if a.twins_t7:
            rec["n_t7"] = sum(1 for r in item["pairs"] if r["src"] == "t7")
        log.write(json.dumps(rec) + "\n")
        if step % 20 == 0:
            log.flush(); print(json.dumps(rec), flush=True)
        out_of_time = a.max_minutes is not None and (time.time() - T_START) > a.max_minutes * 60
        if not a.no_save and ((step + 1) % a.save_every == 0 or step + 1 == a.steps or out_of_time):
            pm.save_pretrained(os.path.join(a.out, f"lora_step{step + 1}"))
            export_full_state_dict(pm, os.path.join(a.out, f"vggt_merged_step{step + 1}.pt"))
            print(f"saved step {step + 1}", flush=True)
        if out_of_time:
            print(f"time budget reached at step {step + 1}", flush=True)
            break
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
