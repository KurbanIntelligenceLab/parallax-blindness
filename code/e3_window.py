"""E3: window length (2 / 4 / 8 frames) under the frozen RBA-select rule + K2 (robustness analysis, no re-selection).

Mock review R1 weakness 3 / question (b): the deviance LR0 = 2 dHuber / sigma^2 sums over points x frames, so tau = 5000 (picked on
4-frame windows) may be tied to the window length. This module builds the 2- and 8-frame inputs for a fixed, seeded subset of the
OOD v2 test twins (processed copy, h2s2) and extracts the decision-free fields; e3_eval.py applies the unchanged rule.

  2 frames (nf = 1): frames 0 and 3 of the stored processed 4-frame twins, PNG bytes copied (same endpoint, so the same s); GT depth and
                     the per-frame meta fields subset to [0, 3].
  8 frames (nf = 7): gen_twins.make_traj_pair(n_frames=8) for the same recording, reference frame and level, with the stored per-pair
                     seed and the per-recording rng state replayed exactly as gen_twins.py main consumed it (so frame 0 and its noise are
                     identical to the 4-frame twin; targets s*z_med*k/7, the endpoint target equals the 4-frame one); then the locked
                     eval processing (eval_renoise / photo_aug.eval_denoise_renoise, NL-means h 2 + fresh noise 2/255) seeded with the
                     4-frame raw path, so the processed frame 0 is pixel-identical too. gen_twins.py itself is not changed; with
                     --nf 4 --check the wrapper must reproduce the stored 4-frame twins and their processed copy bit for bit.
  rotation control:  f1_rotctrl (Hypersim pure rotations 2/5/10/20 deg, raw copy as in the 4-frame run): 2 frames = frames 0 and 3;
                     8 frames = stim_f1_print.make_sequence(n_frames=8, seed 17, rot_only_deg) (needs the GPU renderer), the same total
                     rotation at the last frame; --nf 4 --check reproduces the stored sequences.

Subcommands (python e3_window.py <cmd> ...):
  subset   --report R --raw_lists A B --rot_list L --out subset.json [--per_cell 90 --rot_frames 80 --seed 0]
  nf2      --subset subset.json --root E/stim/nf2 --lists E/lists [--smoke N]
  traj     --subset subset.json --root E/stim/nf8 --nf 8 [--check] [--smoke N] [--workers W] [--rec_shard k/n]
  rot      --subset subset.json --root E/stim/rot8 --frames DIR --nf 8 [--check] [--smoke N]
  rows     --which nf4|rot4|nf8|rot8 --subset subset.json --lists E/lists [--root E/stim/nf8] [--smoke N]   row files + sequence lists
  extract  --rows rows.jsonl --base_dir D --rba_dir D --out table.npz [--workers W]
  compare  --list L --a_dir D --b_dir D --fields base|rba          re-run vs stored npz fields (smoke reproduction check)
--smoke N uses the first N pairs of shards 0 / 1 of the stored 4-frame RBA run instead of the subset (smoke_pairs).
"""
import argparse, copy, glob, json, os, shutil, sys, time, zlib
from multiprocessing import Pool
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

R = "<project_root>"
LEVELS = [0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32]          # OOD v2 gen.sbatch --levels (parsed from the same strings)
N_REF = 20
SPLIT_CSV = f"{R}/data/meta/metadata_images_split_scene_v1.csv"
TRAJ_ROOT = f"{R}/data/ood_traj"
KMAX = 7


def key_of(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


# ----------------------------------------------------------------------------------------------------------------- subset
def cmd_subset(a):
    """Seeded subset of OOD v2 test pairs (both classes in the base report), stratified by set x s level; class is balanced because
    every pair contributes its scene and its print. Rotation control: a seeded subset of source frames, all angles, both classes."""
    rep = json.load(open(a.report))
    raw = {}
    for f in a.raw_lists:
        for l in open(f):
            l = l.strip()
            if l:
                cls, stag, item = l.split("/")[-3:]
                raw[(item, stag, cls)] = l
    rng = np.random.default_rng(a.seed)
    pairs, counts = [], {}
    for st in ("oodtum", "oodeth"):
        rows, rel = rep[f"f1_{st}_rows"], rep[f"f1_{st}_relief"]
        for s in LEVELS:
            sk = next(k for k in {k for d in rows.values() for k in d} if abs(float(k) - s) < 1e-12)
            cand = sorted(it for it, d in rows.items() if sk in d and "scene" in d[sk] and "print" in d[sk])
            pick = sorted(rng.choice(len(cand), min(a.per_cell, len(cand)), replace=False).tolist()) if cand else []
            counts[f"{st}/{sk}"] = dict(available=len(cand), picked=len(pick))
            stag = f"s{s:.4f}"
            for j in pick:
                it = cand[j]
                rw = {c: raw[(it, stag, c)] for c in ("scene", "print")}
                pairs.append(dict(pid=f"{it}|{sk}", set=st, s=s, skey=sk, item=it, rec=it.rsplit("_", 1)[0], fid=int(it.rsplit("_", 1)[1]),
                                  raw=rw, rn={c: v.replace("/f1_ood_v2/", "/f1_ood_v2_rn/", 1) for c, v in rw.items()},
                                  rel=float(rel[it][sk]), q4={c: float(rows[it][sk][c]) for c in ("scene", "print")}))
    rot_all = [l.strip() for l in open(a.rot_list) if l.strip()]
    names = sorted({os.path.basename(p) for p in rot_all})
    pick = sorted(names[j] for j in np.random.default_rng(a.seed).choice(len(names), min(a.rot_frames, len(names)), replace=False))
    rot = [p for p in rot_all if os.path.basename(p) in set(pick)]
    out = dict(seed=a.seed, per_cell=a.per_cell, report=a.report, raw_lists=a.raw_lists, counts=counts, n_pairs=len(pairs), pairs=pairs,
               rot_frames=pick, rot=rot, n_rot=len(rot))
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[subset] {len(pairs)} pairs ({2 * len(pairs)} sequences); rotctrl {len(pick)} frames, {len(rot)} sequences -> {a.out}")
    for k, v in counts.items():
        print(f"   {k:16s} available {v['available']:5d} picked {v['picked']}")


def smoke_pairs(sub, n):
    """The first n pairs of shard 0 / 1 of the stored 4-frame RBA run (lines 1 + 48 j and 2 + 48 j of harness_v3_base_vggt.txt are the
    scene / print of one OOD v2 pair), so that the 4-frame RBA fields can be reproduced exactly in their original rng context."""
    lst = [l.strip() for l in open("<scratch_root>/lists/harness_v3_base_vggt.txt") if l.strip()]
    out = []
    for j in range(n):
        sc, pr = lst[48 * j], lst[48 * j + 1]
        assert "/scene/" in sc and pr == sc.replace("/scene/", "/print/"), (sc, pr)
        cls, stag, item = sc.split("/")[-3:]
        s = float(stag[1:])
        out.append(dict(pid=f"{item}|{s:g}", set="oodtum" if item.startswith("tum-") else "oodeth", s=s, skey=None, item=item,
                        rec=item.rsplit("_", 1)[0], fid=int(item.rsplit("_", 1)[1]), rn={"scene": sc, "print": pr},
                        raw={"scene": sc.replace("/f1_ood_v2_rn/", "/f1_ood_v2/"), "print": pr.replace("/f1_ood_v2_rn/", "/f1_ood_v2/")}))
    return out


def pairs_of(a):
    sub = json.load(open(a.subset))
    return smoke_pairs(sub, a.smoke) if a.smoke else sub["pairs"]


# ----------------------------------------------------------------------------------------------------------------- 2 frames
def subset_meta(m, idx):
    """Per-frame list fields of a twin's meta restricted to frames idx (n_frames = len(idx))."""
    m = dict(m)
    nf = m.get("n_frames", 4)
    for k, v in list(m.items()):
        if isinstance(v, list) and len(v) == nf:
            m[k] = [v[i] for i in idx]
        elif isinstance(v, dict) and all(isinstance(x, list) and len(x) == nf for x in v.values()) and v:
            m[k] = {kk: [x[i] for i in idx] for kk, x in v.items()}
    m["n_frames"] = len(idx)
    return m


def make_sub(src, dst, idx):
    os.makedirs(dst, exist_ok=True)
    for j, i in enumerate(idx):
        shutil.copyfile(os.path.join(src, f"{i:02d}.png"), os.path.join(dst, f"{j:02d}.png"))
    d = np.load(os.path.join(src, "gt_depth.npz"))["depth"]
    np.savez_compressed(os.path.join(dst, "gt_depth.npz"), depth=d[list(idx)])
    m = subset_meta(json.load(open(os.path.join(src, "meta.json"))), idx)
    m["e3"] = dict(src=src, frames=list(idx))
    json.dump(m, open(os.path.join(dst, "meta.json"), "w"))
    return dst


def cmd_nf2(a):
    sub = json.load(open(a.subset))
    pairs = pairs_of(a)
    os.makedirs(a.lists, exist_ok=True)
    rows, rrows = [], []
    for p in pairs:
        for c in ("scene", "print"):
            src = p["rn"][c]
            dst = os.path.join(a.root, src.split("/stimuli/", 1)[1])            # <root>/f1_ood_v2_rn/traj/<cls>/<stag>/<item>
            make_sub(src, dst, [0, 3])
            rows.append(dict(kind="nf2", sd=dst, src4=src, gt_sd=p["rn"]["scene"], pid=p["pid"], set=p["set"], s=p["s"], cls=c, item=p["item"]))
    if not a.smoke:
        for src in sub["rot"]:
            dst = os.path.join(a.root, src.split("/stimuli/", 1)[1])            # <root>/f1_rotctrl/<cls>/rotXX/<frame>_r0
            make_sub(src, dst, [0, 3])
            rrows.append(dict(kind="rot2", sd=dst, src4=src, gt_sd=src.replace("/print/", "/scene/"), pid=os.path.basename(src) + "|" + src.split("/")[-2],
                              set="rot", s=0.0, cls=src.split("/")[-3], item=os.path.basename(src), deg=int(src.split("/")[-2][3:])))
    tag = "smoke_" if a.smoke else ""
    for nm, rs in ((f"{tag}nf2", rows), (f"{tag}rot2", rrows)):
        if rs:
            with open(os.path.join(a.lists, nm + ".jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rs)
            open(os.path.join(a.lists, nm + ".txt"), "w").write("\n".join(r["sd"] for r in rs) + "\n")
    print(f"[nf2] {len(rows)} twin sequences, {len(rrows)} rotctrl sequences -> {a.root}")


# ----------------------------------------------------------------------------------------------------------------- 8 frames (traj)
def replay_states(rec, targets):
    """Replay gen_twins.py main for one recording (same good frames, refs, levels and rng draws as the 4-frame run with --n_ref 20) and
    return, for each target (fid, s), the per-pair seed and a copy of the rng state at the make_traj_pair call."""
    import gen_twins
    sd = os.path.join(TRAJ_ROOT, rec)
    cams, good = gen_twins.good_frames(sd, gen_twins.load_excluded(SPLIT_CSV), min_valid=0.4)
    rng = np.random.default_rng(zlib.crc32(rec.encode()))
    g = sorted(good)
    refs = [g[int(x)] for x in np.linspace(0, len(g) - 1, N_REF + 2)[1:-1]]
    st = {}
    for fid in refs:
        for s in LEVELS:
            seed = int(rng.integers(1 << 30))
            if (fid, s) in targets:
                st[(fid, s)] = (seed, copy.deepcopy(rng.bit_generator.state))
            if s == 0:
                for _ in range(2 * (4 - 1)):                                   # make_traj_pair(n_frames=4) at s = 0: 2 uniforms per frame
                    rng.uniform(-1.5, 1.5)
    return sd, cams, good, refs, st


def png_eq(a, b):
    x, y = cv2.imread(a, cv2.IMREAD_UNCHANGED), cv2.imread(b, cv2.IMREAD_UNCHANGED)
    return x is not None and y is not None and x.shape == y.shape and bool(np.array_equal(x, y))


def process_seq(src_raw, dst, seed_key):
    """eval_renoise.do with the rng seeded by seed_key (the 4-frame raw path) instead of src_raw."""
    from photo_aug import eval_denoise_renoise
    os.makedirs(dst, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    for f in sorted(glob.glob(os.path.join(src_raw, "[0-9][0-9].png"))):
        cv2.imwrite(os.path.join(dst, os.path.basename(f)), eval_denoise_renoise(cv2.imread(f), rng, 2 / 255, 2))
    for f in ["gt_depth.npz", "meta.json"]:
        shutil.copy(os.path.join(src_raw, f), os.path.join(dst, f))
    return dst


def _traj_rec(args):
    rec, ps, root, nf, check = args
    import gen_twins
    gen_twins.WARP_SS = 2                                                       # gen.sbatch --warp_ss 2
    t0 = time.time()
    sd, cams, good, refs, st = replay_states(rec, {(p["fid"], p["s"]) for p in ps})
    K0 = np.asarray(cams["K"])
    out = []
    for p in ps:
        row = dict(pid=p["pid"], set=p["set"], s=p["s"], item=p["item"], rec=rec, nf=nf)
        m4 = json.load(open(os.path.join(p["raw"]["print"], "meta.json")))
        if (p["fid"], p["s"]) not in st:
            out.append(row | dict(ok=False, reason="fid not among the replayed refs")); continue
        seed, state = st[(p["fid"], p["s"])]
        row.update(seed_replay=seed, seed4=int(m4["seed"]), seed_match=seed == int(m4["seed"]))
        rng = np.random.default_rng(); rng.bit_generator.state = state
        t1 = time.time()
        r = gen_twins.make_traj_pair(sd, cams, good, p["fid"], p["s"], rng, K0, n_frames=nf, seed=int(m4["seed"]), real_depth=True)
        if r is None:
            out.append(row | dict(ok=False, reason="no frames fit (make_traj_pair returned None)", t_gen=time.time() - t1)); continue
        o, m = r
        tag = f"s{p['s']:.4f}/{p['item']}"
        idx = gen_twins.save_pair(o, m, os.path.join(root, "f1_ood_v2", "traj"), tag)
        t2 = time.time()
        rn = {c: process_seq(idx[f"{c}_dir"], os.path.join(root, "f1_ood_v2_rn", "traj", c, tag), p["raw"][c]) for c in ("scene", "print")}
        row.update(ok=True, raw={c: idx[f"{c}_dir"] for c in ("scene", "print")}, rn=rn, t_gen=t2 - t1, t_proc=time.time() - t2,
                   s_ach4=float(m4["s_achieved"]), s_ach=float(m["s_achieved"]), src_frames4=m4["src_frames"], src_frames=m["src_frames"],
                   same_endpoint=bool(m["src_frames"][-1] == m4["src_frames"][-1]))
        chk = {}
        for c in ("scene", "print"):
            chk[f"raw0_{c}"] = png_eq(os.path.join(row["raw"][c], "00.png"), os.path.join(p["raw"][c], "00.png"))
            chk[f"rn0_{c}"] = png_eq(os.path.join(rn[c], "00.png"), os.path.join(p["rn"][c], "00.png"))
            g8 = np.load(os.path.join(row["raw"][c], "gt_depth.npz"))["depth"]; g4 = np.load(os.path.join(p["raw"][c], "gt_depth.npz"))["depth"]
            chk[f"gt0_{c}"] = bool(np.array_equal(g8[0], g4[0]))
            if check:                                                           # nf = 4: everything must equal the stored twin
                fr = sorted(os.path.basename(x) for x in glob.glob(os.path.join(p["raw"][c], "[0-9][0-9].png")))
                chk[f"raw_all_{c}"] = all(png_eq(os.path.join(row["raw"][c], x), os.path.join(p["raw"][c], x)) for x in fr) and \
                    len(glob.glob(os.path.join(row["raw"][c], "[0-9][0-9].png"))) == len(fr)
                chk[f"raw_bytes_{c}"] = all(open(os.path.join(row["raw"][c], x), "rb").read() == open(os.path.join(p["raw"][c], x), "rb").read() for x in fr)
                chk[f"rn_all_{c}"] = all(png_eq(os.path.join(rn[c], x), os.path.join(p["rn"][c], x)) for x in fr)
                chk[f"gt_all_{c}"] = bool(np.array_equal(g8, g4))
                mm = json.load(open(os.path.join(row["raw"][c], "meta.json"))); ms = json.load(open(os.path.join(p["raw"][c], "meta.json")))
                chk[f"meta_diff_keys_{c}"] = sorted(k for k in set(mm) | set(ms) if mm.get(k) != ms.get(k))
        row["check"] = chk
        out.append(row)
    print(f"  {rec}: {len(ps)} pairs, ok {sum(r['ok'] for r in out)}, {time.time() - t0:.0f}s", flush=True)
    return out


def cmd_traj(a):
    pairs = pairs_of(a)
    byrec = {}
    for p in pairs:
        byrec.setdefault(p["rec"], []).append(p)
    recs = sorted(byrec)
    k, n = (int(x) for x in a.rec_shard.split("/"))
    recs = recs[k::n]
    os.makedirs(a.root, exist_ok=True)
    t0 = time.time()
    units = [(r, byrec[r][j:j + a.unit], a.root, a.nf, a.check) for r in recs for j in range(0, len(byrec[r]), a.unit)]   # each unit replays its recording
    with Pool(min(a.workers, len(units))) as pool:
        res = pool.map(_traj_rec, sorted(units, key=lambda u: -len(u[1])), chunksize=1)
    rows = [x for r in res for x in r]
    tag = ("smoke_" if a.smoke else "") + f"nf{a.nf}" + ("_check" if a.check else "") + (f"_{k}of{n}" if n > 1 else "")
    with open(os.path.join(a.root, f"index_{tag}.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    ok = [r for r in rows if r["ok"]]
    print(f"[traj] nf {a.nf}: {len(rows)} pairs, made {len(ok)}, failed {len(rows) - len(ok)}; seed match {sum(r.get('seed_match', False) for r in rows)}/{len(rows)}; "
          f"same endpoint {sum(r['same_endpoint'] for r in ok)}/{len(ok)}; {time.time() - t0:.0f}s")
    if ok:
        ck = {key: sum(bool(r["check"][key]) if not isinstance(r["check"][key], list) else (not r["check"][key]) for r in ok) for key in ok[0]["check"]}
        print(f"[traj] checks (count true / {len(ok)}; meta_diff_keys: count empty): {ck}")
        bad = sorted({k_ for r in ok for c in ("scene", "print") for k_ in r["check"].get(f"meta_diff_keys_{c}", [])})
        if bad:
            print(f"[traj] meta keys that differ somewhere: {bad}")
        print(f"[traj] s_achieved |nf - 4| max {max(abs(r['s_ach'] - r['s_ach4']) for r in ok):.4f}; t_gen median {np.median([r['t_gen'] for r in ok]):.1f}s, "
              f"t_proc median {np.median([r['t_proc'] for r in ok]):.1f}s")


# ----------------------------------------------------------------------------------------------------------------- rotation control
def cmd_rot(a):
    from stim_f1_print import Renderer, make_sequence, save_sequence
    from gen_f1_set import load_frame
    sub = json.load(open(a.subset))
    names = sub["rot_frames"][:a.smoke] if a.smoke else sub["rot_frames"]
    r = Renderer()
    rows, t0 = [], time.time()
    for name in names:
        rgb, z, K0 = load_frame(os.path.join(a.frames, name[:-3] + ".npz"))          # <frame>_r0 -> <frame>.npz
        for d in (2.0, 5.0, 10.0, 20.0):                                            # gen_rot_control.py --degs 2,5,10,20, seed 17
            out, meta = make_sequence(r, rgb, z, K0, s=0.0, seed=17, rot_only_deg=d, n_frames=a.nf)
            tag = f"rot{int(d):02d}/{name}"
            save_sequence(out, meta, os.path.join(a.root, "f1_rotctrl"), tag)
            for c in ("scene", "print"):
                sd = os.path.join(a.root, "f1_rotctrl", c, tag); src4 = f"{R}/stimuli/f1_rotctrl/{c}/{tag}"
                row = dict(kind=f"rot{a.nf}", sd=sd, src4=src4, gt_sd=src4.replace("/print/", "/scene/"), pid=f"{name}|rot{int(d):02d}", set="rot", s=0.0,
                           cls=c, item=name, deg=int(d), frame0_equal=png_eq(os.path.join(sd, "00.png"), os.path.join(src4, "00.png")))
                if a.check:
                    fr = sorted(os.path.basename(x) for x in glob.glob(os.path.join(src4, "[0-9][0-9].png")))
                    row["all_equal"] = all(png_eq(os.path.join(sd, x), os.path.join(src4, x)) for x in fr)
                    row["max_absdiff"] = max(int(np.abs(cv2.imread(os.path.join(sd, x)).astype(int) - cv2.imread(os.path.join(src4, x)).astype(int)).max()) for x in fr)
                    row["gt_equal"] = bool(np.array_equal(np.load(os.path.join(sd, "gt_depth.npz"))["depth"], np.load(os.path.join(src4, "gt_depth.npz"))["depth"]))
                rows.append(row)
    tag = ("smoke_" if a.smoke else "") + f"rot{a.nf}" + ("_check" if a.check else "")
    with open(os.path.join(a.root, f"index_{tag}.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    msg = f"[rot] nf {a.nf}: {len(rows)} sequences, frame 0 equal {sum(x['frame0_equal'] for x in rows)}/{len(rows)}"
    if a.check:
        msg += f", all frames equal {sum(x['all_equal'] for x in rows)}/{len(rows)}, max |diff| {max(x['max_absdiff'] for x in rows)}, GT equal {sum(x['gt_equal'] for x in rows)}"
    print(msg + f"; {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------------------------- row files
def write_rows(lists, name, rows):
    with open(os.path.join(lists, name + ".jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    open(os.path.join(lists, name + ".txt"), "w").write("".join(r["sd"] + "\n" for r in rows))
    print(f"[rows] {name}: {len(rows)} sequences -> {lists}/{name}.jsonl / .txt")


def cmd_rows(a):
    """Row files (jsonl + sequence list) for extract and the GPU runs: nf4 (stored 4-frame twins of the subset; also the list of the
    4-frame RBA re-run), nf8 (from the traj index files, made pairs only), rot4 (stored), rot8 (from the rot index)."""
    sub = json.load(open(a.subset))
    os.makedirs(a.lists, exist_ok=True)
    tag = "smoke_" if a.smoke else ""
    if a.which == "nf4":
        write_rows(a.lists, f"{tag}nf4", [dict(kind="nf4", sd=p["rn"][c], src4=p["rn"][c], gt_sd=p["rn"]["scene"], pid=p["pid"], set=p["set"], s=p["s"], cls=c,
                                               item=p["item"]) for p in pairs_of(a) for c in ("scene", "print")])
    elif a.which == "rot4":
        write_rows(a.lists, "rot4", [dict(kind="rot4", sd=src, src4=src, gt_sd=src.replace("/print/", "/scene/"), pid=os.path.basename(src) + "|" + src.split("/")[-2],
                                          set="rot", s=0.0, cls=src.split("/")[-3], item=os.path.basename(src), deg=int(src.split("/")[-2][3:])) for src in sub["rot"]])
    elif a.which == "nf8":
        idx = [r for f in sorted(glob.glob(os.path.join(a.root, f"index_{tag}nf8*.jsonl"))) if "_check" not in f for r in jl(f)]
        p4 = {p["pid"]: p for p in pairs_of(a)}
        rows = [dict(kind="nf8", sd=r["rn"][c], src4=p4[r["pid"]]["rn"][c], gt_sd=p4[r["pid"]]["rn"]["scene"], pid=r["pid"], set=r["set"], s=r["s"], cls=c,
                     item=r["item"]) for r in idx if r["ok"] for c in ("scene", "print")]
        print(f"[rows] nf8 index: {len(idx)} pairs, made {sum(r['ok'] for r in idx)}")
        write_rows(a.lists, f"{tag}nf8", rows)
    elif a.which == "rot8":
        idx = [r for f in sorted(glob.glob(os.path.join(a.root, f"index_{tag}rot8.jsonl"))) for r in jl(f)]
        write_rows(a.lists, f"{tag}rot8", idx)


# ----------------------------------------------------------------------------------------------------------------- extraction
def _ext(args):
    row, base_dir, rba_dir = args
    from analyze_all import plane_resid, central_mask, resize_to
    k = key_of(row["sd"])
    fb, fr = os.path.join(base_dir, k + ".npz"), os.path.join(rba_dir, k + ".npz")
    if not (os.path.exists(fb) and os.path.exists(fr)):
        return dict(row, missing=int(not os.path.exists(fb)) + 2 * int(not os.path.exists(fr)))
    try:
        zb = np.load(fb, allow_pickle=True); zr = np.load(fr, allow_pickle=True)
        pred = zb["depth_z"][0].astype(np.float32); h, w = pred.shape
        gt = resize_to(np.load(os.path.join(row["gt_sd"], "gt_depth.npz"))["depth"][0].astype(np.float32), h, w)
        m = central_mask(h, w) & (gt > 0) & (pred > 0)
        rg = plane_resid(1 / gt, m); q = plane_resid(1 / pred, m) / max(rg, 1e-9)
        qq = np.asarray(zb["cam_quats"], float).reshape(-1, 4); qq = qq / np.maximum(np.linalg.norm(qq, axis=1, keepdims=True), 1e-12)
        ang = 2 * np.degrees(np.arccos(np.clip(np.abs(qq[1:] @ qq[0]), 0.0, 1.0)))
        info = np.full((KMAX, 4), np.nan); cam_rot = np.full(KMAX, np.nan)
        if "rba_info" in zr.files:
            ii = np.asarray(zr["rba_info"], float).reshape(-1, 4); info[:len(ii)] = ii
        cam_rot[:len(ang)] = ang
        reg = np.full((9, 2), np.nan)
        if "rba_regions" in zr.files:
            g = np.asarray(zr["rba_regions"], float).reshape(-1, 2); reg[:min(9, len(g))] = g[:9]
        get = lambda nm, shape: np.asarray(zr[nm], float).reshape(shape) if nm in zr.files else np.full(shape, np.nan)
        return dict(row, missing=0, q=float(q), rel=float(rg), n_frames=int(len(zb["depth_z"])), focal=float(np.asarray(zb["focal_px"], float).reshape(-1)[0]),
                    cam_rot=cam_rot, info=info, hyp=get("rba_hyp", (8,)), regions=reg, lam_se=get("rba_lam_se", (2,)), params=get("rba_params", (5,)),
                    gate=int(zr["rba_gate"]) if "rba_gate" in zr.files else -1, flag=int(zr["ra_flag"]) if "ra_flag" in zr.files else -1,
                    decision=float(zr["rba_decision"]) if "rba_decision" in zr.files else np.nan,
                    rba_runtime=float(zr["ra_runtime_s"]) if "ra_runtime_s" in zr.files else np.nan,
                    model_runtime=float(zb["runtime_s"]) if "runtime_s" in zb.files else np.nan)
    except Exception as e:
        return dict(row, missing=4, error=repr(e)[:200])


def cmd_extract(a):
    rows = jl(a.rows)
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(_ext, [(r, a.base_dir, a.rba_dir) for r in rows], chunksize=16)
    ok = [r for r in res if r["missing"] == 0]
    bad = [r for r in res if r["missing"] != 0]
    print(f"[extract] {a.rows}: {len(rows)} rows, extracted {len(ok)}, missing base / rba / error: "
          f"{sum(r['missing'] & 1 for r in bad)} / {sum((r['missing'] >> 1) & 1 for r in bad)} / {sum(r['missing'] == 4 for r in bad)}; {time.time() - t0:.0f}s")
    for r in bad[:5]:
        print("   missing", r["missing"], r["sd"], r.get("error", ""))
    if not ok:
        return
    keys = [k for k in ok[0] if k not in ("raw", "rn")]
    out = {}
    for k in keys:
        v = [r.get(k) for r in ok]
        out[k] = np.array([("" if x is None else x) for x in v]) if isinstance(v[0], str) or v[0] is None else np.array(v)
    out["n_rows_in"] = np.array(len(rows)); out["n_missing"] = np.array(len(bad))
    np.savez_compressed(a.out, **out)
    print(f"[extract] wrote {a.out}")


# ----------------------------------------------------------------------------------------------------------------- reproduction check
BASE_FIELDS = ["depth_z", "conf", "cam_trans", "cam_quats", "focal_px"]
RBA_FIELDS = ["rba_gate", "rba_hyp", "rba_hyp_params", "rba_regions", "rba_regions_cost", "rba_lam_se", "rba_params", "rba_info", "cls_stats",
              "ra_flag", "rba_decision", "ra_pose_err", "depth_z"]


def cmd_compare(a):
    """Field-by-field comparison of npz outputs for the sequences of --list: run (a_dir) vs stored (b_dir); exact equality and max |diff|."""
    seqs = [l.strip() for l in open(a.list) if l.strip()]
    if a.shards:
        k, n = (int(x) for x in a.shards.split("/"))
        seqs = [s for j in range(k) for s in seqs[j::n]][:]                   # items of shards 0..k-1 of n (original run layout)
        seqs = [s for s in seqs if os.path.exists(os.path.join(a.a_dir, key_of(s) + ".npz"))]
    fields = BASE_FIELDS if a.fields == "base" else RBA_FIELDS
    res = {f: [0, 0, 0.0] for f in fields}                                     # files compared, exactly equal, max |diff|
    nmiss = 0
    for s in seqs:
        fa, fb = os.path.join(a.a_dir, key_of(s) + ".npz"), os.path.join(a.b_dir, key_of(s) + ".npz")
        if not (os.path.exists(fa) and os.path.exists(fb)):
            nmiss += 1; continue
        za, zb = np.load(fa, allow_pickle=True), np.load(fb, allow_pickle=True)
        for f in fields:
            if f not in za.files or f not in zb.files:
                continue
            x, y = np.asarray(za[f], np.float64), np.asarray(zb[f], np.float64)
            if f == "depth_z" and a.fields == "rba":
                x, y = x[0], y[0]
            res[f][0] += 1
            if x.shape == y.shape:
                same = bool(np.array_equal(np.nan_to_num(x, nan=-9e9), np.nan_to_num(y, nan=-9e9)))
                res[f][1] += same
                d = np.abs(x - y); d = d[np.isfinite(d)]
                res[f][2] = max(res[f][2], float(d.max()) if d.size else 0.0)
            else:
                res[f][2] = float("inf")
    print(f"[compare] {a.fields}: {len(seqs)} sequences, missing {nmiss}; field: compared / exactly equal / max |diff|")
    for f, (n, e, d) in res.items():
        print(f"   {f:16s} {n:4d} / {e:4d} / {d:.3g}")


# ----------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["subset", "nf2", "traj", "rot", "rows", "extract", "compare"])
    ap.add_argument("--which", choices=["nf4", "rot4", "nf8", "rot8"])
    ap.add_argument("--list"); ap.add_argument("--a_dir"); ap.add_argument("--b_dir"); ap.add_argument("--fields", choices=["base", "rba"]); ap.add_argument("--shards")
    ap.add_argument("--report"); ap.add_argument("--raw_lists", nargs="*"); ap.add_argument("--rot_list"); ap.add_argument("--out")
    ap.add_argument("--per_cell", type=int, default=90); ap.add_argument("--rot_frames", type=int, default=80); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset"); ap.add_argument("--root"); ap.add_argument("--lists"); ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--nf", type=int, default=8); ap.add_argument("--check", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rec_shard", default="0/1"); ap.add_argument("--frames"); ap.add_argument("--unit", type=int, default=6, help="traj: pairs per work unit")
    ap.add_argument("--rows"); ap.add_argument("--base_dir"); ap.add_argument("--rba_dir")
    a = ap.parse_args()
    {"subset": cmd_subset, "nf2": cmd_nf2, "traj": cmd_traj, "rot": cmd_rot, "rows": cmd_rows, "extract": cmd_extract, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
