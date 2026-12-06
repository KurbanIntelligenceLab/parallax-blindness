"""E4 helpers: sequence lists and the smoke-test checks.

  lists  --a7_glob <A7 vggt shards> --out_dir D
         D/smoke.txt   twin pairs spread over the 38 scenes: up to 4 pairs per scene at s = 0.04, 1 at s = 0
         D/seed1.txt   every sequence at s in --seed1_levels (second random-init seed, cheaper subset)
  check  compares the smoke outputs with the saved A7 numbers:
         (1) trained-VGGT features / depth / confidence recomputed now vs the A7 shard rows of the same sequences;
         (2) subset probe AUROC (f0_patch, s = 0.04, grouped 5-fold as A7) from new vs saved features;
         (3) random-init features: finite, far from trained; with --det_npz, a second build of the same seed gives the
             same features (init determinism);
         (4) baseline cls_sift pair (0, 3) vs classical_stats.jsonl of the set (only with --base_npz);
         (5) e4_fit on the FULL A7 shards (s = 0.04, a few blocks) vs the A7 fit JSON (fit_vggt.json / fit_pi3.json).
         Works for VGGT and pi3 shards (--blocks: block names of that model).
"""
import argparse, glob, json, os, sys
from collections import defaultdict
import numpy as np

from ood_scenes import ood_scene
from probe_fit import fit_one
from probe_hw_check import auroc


def a7_meta(a7_glob):
    fs = sorted(glob.glob(a7_glob))
    seq = np.concatenate([np.load(f)["seq_dir"] for f in fs]); s = np.concatenate([np.load(f)["s"] for f in fs])
    src = np.concatenate([np.load(f)["src_scene"] for f in fs])
    return fs, seq, s, src


def cmd_lists(a):
    _, seq, s, src = a7_meta(a.a7_glob)
    os.makedirs(a.out_dir, exist_ok=True)
    pairs = defaultdict(dict)                                          # (s, name) -> {cls: seq_dir}
    for sd, lv, sc in zip(seq, s, src):
        sd = str(sd); cl = sd.rstrip("/").split("/")[-3]
        pairs[(round(float(lv), 4), sd.rstrip("/").split("/")[-1])][cl] = (sd, str(sc))
    smoke = []
    for lv, per in [(0.04, 4), (0.0, 1)]:
        by_scene = defaultdict(list)
        for (l, name), d in sorted(pairs.items()):
            if l == lv and set(d) == {"scene", "print"}:
                by_scene[ood_scene(d["scene"][1])].append(d)
        for sc in sorted(by_scene):
            L = by_scene[sc]
            for d in [L[int(i)] for i in np.linspace(0, len(L) - 1, min(per, len(L)))]:
                smoke += [d["scene"][0], d["print"][0]]
    open(os.path.join(a.out_dir, "smoke.txt"), "w").write("\n".join(smoke) + "\n")
    lv1 = [float(x) for x in a.seed1_levels.split(",")]
    order = {str(x): i for i, x in enumerate(seq)}
    lists = [l.strip() for f in a.seq_list for l in open(f) if l.strip()]
    keep = [sd for sd in lists if any(np.isclose(s[order[sd]], v) for v in lv1)]
    open(os.path.join(a.out_dir, "seed1.txt"), "w").write("\n".join(keep) + "\n")
    print(f"[e4 lists] smoke {len(smoke)} seqs; seed1 {len(keep)} seqs at s in {lv1} (of {len(lists)})")


def rows_of(fs, want):
    """feats / depth0 / conf0 of the A7 rows whose seq_dir is in want (dict seq -> new index)."""
    F = [None] * len(want); D = [None] * len(want); C = [None] * len(want)
    for f in fs:
        d = np.load(f); sq = d["seq_dir"]
        hit = [(i, want[str(x)]) for i, x in enumerate(sq) if str(x) in want]
        if hit:
            fe, de, co = d["feats"], d["depth0"], d["conf0"]
            for i, j in hit:
                F[j], D[j], C[j] = fe[i], de[i], co[i]
    assert all(x is not None for x in F), "smoke rows missing from the A7 shards"
    return np.stack(F).astype(np.float32), np.stack(D).astype(np.float32), np.stack(C).astype(np.float32)


def sub_auc(F, blocks, y, g, names):
    return {b: auroc(*(lambda o: (o[y == 1], o[y == 0]))(fit_one(F[:, blocks.index(b), 0], y, g))) for b in names}


def cmd_check(a):
    ok = True
    fs, *_ = a7_meta(a.a7_glob)
    T = np.load(a.trained_npz); R = np.load(a.rand_npz)
    seq = [str(x) for x in T["seq_dir"]]
    assert seq == [str(x) for x in R["seq_dir"]]
    F7, D7, C7 = rows_of(fs, {x: i for i, x in enumerate(seq)})
    Fn = T["feats"].astype(np.float32); blocks = list(T["blocks"]); fn = list(T["feat_names"])
    rel = np.linalg.norm(Fn - F7, axis=-1) / np.maximum(np.linalg.norm(F7, axis=-1), 1e-6)      # [N, B, 4]
    print("(1) trained VGGT now vs A7 rows (same seqs), rel. L2 diff per summary: " +
          "; ".join(f"{n} median {np.median(rel[..., i]):.1e} max {rel[..., i].max():.1e}" for i, n in enumerate(fn)))
    dd = np.abs(T["depth0"].astype(np.float32) - D7) / np.maximum(np.abs(D7), 1e-6)
    dc = np.abs(T["conf0"].astype(np.float32) - C7) / np.maximum(np.abs(C7), 1e-6)
    print(f"    depth0 rel diff median {np.median(dd):.1e} p99 {np.percentile(dd, 99):.1e}; conf0 median {np.median(dc):.1e} p99 {np.percentile(dc, 99):.1e}; gpu {T['gpu']}")
    ok &= bool(rel.max() < 0.02)
    y = (T["cls"] == "print").astype(int); s = T["s"]
    g = np.array([ood_scene(str(x)) for x in T["src_scene"]])
    names = a.blocks.split(",")
    for lv in (0.04, 0.0):
        m = np.isclose(s, lv)
        an = sub_auc(Fn[m], blocks, y[m], g[m], names); a7 = sub_auc(F7[m], blocks, y[m], g[m], names)
        ar = sub_auc(R["feats"].astype(np.float32)[m], blocks, y[m], g[m], names)
        print(f"(2) s {lv} subset (n {m.sum()}, {len(np.unique(g[m]))} scenes) f0_patch AUROC new / A7-saved / random-init: " +
              "; ".join(f"{b} {an[b]:.3f} / {a7[b]:.3f} / {ar[b]:.3f}" for b in names))
        ok &= all(abs(an[b] - a7[b]) < 0.02 for b in names)
    Fr = R["feats"].astype(np.float32)
    rr = np.linalg.norm(Fr - Fn, axis=-1) / np.maximum(np.linalg.norm(Fn, axis=-1), 1e-6)
    print(f"(3) random init ({R['ckpt']}): finite {np.isfinite(Fr).all()}, |feat| median {np.median(np.linalg.norm(Fr, axis=-1)):.2f} "
          f"(trained {np.median(np.linalg.norm(Fn, axis=-1)):.2f}), rel diff to trained median {np.median(rr):.2f}")
    ok &= bool(np.isfinite(Fr).all())
    if a.det_npz:
        Dt = np.load(a.det_npz); m = len(Dt["seq_dir"])
        assert [str(x) for x in Dt["seq_dir"]] == seq[:m]
        dd = float(np.abs(Dt["feats"].astype(np.float32) - Fr[:m]).max())
        print(f"(3b) second build of {R['ckpt']} on {m} seqs: max |feat diff| {dd}")
        ok &= dd == 0.0
    if not a.base_npz:
        cmd_check_fit(a, ok)
        return
    B = np.load(a.base_npz)
    cj = {}
    for l in open(a.classical_jsonl):
        r = json.loads(l); cj[r["seq_dir"]] = r
    X = B["cls_sift"]; diffs, nanmis = [], 0
    for i, sd in enumerate(B["seq_dir"]):
        r = cj[str(sd)]
        for j, k in [(10, "t_med"), (11, "t_p90"), (12, "off_plane")]:
            v = r[k]
            if v is None or np.isnan(X[i, j]):
                nanmis += int((v is None) != bool(np.isnan(X[i, j])))
            else:
                diffs.append(abs(X[i, j] - v))
    print(f"(4) cls_sift pair (0,3) vs classical_stats.jsonl: {len(B['seq_dir'])} seqs, max |diff| {max(diffs):.2e}, NaN mismatches {nanmis}; "
          f"pix_diff {B['pix_diff'].shape} finite {np.isfinite(B['pix_diff']).all()}, pix_rf {B['pix_rf'].shape}")
    ok &= bool(max(diffs) < 1e-6 and nanmis == 0)
    cmd_check_fit(a, ok)


def cmd_check_fit(a, ok):
    if a.fit_json and os.path.exists(a.fit_json):
        e, r7 = json.load(open(a.fit_json)), json.load(open(a.a7_fit))
        for lv, rec in e["levels"].items():
            for b, v in rec["probe"]["f0_patch"].items():
                w = r7["levels"][lv]["probe"]["f0_patch"][b]
                print(f"(5) full A7 features, s {lv} {b}: e4_fit {v['auroc']:.4f} {np.round(v['ci'], 3).tolist()} vs {os.path.basename(a.a7_fit)} {w['auroc']:.4f} {np.round(w['ci'], 3).tolist()}")
                ok &= abs(v["auroc"] - w["auroc"]) < 1e-3
    print("SMOKE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)                                   # non-zero on FAIL: holds afterok-chained jobs


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("lists"); p.add_argument("--a7_glob", required=True); p.add_argument("--seq_list", nargs="+", required=True)
    p.add_argument("--out_dir", required=True); p.add_argument("--seed1_levels", default="0,0.04,0.32")
    p = sp.add_parser("check"); p.add_argument("--a7_glob", required=True); p.add_argument("--trained_npz", required=True)
    p.add_argument("--rand_npz", required=True); p.add_argument("--base_npz", default=None); p.add_argument("--classical_jsonl", default=None)
    p.add_argument("--det_npz", default=None); p.add_argument("--blocks", default="frame00,global11,global17,global23")
    p.add_argument("--fit_json", default=None); p.add_argument("--a7_fit", default=None)
    a = ap.parse_args()
    {"lists": cmd_lists, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
