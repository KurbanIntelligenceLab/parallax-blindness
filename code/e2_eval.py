"""E2 glue (FREEZE_E2 section 6b): the stored E2 outputs -> tables -> the final pipeline's decision (steps 8, 9, 11) -> the verdict of
ops/E2_PREREG_DRAFT.md section 6. Glue only: every rule, constant and statistic comes from the frozen files (rigor_tables.flat_final,
f9_fitcheck.gate_f9 / add_cams / apply_sets, hybrid_eval.evaluate / paired / masks, f8b_eval.test, ood_scenes); no free parameter.

Per copy (processed "e2" = primary, raw "e2_raw" = secondary):
  (1) the rigor_extract table rows of that copy (seq_dir contains the copy root) joined with the harness rows f1_<copy>_rows of the
      base report by (item, s, class), the 20-line join of rigor_tables.load_table with the set name given instead of derived from
      the item prefix; harness rows without RBA fields are appended with NaN fields (the pipeline returns the model output: never
      flattened); unit check: joined q == report q for every row, 0 duplicate keys, every report row used once;
  (2) f9_fitcheck.add_cams with the f9_extract_cams table; stop if cams_missing > 0 among rows with RBA fields;
  (3) K2 = gate_f9(T, 0.0, "min2nf") + flat_final(T, g=g) (apply_sets(..., rule="min2nf")); the frozen gate and the F9-literal gate
      are reported, literal must equal min2nf when nf = 3;
  (4) hybrid_eval.evaluate / paired with the ood_scenes clusters ("spp-<scene id>" is its own cluster);
  (5) rotation control (raw twins root traj_rot): flattened share from its table alone, by total angle from meta.json;
  (6) K1: f8b_eval rows restricted to windows flattened by K2 AND by the frozen gate; f8b_eval.test with the cost cue; counts of
      K2-only / frozen-only windows;
  (7) the verdict P0, C1-C3 and the K1 reading, printed with every number they use.
GPU: every RBA npz carries the base run's `gpu` field; rows from another GPU type are refused (FREEZE_E2 section 4).

Usage:
  e2_eval.py selftest --rigor_dir DIR --cams F9_cams_test.npz --f9_data ops/reports/F9_data
      OOD v2 tables (DIR/tables/test_vggt.npz, DIR/base/report_v3_vggt.json): must reproduce k2_min2nf.json / test.json exactly
  e2_eval.py e2 --table_rn T.npz --table_raw T.npz --table_rot T.npz --report R.json --cams_rn C.npz --cams_raw C.npz --cams_rot C.npz
      --list_rn L --list_raw L --k1_rows_rn a.jsonl ... [--k1_rows_raw ...] --rba_dir D --out e2.json"""
import argparse, glob, json, os, sys
from argparse import Namespace
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ood_scenes import ood_scene
from rigor_tables import load_table, flat_final
from f9_fitcheck import add_cams, gate_f9, outcome_frozen, apply_sets, nf_of, tree_diff, _jr
from hybrid_eval import evaluate, masks

GPU = "NVIDIA H100 80GB HBM3"
COPIES = (("e2", "f1_e2_rn/traj/"), ("e2_raw", "f1_e2/traj/"))


# ----------------------------------------------------------------------------------------------------------------------- tables

def join(Z, rep, name, keep):
    """Rows of the rigor table Z (dict of arrays) selected by keep, joined with the harness rows of set `name` (load_table's join).
    Returns (T, check): T in Z order, harness rows without an RBA row appended at the end with NaN fields."""
    rows, rel = rep[f"f1_{name}_rows"], rep[f"f1_{name}_relief"]
    n0 = len(Z["item"])
    idx, qv, rv, used = [], [], [], {}
    for i in np.nonzero(keep)[0]:
        item, s, cls = str(Z["item"][i]), float(Z["s"][i]), str(Z["cls"][i])
        if item not in rows:
            continue
        key = next((k for k in rows[item] if abs(float(k) - s) < 1e-9), None)
        if key is None or cls not in rows[item][key]:
            continue
        idx.append(i); qv.append(float(rows[item][key][cls])); rv.append(float(rel[item][key]))
        used[(item, key, cls)] = used.get((item, key, cls), 0) + 1
    idx = np.array(idx, int)
    T = {k: Z[k][idx] for k in Z if isinstance(Z[k], np.ndarray) and len(Z[k]) == n0}
    T["q"], T["rel"] = np.array(qv, float), np.array(rv, float)
    miss = [(it, k, c) for it in rows for k in rows[it] for c in rows[it][k] if (it, k, c) not in used]
    if miss:                                                     # base output but no RBA fields: never flattened
        m = len(miss)
        pad = {k: (np.full((m,) + v.shape[1:], np.nan) if v.dtype.kind == "f" else np.full((m,) + v.shape[1:], -1 if v.dtype.kind in "iu" else ""))
               for k, v in T.items() if k not in ("q", "rel")}
        pad["item"] = np.array([it for it, _, _ in miss]); pad["cls"] = np.array([c for _, _, c in miss])
        pad["s"] = np.array([float(k) for _, k, _ in miss])
        for k in pad:
            T[k] = np.concatenate([T[k], pad[k]]) if len(T[k]) else pad[k]
        T["q"] = np.concatenate([T["q"], [float(rows[it][k][c]) for it, k, c in miss]])
        T["rel"] = np.concatenate([T["rel"], [float(rel[it][k]) for it, k, _ in miss]])
    n = len(T["q"])
    T["has_fields"] = np.r_[np.ones(len(idx), bool), np.zeros(n - len(idx), bool)]
    T["set"] = np.array([name] * n)
    T["rec"] = np.array([str(it).rsplit("_", 1)[0] for it in T["item"]])
    T["scene"] = np.array([ood_scene(r) for r in T["rec"]])
    T["lr0"], T["lrm"] = T["hyp"][:, 5], T["hyp"][:, 6]
    with np.errstate(all="ignore"):
        T["rot"] = np.array([np.nanmax(r) if np.isfinite(r).any() else np.nan for r in T["info"][:, :, 1]])
    T["n"] = n
    # unit check: q equals the report rows, no duplicate key, every report row once
    keys = [(str(it), f"{float(s)}", str(c)) for it, s, c in zip(T["item"], T["s"], T["cls"])]
    dq = [abs(T["q"][j] - float(rows[it][next(k for k in rows[it] if abs(float(k) - float(s)) < 1e-9)][c])) for j, (it, s, c) in enumerate(keys)]
    n_rep = sum(len(rows[it][k]) for it in rows for k in rows[it])
    chk = dict(rows=n, report_rows=n_rep, with_fields=int(len(idx)), without_fields=int(n - len(idx)), duplicates=int(n - len(set(keys))),
               q_maxabs=float(max(dq)) if dq else 0.0, table_rows_not_in_report=int(keep.sum() - len(idx)))
    chk["pass"] = chk["duplicates"] == 0 and chk["q_maxabs"] == 0.0 and n == n_rep
    return T, chk


def cams_join(T, cams):
    """add_cams on the rows with RBA fields; rows without fields keep NaN cameras (they are never flattened)."""
    add_cams(T, cams)
    T["cams_missing"] = int((np.isnan(T["focal"]) & T["has_fields"]).sum())
    return T


def gate_report(T):
    """Frozen gate, F9-literal gate and K2 (min2nf) gate side by side; literal must equal min2nf where nf = 3."""
    gf, _ = outcome_frozen(T); gl, _ = gate_f9(T, 0.0, "literal"); gm, om = gate_f9(T, 0.0, "min2nf")
    ff, fk = flat_final(T), flat_final(T, g=gm)
    nf = nf_of(T); f = T["has_fields"]
    return dict(nf={str(k): int(v) for k, v in zip(*np.unique(nf[f], return_counts=True))},
                literal_equals_min2nf_nf3=bool((gl[f & (nf == 3)] == gm[f & (nf == 3)]).all()),
                gate_open=dict(frozen=int(gf.sum()), literal=int(gl.sum()), min2nf=int(gm.sum())),
                flat=dict(frozen=int(ff.sum()), k2=int(fk.sum()), k2_only=int((fk & ~ff).sum()), frozen_only=int((ff & ~fk).sum()), both=int((fk & ff).sum())),
                outcomes={o: int((om == o).sum()) for o in ("open", "poor_fit", "no_evidence")})


def list_count(path):
    return sum(1 for l in open(path) if l.strip())


# ----------------------------------------------------------------------------------------------------------------------- self-test

def selftest(a):
    """OOD v2: the glue's per-copy join must equal load_table field by field, and apply_sets(min2nf) on it must reproduce
    k2_min2nf.json (test, min2nf) and test.json exactly."""
    npz, rep_p = os.path.join(a.rigor_dir, "tables", "test_vggt.npz"), os.path.join(a.rigor_dir, "base", "report_v3_vggt.json")
    Z = dict(np.load(npz)); rep = json.load(open(rep_p))
    tum = np.char.startswith(Z["item"].astype(str), "tum-"); rn = Z["proc"] == "rn"
    parts, checks = [], {}
    for name, keep in (("oodeth", rn & ~tum), ("oodeth_raw", ~rn & ~tum), ("oodtum", rn & tum), ("oodtum_raw", ~rn & tum)):
        T, chk = join(Z, rep, name, keep); checks[name] = chk; parts.append(T)
    L = load_table(npz, rep_p)
    ok_fields = {}
    for T in parts:
        st = T["set"][0]; m = L["set"] == st
        ok_fields[st] = all(np.array_equal(np.asarray(T[k]), np.asarray(L[k][m]), equal_nan=(np.asarray(T[k]).dtype.kind == "f"))
                            for k in ("item", "s", "cls", "q", "rel", "scene", "lr0", "lrm", "info", "regions", "hyp", "fname"))
    keys = parts[0].keys()
    U = {k: np.concatenate([P[k] for P in parts]) if isinstance(parts[0][k], np.ndarray) else None for k in keys}
    U["n"] = sum(P["n"] for P in parts)
    cams_join(U, a.cams)
    o = dict(c=0.0, sets={}); apply_sets(U, 0.0, o, "min2nf", verbose=False); o = _jr(o)
    k2 = json.load(open(os.path.join(a.f9_data, "k2_min2nf.json")))["test"]["min2nf"]
    tj = json.load(open(os.path.join(a.f9_data, "test.json")))
    d_k2, d_tj = tree_diff(o, k2), tree_diff(o, tj)
    res = dict(join=checks, join_equals_load_table=ok_fields, cams_missing=U["cams_missing"], gates=gate_report(U),
               diffs_vs_k2_min2nf=d_k2[:10], diffs_vs_test_json=d_tj[:10],
               prints_hi_final={st: o["sets"][st]["eval"]["f9"]["print_hi"] for st in sorted(o["sets"])},
               prints_hi_base={st: o["sets"][st]["eval"]["base"]["print_hi"] for st in sorted(o["sets"])})
    res["pass"] = (not d_k2 and not d_tj and all(c["pass"] for c in checks.values()) and all(ok_fields.values()) and U["cams_missing"] == 0)
    print(json.dumps(res, indent=1, default=float))
    print(f"[selftest] prints s>=0.04 final (processed): TUM {res['prints_hi_final']['oodtum']:.4f}  ETH3D {res['prints_hi_final']['oodeth']:.4f}; "
          f"tree diffs vs k2_min2nf.json {len(d_k2)}, vs test.json {len(d_tj)}; PASS={res['pass']}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=float)
    if not res["pass"]:
        raise SystemExit(1)


# ----------------------------------------------------------------------------------------------------------------------- E2

def _gpu_of(f):
    try:
        z = np.load(f, allow_pickle=True)
        return os.path.basename(f), str(z["gpu"]) if "gpu" in z.files else ""
    except Exception as e:
        return os.path.basename(f), "ERR " + repr(e)[:80]


def gpu_check(rba_dir, fnames, workers):
    files = [os.path.join(rba_dir, f) for f in fnames]
    with Pool(workers) as p:
        res = dict(p.map(_gpu_of, files, chunksize=64))
    bad = {f: g for f, g in res.items() if g != GPU}
    return dict(n=len(res), n_other=len(bad), examples=list(bad.items())[:5])


def rot_control(Zr, cams):
    """Rotation control (raw twins, traj_rot): flattened windows by class x total-angle bin, K2 and frozen gate; no harness rows."""
    n = len(Zr["item"])
    R = {k: v for k, v in Zr.items() if isinstance(v, np.ndarray) and len(v) == n} | {"n": n}
    R["lr0"], R["lrm"] = R["hyp"][:, 5], R["hyp"][:, 6]
    add_cams(R, cams)
    deg = np.array([float(json.load(open(os.path.join(sd, "meta.json")))["rot_total_deg"]) for sd in R["seq_dir"]])
    g, _ = gate_f9(R, 0.0, "min2nf")
    fk, ff = flat_final(R, g=g), flat_final(R)
    bins = (("[0,5)", (deg >= 0) & (deg < 5)), ("[5,10)", (deg >= 5) & (deg < 10)), ("[10,20]", (deg >= 10) & (deg <= 20)))
    tab = {}
    for c in ("scene", "print"):
        for bn, bm in bins:
            m = (R["cls"] == c) & bm
            tab[f"{c}/{bn}"] = dict(n=int(m.sum()), flat_k2=int(fk[m].sum()), flat_frozen=int(ff[m].sum()), gate_k2=int(g[m].sum()))
    return dict(n=n, cams_missing=R["cams_missing"], flat_k2=int(fk.sum()), flat_frozen=int(ff.sum()),
                share_flat_k2=float(fk.mean()) if n else None, by_bin=tab)


def k1(T, rows_paths, out_path):
    """K1 on windows flattened by K2 AND the frozen gate (prints and scenes), f8b_eval.test with the cost cue."""
    import f8b_eval                                              # imports rba_fullseq (torch): only when K1 rows are read
    g, _ = gate_f9(T, 0.0, "min2nf")
    fk, ff = flat_final(T, g=g), flat_final(T)
    both = set(str(f) for f in T["fname"][fk & ff])
    R = f8b_eval.load_rows(rows_paths)
    keep = [r for r in R if r["file"] in both]
    for r in keep:
        r["set"] = str(T["set"][0])
    tmp = out_path + ".rows_k2_and_frozen.jsonl"
    open(tmp, "w").write("".join(json.dumps(r) + "\n" for r in keep))
    res = dict(n_rows_all=len(R), n_both=len(both), n_rows_kept=len(keep), k2_only=int((fk & ~ff).sum()), frozen_only=int((ff & ~fk).sum()))
    if keep:
        f8b_eval.test(Namespace(rows=[tmp], cue="cost", out=out_path))
        res["test"] = json.load(open(out_path))
    return res


def verdict(ev, pc, s0_scene_n, rot, k1p):
    """Prereg section 6 reading, every number it uses."""
    b, f = ev["base"], ev["f9"]
    d = pc["prints_s>=0.04"]["f9-base"]
    P0 = b["print_hi"] >= 0.50
    C1 = dict(diff=d["diff"], ci=d["ci"], n=d["n"], n_clusters=d["n_clusters"], base=b["print_hi"], final=f["print_hi"],
              ci_below_0=d["ci"][1] < 0, final_le_030=f["print_hi"] <= 0.30, final_le_half_base=f["print_hi"] <= 0.5 * b["print_hi"])
    C1["holds"] = C1["ci_below_0"] and C1["final_le_030"] and C1["final_le_half_base"]
    C2 = dict(drop_pooled=f["scene_drop_pooled"], drop_worst_ge30=f["scene_drop_worst"],
              per_s={s: dict(n=v["n_scene"], base=v["scene_base"], final=v["scene"]) for s, v in f["per_s"].items() if float(s) > 0})
    C2["holds"] = C2["drop_pooled"] <= 0.02 and C2["drop_worst_ge30"] <= 0.05
    s0f = f["s0_scene_flat"]
    C3 = dict(rot_flat=rot["flat_k2"], rot_n=rot["n"], rot_share=rot["share_flat_k2"], s0_scene_flat=s0f, s0_scene_n=s0_scene_n,
              s0_scene_share=s0f / s0_scene_n if s0_scene_n else None)
    C3["holds"] = (rot["share_flat_k2"] is not None and rot["share_flat_k2"] <= 0.01) and (C3["s0_scene_share"] is not None and C3["s0_scene_share"] <= 0.01)
    if not P0:
        word = "NOT INFORMATIVE about the fix (P0 fails: base prints P(3D) s>=0.04 < 0.50)"
    elif C1["holds"] and C2["holds"] and C3["holds"]:
        word = "CONFIRMS"
    else:
        fail = [c for c, x in (("C1", C1), ("C2", C2), ("C3", C3)) if not x["holds"]]
        word = "NOT CONFIRMED (failing: " + ", ".join(fail) + ")"
        if C1["holds"]:
            word += "; lowers print P(3D) only at a cost to " + " and ".join({"C2": "real scenes (C2)", "C3": "pure rotations (C3)"}[c] for c in fail)
    K1 = None
    if k1p is not None:
        pr = k1p.get("test", {}).get("sets", {}).get(next(iter(k1p.get("test", {}).get("sets", {})), ""), {}).get("print")
        if pr is None or pr["n"] < 30:
            K1 = dict(n=pr["n"] if pr else 0, reading="too few to read")
        else:
            pe, td = pr["plane_err"], pr.get("tdir", {"diff": float("nan"), "ci": [float("nan")] * 2})
            ok = pe["ci"][1] < 0 and td["diff"] <= 0
            K1 = dict(n=pr["n"], plane_err_diff=pe["diff"], plane_err_ci=pe["ci"], tdir_diff=td["diff"], tdir_ci=td["ci"],
                      reading="K1 holds" if ok else "K1 does not hold")
    return dict(P0=dict(base_print_hi=b["print_hi"], holds=P0), C1=C1, C2=C2, C3=C3, verdict=word, K1=K1)


def run_e2(a):
    rep = json.load(open(a.report))
    res = dict(gpu_required=GPU, copies={})
    rot = rot_control(dict(np.load(a.table_rot)), a.cams_rot)
    res["rotation_control"] = rot
    lists = {"e2": a.list_rn, "e2_raw": a.list_raw}
    tabs = {"e2": a.table_rn, "e2_raw": a.table_raw}
    cams = {"e2": a.cams_rn, "e2_raw": a.cams_raw}
    k1rows = {"e2": a.k1_rows_rn, "e2_raw": a.k1_rows_raw}
    for name, root in COPIES:
        Z = dict(np.load(tabs[name]))
        keep = np.array([root in str(sd) for sd in Z["seq_dir"]])
        T, chk = join(Z, rep, name, keep)
        if not chk["pass"]:
            raise SystemExit(f"[{name}] join check failed: {chk}")
        cams_join(T, cams[name])
        if T["cams_missing"] > 0:
            raise SystemExit(f"[{name}] cams_missing = {T['cams_missing']} (FREEZE_E2 section 1 item 4): stop")
        gc = gpu_check(a.rba_dir, [str(f) for f in T["fname"][T["has_fields"]]], a.workers)
        if gc["n_other"] > 0:
            raise SystemExit(f"[{name}] rows from another GPU type: {gc}")
        n_list = list_count(lists[name])
        miss = dict(sequences_in_list=n_list, without_base=n_list - T["n"], with_base_without_fields=int((~T["has_fields"]).sum()))
        miss["over_1pct"] = bool(miss["without_base"] > 0.01 * n_list or miss["with_base_without_fields"] > 0.01 * n_list)
        o = dict(c=0.0, sets={}); apply_sets(T, 0.0, o, "min2nf", verbose=True); o = _jr(o)
        st = o["sets"][name]
        pr, sc = masks(T)
        s0n = int((sc & (T["s"] == 0)).sum())
        counts = {f"{c}/{s:g}": int(((T["cls"] == c) & (T["s"] == s)).sum()) for c in ("scene", "print") for s in sorted(set(T["s"]))}
        counts.update({f"scene_relief>=0.02/{s:g}": int((sc & (T["s"] == s)).sum()) for s in sorted(set(T["s"]))})
        pe = T["pose_err"] if "pose_err" in T else None
        k1p = k1(T, k1rows[name], os.path.join(os.path.dirname(os.path.abspath(a.out)), f"k1_{name}.json")) if k1rows[name] else None
        res["copies"][name] = dict(join=chk, cams_missing=T["cams_missing"], gpu=gc, missing=miss, gates=gate_report(T), counts=counts,
                                   n_clusters=int(len(set(T["scene"]))), eval=st["eval"], paired=st["paired"], switched=st["switched"],
                                   abstain=st["abstain_f9"], k1=k1p, verdict=verdict(st["eval"], st["paired"], s0n, rot, k1p))
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    for name in res["copies"]:
        v = res["copies"][name]["verdict"]
        print(f"== {name}: {v['verdict']}")
        print(f"   P0 base prints s>=0.04 {v['P0']['base_print_hi']:.4f}")
        c = v["C1"]
        print(f"   C1 final {c['final']:.4f} (base {c['base']:.4f}) diff {c['diff']:+.4f} [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] n {c['n']} clusters {c['n_clusters']} -> {c['holds']}")
        c = v["C2"]
        print(f"   C2 scene drop pooled {c['drop_pooled']:.4f} worst (n>=30) {c['drop_worst_ge30']:.4f} -> {c['holds']}")
        c = v["C3"]
        print(f"   C3 rotation flattened {c['rot_flat']}/{c['rot_n']} s=0 scenes flattened {c['s0_scene_flat']}/{c['s0_scene_n']} -> {c['holds']}")
        print(f"   K1 {v['K1']}")
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "e2"])
    ap.add_argument("--rigor_dir"); ap.add_argument("--cams"); ap.add_argument("--f9_data"); ap.add_argument("--out")
    for k in ("table_rn", "table_raw", "table_rot", "report", "cams_rn", "cams_raw", "cams_rot", "list_rn", "list_raw", "rba_dir"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--k1_rows_rn", nargs="*", default=[]); ap.add_argument("--k1_rows_raw", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    selftest(a) if a.mode == "selftest" else run_e2(a)


if __name__ == "__main__":
    main()
