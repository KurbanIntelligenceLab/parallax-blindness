"""V1: evaluation of video depth models on the E3 subset of the OOD v2 twins (processed copy): P(3D) of prints and scenes per s and
pooled over s >= 0.04, base vs the frozen RBA-select rule, next to VGGT (e3_eval.load of the stored 4-frame tables).

Per model (vd_infer.py output dir, refine_ba.py --decision select --lr_thresh inf --regions 3 dir), per row (a sequence = one class of a pair):
  q_raw  relief ratio with inverse depth = disparity as output (metric models: 1/depth); no GT                (conversion 'raw')
  q_aff  the same after a scale-and-shift fit of the disparity to the GT inverse depth of the SCENE twin      (conversion 'aff')
  switch the frozen rule fires (a6_common.rule_record: gate AND LR0 > 5000 AND LR0 >= LR-1 AND max 3x3 gain < 0.3); q after = 0
The rule always acts on the GT-free 'raw' input of RBA, so base-vs-rule uses q_raw. "Read as 3D" = q > 0.5. Scenes enter only with GT
relief >= 0.02. 95 % CIs: percentile bootstrap over scene clusters (ood_scenes), 2000 draws, seed 0.
Usage: python vd_eval.py --subset S --model NAME --model_dir D [--rba_dir D] --out OUT.json
       python vd_eval.py report --jsons a.json b.json ... --vggt nf4.npz --out table.md [--restrict subset_nf8.json]
--restrict keeps only the pairs of that subset file (4-frame results on the pairs that also have an 8-frame twin).
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vd_common as V
from a6_common import boot_ci, rule_record
from ood_scenes import ood_scene

POOL_MIN_S = 0.04
REL_MIN = 0.02


def key_of(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def collect(subset, model_dir, rba_dir=None):
    """Row arrays for one model; rows = scene and print sequence of every pair (2 x n_pairs). Missing outputs give NaN."""
    rows = {k: [] for k in ("pid", "cls", "set", "s", "rel", "group", "q_raw", "q_aff", "switch", "outcome", "init_rot_err")}
    for p in subset["pairs"]:
        gt = np.load(os.path.join(p["rn"]["scene"], "gt_depth.npz"))["depth"][0].astype(np.float64)
        zs = {c: (np.load(os.path.join(model_dir, key_of(p["rn"][c]) + ".npz"), allow_pickle=True)
                  if os.path.exists(os.path.join(model_dir, key_of(p["rn"][c]) + ".npz")) else None) for c in ("scene", "print")}
        ab = None
        if zs["scene"] is not None:
            kind = str(zs["scene"]["kind"]); r0 = zs["scene"]["raw"][0].astype(np.float64)
            ab = V.fit_affine(r0 if kind == "disp" else 1.0 / np.maximum(r0, 1e-6), gt)
        for c in ("scene", "print"):
            z = zs[c]
            if z is None:
                q_raw = q_aff = np.nan; sw, oc, ie = False, "missing", np.nan
            else:
                kind = str(z["kind"]); r0 = z["raw"][0].astype(np.float64)
                qs = []
                for conv in ("raw", "aff"):
                    rp, rg, _ = V.relief_inv(V.inv_depth(r0, kind, conv, ab), gt)
                    qs.append(rp / max(rg, 1e-9) if rg == rg else np.nan)
                q_raw, q_aff = qs
                if rba_dir is not None and os.path.exists(os.path.join(rba_dir, key_of(p["rn"][c]) + ".npz")):
                    rec = rule_record(np.load(os.path.join(rba_dir, key_of(p["rn"][c]) + ".npz"), allow_pickle=True))
                    sw, oc = bool(rec["switch"]), rec["outcome"]
                else:
                    sw, oc = False, "missing" if rba_dir is not None else "none"
                ie = float(np.nanmedian(z["init_rot_err"])) if "init_rot_err" in z.files else np.nan
            rows["pid"].append(p["pid"]); rows["cls"].append(c); rows["set"].append(p["set"]); rows["s"].append(float(p["s"]))
            rows["rel"].append(float(p["rel"])); rows["group"].append(ood_scene(p["rec"]))
            rows["q_raw"].append(q_raw); rows["q_aff"].append(q_aff); rows["switch"].append(sw); rows["outcome"].append(oc)
            rows["init_rot_err"].append(ie)
    return {k: np.array(v) for k, v in rows.items()}


def stat(ind, group):
    """mean, 95 % CI (scene-cluster bootstrap), n of an indicator vector (NaN = excluded)."""
    ok = ~np.isnan(ind)
    if ok.sum() == 0:
        return [None, None, None, 0]
    ci = boot_ci(ind[ok], groups=group[ok])
    return [float(ind[ok].mean()), ci[0], ci[1], int(ok.sum())]


def summarize(q, cls, s, rel, group, sw=None, set_=None):
    """P(3D) per s and pooled s >= 0.04 for prints and scenes (GT relief >= 0.02); q after the rule when sw is given.
    Also the paired scene cost (base minus rule, pooled and per s)."""
    qa = np.where(sw, 0.0, q) if sw is not None else q
    out = {"per_s": {}, "pooled": {}}
    for tag, qq in (("base", q), ("rule", qa)):
        if tag == "rule" and sw is None:
            continue
        ind = np.where(np.isnan(qq), np.nan, (qq > 0.5).astype(float))
        for c in ("print", "scene"):
            m = (cls == c) & ((rel >= REL_MIN) if c == "scene" else True)
            for sv in sorted(set(s.tolist())):
                mm = m & (np.abs(s - sv) < 1e-9)
                out["per_s"].setdefault(f"{sv:g}", {})[f"{c}_{tag}"] = stat(np.where(mm, ind, np.nan)[mm], group[mm])
            mm = m & (s >= POOL_MIN_S - 1e-9)
            out["pooled"][f"{c}_{tag}"] = stat(ind[mm], group[mm])
    if sw is not None:
        ib = np.where(np.isnan(q), np.nan, (q > 0.5).astype(float)); ia = np.where(np.isnan(qa), np.nan, (qa > 0.5).astype(float))
        for c in ("print", "scene"):
            m = (cls == c) & ((rel >= REL_MIN) if c == "scene" else True) & (s >= POOL_MIN_S - 1e-9)
            d = (ib - ia)[m]
            out["pooled"][f"{c}_drop"] = stat(d, group[m])
            out["pooled"][f"{c}_flattened"] = stat(np.where(np.isnan(q[m]), np.nan, sw[m].astype(float)), group[m])
    return out


def vggt_rows(npz, restrict=None):
    """VGGT reference rows from an E3 table (nf4.npz / nf8.npz; the final pipeline = frozen rule + K2, the same as the frozen rule at
    nf >= 2). restrict: optional JSON with 'pairs' (pid list) to keep only those pairs."""
    import e3_eval
    T = e3_eval.load(npz)
    keep = np.ones(T["n"], bool)
    if restrict:
        pids = {p["pid"] for p in json.load(open(restrict))["pairs"]}
        keep = np.array([p in pids for p in T["pid"]])
    return dict(q=T["q"][keep], q_final=T["q_final"][keep], cls=T["cls"][keep], s=T["s"][keep], rel=T["rel"][keep],
                group=T["scene"][keep], flat=T["flat"][keep], n_pairs=int(keep.sum()) // 2)


def cmd_run(a):
    subset = json.load(open(a.subset))
    if a.restrict:                                   # e.g. the 4-frame results on the pairs whose 8-frame twin exists
        keep = {p["pid"] for p in json.load(open(a.restrict))["pairs"]}
        subset = dict(subset, pairs=[p for p in subset["pairs"] if p["pid"] in keep])
    R = collect(subset, a.model_dir, a.rba_dir)
    res = {"model": a.model, "n_rows": int(len(R["pid"])), "missing_model": int(np.isnan(R["q_raw"]).sum()),
           "outcomes": {o: int((R["outcome"] == o).sum()) for o in sorted(set(R["outcome"].tolist()))},
           "init_rot_err_deg_median": float(np.nanmedian(R["init_rot_err"])) if np.isfinite(R["init_rot_err"]).any() else None}
    sw = R["switch"] if a.rba_dir else None
    for conv in ("raw", "aff"):
        res[conv] = summarize(R[f"q_{conv}"], R["cls"], R["s"], R["rel"], R["group"], sw if conv == "raw" else None)
    if a.save_rows:
        np.savez_compressed(a.save_rows, **R)
    json.dump(res, open(a.out, "w"), indent=1)
    p = res["raw"]["pooled"]
    print(a.model, "n", res["n_rows"], "missing", res["missing_model"], "outcomes", res["outcomes"])
    for k, v in p.items():
        print(f"  raw pooled {k}: {v}")
    print("  aff pooled", {k: v for k, v in res["aff"]["pooled"].items()})


def fmt(x):
    return "n/a" if x is None or x[0] is None else f"{100 * x[0]:.1f} [{100 * x[1]:.1f}, {100 * x[2]:.1f}] (n {x[3]})"


def cmd_report(a):
    out = []
    V_ = vggt_rows(a.vggt, a.restrict)
    vb = summarize(V_["q"], V_["cls"], V_["s"], V_["rel"], V_["group"], V_["flat"])
    res = [json.load(open(j)) for j in a.jsons]
    names = ["VGGT (E3 4-frame tables)"] + [r["model"] for r in res]
    out.append("| model | prints 3D base % | prints 3D rule % | scenes 3D base % | scenes 3D rule % | scene cost pp |\n|---|---|---|---|---|---|")
    for nm, S in zip(names, [vb] + [r["raw"] for r in res]):
        p = S["pooled"]
        out.append(f"| {nm} | {fmt(p['print_base'])} | {fmt(p.get('print_rule'))} | {fmt(p['scene_base'])} | {fmt(p.get('scene_rule'))} | {fmt(p.get('scene_drop'))} |")
    for conv in ("aff",):
        out.append(f"\nConversion '{conv}' (scale-and-shift to the scene GT), base only:\n\n| model | prints 3D % | scenes 3D % |\n|---|---|---|")
        for r in res:
            p = r[conv]["pooled"]; out.append(f"| {r['model']} | {fmt(p['print_base'])} | {fmt(p['scene_base'])} |")
    levels = sorted(vb["per_s"], key=float)
    for nm, S in zip(names, [vb] + [r["raw"] for r in res]):
        out.append(f"\n{nm}, per s (base -> rule):\n\n| s | prints base | prints rule | scenes base | scenes rule |\n|---|---|---|---|---|")
        for sv in levels:
            d = S["per_s"].get(sv, {})
            out.append(f"| {sv} | {fmt(d.get('print_base'))} | {fmt(d.get('print_rule'))} | {fmt(d.get('scene_base'))} | {fmt(d.get('scene_rule'))} |")
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out[:12]))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--jsons", nargs="+", required=True)
        ap.add_argument("--vggt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--restrict")
        return cmd_report(ap.parse_args())
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True); ap.add_argument("--model", required=True); ap.add_argument("--model_dir", required=True)
    ap.add_argument("--rba_dir"); ap.add_argument("--out", required=True); ap.add_argument("--save_rows"); ap.add_argument("--restrict")
    cmd_run(ap.parse_args())


if __name__ == "__main__":
    main()
