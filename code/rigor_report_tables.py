"""Turns the CSVs of rigor_tables.py / prevalence_tables.py into the markdown tables of ops/reports/R9_rigor.md and R10_prevalence.md
(so the numbers in the reports are copied from files, not typed). Usage: rigor_report_tables.py OUT_DIR > tables.md"""
import csv, json, os, sys
import numpy as np

D = sys.argv[1]


def rd(name):
    return list(csv.DictReader(open(os.path.join(D, name))))


def fl(x):
    return float(x)


print("## variants (test, VGGT)")
dev = {r["variant"]: r for r in rd("dev_selection.csv")}
rows = rd("variants_summary.csv")
get = lambda v, st: next(r for r in rows if r["variant"] == v and r["set"] == st)
order = [("free lam (continuous)", "free lam (continuous)"), ("LR only", "LR only"), ("cluster-robust SE", "cluster-robust SE"), ("LR + floor", "LR + floor"),
         ("AND classical", "AND classical"), ("relief support", "relief support"), ("region max (final)", "region max (final)")]
extra = [("LR only, tau = 5000 (frozen tau, no region / floor)", None), ("region max, tau = 2000 (full-grid dev optimum)", "region max (grid pick)"),
         ("classical + our gate", "classical + our gate"), ("classical alone", "classical alone")]
print("| variant | dev pick | dev: print / scene drop / worst | TUM print, Δ vs base [CI] | TUM scene drop / worst | ETH print, Δ vs base [CI] | ETH scene drop / worst |")
print("|---|---|---|---|---|---|---|")
for v, dk in order + extra:
    d = dev.get(dk) if dk else None
    dv = "– | –" if d is None else f"{d['params']} | {fl(d['print_p3d_s>=0.04']):.3f} / {fl(d['scene_drop_pooled']):.3f} / {fl(d['scene_drop_worst']):.3f}"
    a, b = get(v, "oodtum"), get(v, "oodeth")
    f = lambda r: f"{fl(r['print_rule_s>=0.04']):.3f}, {fl(r['print_diff']):+.2f} [{fl(r['print_lo']):+.2f}, {fl(r['print_hi']):+.2f}]"
    g = lambda r: f"{fl(r['scene_drop_pooled']):.3f} [{fl(r['scene_lo']):+.3f}, {fl(r['scene_hi']):+.3f}] / {fl(r['scene_drop_worst']):.3f}"
    print(f"| {v} | {dv} | {f(a)} | {g(a)} | {f(b)} | {g(b)} |")
print(f"\nbase print P(3D) s>=0.04: TUM {fl(get('base model', 'oodtum')['print_base_s>=0.04']):.3f}, ETH {fl(get('base model', 'oodeth')['print_base_s>=0.04']):.3f}")
# dominance check against the final rule
fin = {st: get("region max (final)", st) for st in ("oodtum", "oodeth")}
dom = []
for v, _ in order[:-1] + extra[:2]:
    ok = all(fl(get(v, st)["print_rule_s>=0.04"]) <= fl(fin[st]["print_rule_s>=0.04"]) and fl(get(v, st)["scene_drop_pooled"]) <= fl(fin[st]["scene_drop_pooled"]) for st in fin)
    if ok:
        dom.append(v)
print("variants at least as good as the final rule on BOTH axes and BOTH sets:", dom or "none")
beaten = [v for v, _ in order[:-1] + extra[:2] if all(fl(get(v, st)["print_rule_s>=0.04"]) >= fl(fin[st]["print_rule_s>=0.04"]) and
                                                      fl(get(v, st)["scene_drop_pooled"]) >= fl(fin[st]["scene_drop_pooled"]) for st in fin)]
print("variants the final rule beats on both axes and both sets:", beaten)

print("\n## per-s print P(3D) of the final rule and base")
ps = rd("variants_per_s.csv")
for st in ("oodtum", "oodeth"):
    for cls in ("print", "scene"):
        r1 = [r for r in ps if r["variant"] == "region max (final)" and r["set"] == st and r["class"] == cls]
        print(st, cls, " ".join(f"s={fl(r['s']):g}: {fl(r['p3d_base']):.2f}->{fl(r['p3d']):.2f} (n={r['n']})" for r in r1))

print("\n## sensitivity")
sens = rd("sens_summary.csv")
names = []
for r in sens:
    if r["constant"] not in names:
        names.append(r["constant"])
print("| constant (frozen) | tested values | TUM print P(3D) range | ETH print P(3D) range | scene drop max (TUM / ETH) | band: values with both prints within ±0.05 of frozen and scene drop ≤ 0.02 | dev criterion passes for |")
print("|---|---|---|---|---|---|---|")
for c in names:
    R = [r for r in sens if r["constant"] == c]
    vals = sorted({fl(r["value"]) for r in R})
    fz = [fl(r["value"]) for r in R if r["frozen"] == "1"][0]
    pt = {fl(r["value"]): fl(r["test_print_p3d_s>=0.04"]) for r in R if r["set"] == "oodtum"}
    pe = {fl(r["value"]): fl(r["test_print_p3d_s>=0.04"]) for r in R if r["set"] == "oodeth"}
    dt = {fl(r["value"]): fl(r["test_scene_drop_pooled"]) for r in R if r["set"] == "oodtum"}
    de = {fl(r["value"]): fl(r["test_scene_drop_pooled"]) for r in R if r["set"] == "oodeth"}
    dp = {fl(r["value"]): int(r["dev_criterion_pass"]) for r in R if r["set"] == "oodtum"}
    band = [v for v in vals if abs(pt[v] - pt[fz]) <= 0.05 and abs(pe[v] - pe[fz]) <= 0.05 and dt[v] <= 0.02 and de[v] <= 0.02]
    devok = [v for v in vals if dp[v]]
    print(f"| {c} ({fz:g}) | {vals[0]:g} … {vals[-1]:g} ({len(vals)}) | {min(pt.values()):.3f} – {max(pt.values()):.3f} (frozen {pt[fz]:.3f}) | "
          f"{min(pe.values()):.3f} – {max(pe.values()):.3f} (frozen {pe[fz]:.3f}) | {max(dt.values()):.3f} / {max(de.values()):.3f} | "
          f"{band[0]:g} … {band[-1]:g} | {devok[0]:g} … {devok[-1]:g} |")

print("\n## detection")
au = rd("detect_auc.csv")
print("| score | TUM AUC s≥0.04 [CI] | TUM AUC s>0 | ETH AUC s≥0.04 [CI] | ETH AUC s>0 | TPR at the frozen rule's FPR (s≥0.04) TUM / ETH |")
print("|---|---|---|---|---|---|")
sc = []
for r in au:
    if r["score"] not in sc:
        sc.append(r["score"])
for s_ in sc:
    g = lambda st, grp: next(r for r in au if r["score"] == s_ and r["set"] == st and r["group"] == grp)
    print(f"| {s_} | {fl(g('oodtum', 's>=0.04')['auc']):.3f} [{fl(g('oodtum', 's>=0.04')['auc_lo']):.3f}, {fl(g('oodtum', 's>=0.04')['auc_hi']):.3f}] | "
          f"{fl(g('oodtum', 's>0')['auc']):.3f} | {fl(g('oodeth', 's>=0.04')['auc']):.3f} [{fl(g('oodeth', 's>=0.04')['auc_lo']):.3f}, {fl(g('oodeth', 's>=0.04')['auc_hi']):.3f}] | "
          f"{fl(g('oodeth', 's>0')['auc']):.3f} | {fl(g('oodtum', 's>=0.04')['tpr_at_frozen_fpr']):.2f} / {fl(g('oodeth', 's>=0.04')['tpr_at_frozen_fpr']):.2f} |")
print("\noperating point (prints flattened = TPR, scenes flattened = FPR):")
for r in rd("detect_operating_point.csv"):
    print(f"  {r['set']} {r['group']}: TPR {fl(r['tpr_prints_switched']):.3f} (n={r['n_print']}), FPR {fl(r['fpr_scenes_switched']):.4f} (n={r['n_scene']})")
print("\ncalibration transfer:")
for r in rd("detect_transfer.csv"):
    print(f"  {r['calibrated_on']}->{r['applied_to']} {r['score'][:40]:40s} TPR {fl(r['tpr_prints_s>=0.04']):.3f} FPR(s>=0.04) {fl(r['fpr_scenes_s>=0.04']):.4f} FPR(0<s<0.04) {fl(r['fpr_scenes_0<s<0.04']):.3f} FPR(s=0) {fl(r['fpr_scenes_s=0']):.3f}")
print("\nabstention (frozen rule), VGGT, per s: class: flat / keep_LR / keep_region / poor fit (flag2) / no evidence (flag0)")
for r in rd("detect_abstention.csv"):
    if r["class"] in ("print", "scene"):
        print(f"  {r['set']} s={fl(r['s']):g} {r['class']:5s} n={r['n']:>4s}: {fl(r['flat']):.2f} / {fl(r['keep_LR']):.2f} / {fl(r['keep_region']):.2f} / {fl(r['abstain_poor_fit_flag2']):.2f} / {fl(r['abstain_no_evidence_flag0']):.2f}")
print("\nrelief error (median |q - target|, base -> rba)")
for r in rd("detect_relief_error.csv"):
    print(f"  {r['set']} s={fl(r['s']):g} {r['class']:5s}: median {fl(r['median_err_base']):.3f} -> {fl(r['median_err_rba']):.3f}; mean clipped {fl(r['mean_clipped_err_base']):.3f} -> {fl(r['mean_clipped_err_rba']):.3f}")

print("\n## runtime")
for r in rd("runtime.csv"):
    if "/" not in r["model"]:
        print(f"  {r['model']:12s} n={r['n_sequences']:>6s} median {r['median_s']} p90 {r['p90_s']} p99 {r['p99_s']} mean {r['mean_s']} max {r['max_s']} | base model median {r['model_inference_median_s']}")

print("\n## per model")
for r in rd("permodel_summary.csv"):
    print(f"  {r['model']:12s} {r['set']:7s} print s=0.08 {fl(r['print_s0.08_base']):.3f}->{fl(r['print_s0.08_rule']):.3f}; s>=0.04 {fl(r['print_hi_base']):.3f}->{fl(r['print_hi_rule']):.3f}; "
          f"scene drop {fl(r['scene_drop_pooled']):.3f} [{fl(r['scene_drop_ci_lo(diff)']):+.3f},{fl(r['scene_drop_ci_hi(diff)']):+.3f}] worst {fl(r['scene_drop_worst']):.3f}; "
          f"switch prints {fl(r['switch_rate_prints_s>=0.04']):.2f}, scenes {fl(r['switch_rate_scenes_s>0']):.3f}; relief err scene {fl(r['scene_relief_err_base']):.3f}->{fl(r['scene_relief_err_rule']):.3f}, "
          f"print {fl(r['print_relief_err_base']):.3f}->{fl(r['print_relief_err_rule']):.3f}; share 3D scenes q>1.5 {fl(r['share_3D_scenes_with_q>1.5']):.2f}")
dg = json.load(open(os.path.join(D, "permodel_eth_diagnostics.json")))
for m, d in dg.items():
    print(f"  {m}: lost {d['lost']}/{d['n_scene_rows_3D_in_base']}; by q {d['lost_rate_by_q']}; by GT relief {d['lost_rate_by_gt_relief']}; top3 share {d['top3_recordings_share_of_lost']:.2f}; "
          f"by s {d['lost_rate_by_s']}; err before/after {d['lost_relief_err_before_after']}")
    print("      top recordings:", [(r[0], r[1], r[2], r[3]) for r in d["lost_by_recording"][:5]])
    if "lost_also_flattened_by_vggt" in d:
        print(f"      also flattened by VGGT: {d['lost_also_flattened_by_vggt']:.2f}; VGGT flat rate on the same items {d['vggt_flat_rate_on_same_items']:.3f}")

print("\n## environment bootstrap")
for r in rd("env_bootstrap.csv"):
    print(f"  {r['set']:7s} {r['cluster_level']:36s} {r['metric']:12s} clusters {r['n_clusters']:>3s}: {fl(r['diff']):+.4f} [{fl(r['lo']):+.4f}, {fl(r['hi']):+.4f}] n={r['n_rows']}")
for r in rd("env_per_environment.csv"):
    print("  env", r)
print("  leave-one-out:", rd("env_leave_one_out.csv"))
