"""R2b: result tables of the picked checkpoint next to base VGGT and r2_mix (markdown, numbers only; the report text is written by hand).
Local layout (ops/reports/scratch_results):
  base/report_v3_vggt.json, g2c/vggt_base_{co3d,eth3d}.json, g2d/images_vggt.json                    base VGGT
  r2/<name>/{report_v3_vggt.json, g2c_co3d.json, g2c_eth3d.json, report_g2d_vggt.json}               r2_mix_s1500 and the pick
  rba_offline/<name>rba_vggt.json (rba_test_eval.py output), g2d_rba/<name>rba_report_g2d_vggt.json  RBA-select on top; base: base_rba_vggt.json
usage: python3 r2b_tables.py <pick name, e.g. r2g2_s1000> [--ref r2_mix_s1500]
"""
import argparse, json, os
from r2b_pooled import paired
from r2_g2c_paired import paired as g2c_paired

RES = "<local_root>/ops/reports/scratch_results"
SETS = (("oodtum", "TUM"), ("oodeth", "ETH3D"))
CELLS = [("print", 0.08), ("print", 0.16), ("scene", "pos"), ("scene", 0.0), ("scene", 0.01), ("scene", 0.02)]


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def fmt(r):
    if r is None:
        return "-"
    s = f"{r['p_ft']:.2f} ({r['diff']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}])"
    return s + ("*" if r["significant"] else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pick"); ap.add_argument("--ref", default="r2_mix_s1500")
    a = ap.parse_args()
    names = [a.ref, a.pick]
    base = json.load(open(f"{RES}/base/report_v3_vggt.json"))
    reps = {n: json.load(open(f"{RES}/r2/{n}/report_v3_vggt.json")) for n in names}
    print("## Gate 2, OOD test (paired vs base, scene-cluster bootstrap; * = CI excludes 0)\n")
    print("| set | cell | n (items/scenes) | base | " + " | ".join(names) + " |\n|---|---|---|---|" + "---|" * len(names))
    for st, title in SETS:
        for cls, lv in CELLS:
            rows = [paired(base[f"f1_{st}_rows"], reps[n][f"f1_{st}_rows"], base[f"f1_{st}_relief"], cls, lv) for n in names]
            if rows[0] is None:
                continue
            lab = {"pos": "s>0 pooled"}.get(lv, f"s={lv}")
            print(f"| {title} | {'baskı' if cls == 'print' else 'sahne'} {lab} | {rows[0]['n']}/{rows[0]['n_scenes']} | {rows[0]['p_base']:.2f} | " + " | ".join(fmt(r) for r in rows) + " |")
    print("\n## G2.d, F3 hollow face P(convex)\n")
    b3 = json.load(open(f"{RES}/g2d/images_vggt.json"))
    g2d = {"base": b3, **{n: json.load(open(f"{RES}/r2/{n}/report_g2d_vggt.json")) for n in names}}
    for fam in ("f3", "f3tex"):
        ss = [x["s"] for x in b3[fam]["per_s"]]
        print(f"{fam}: s = " + " | ".join(str(s) for s in ss))
        for nm, d in g2d.items():
            print(f"  {nm:16s} " + " | ".join(f(x["p_convex_on_hollow"]) for x in d[fam]["per_s"]) + f"   crossover {f(d[fam].get('crossover_s') if not isinstance(d[fam].get('crossover_s'), str) else None, 4)}")
    print("\n## G2.c (CO3D AUC@30 [95% CI] | ETH3D kf5 depthcam Overall | ETH3D kf5 AbsRel | paired AbsRel change)\n")
    G = f"{RES}/g2c"
    def g2c(co, et):
        c = json.load(open(co))["summary"]["auc30"]; e = json.load(open(et))["summary"]
        return c["mean"], c["ci95"], e["pi3_kf5/depthcam_icp_overall"]["mean"], e["pi3_kf5/depth_absrel"]["mean"]
    for nm, co, et in [("base", f"{G}/vggt_base_co3d.json", f"{G}/vggt_base_eth3d.json")] + [(n, f"{RES}/r2/{n}/g2c_co3d.json", f"{RES}/r2/{n}/g2c_eth3d.json") for n in names]:
        x, ci, o, ab = g2c(co, et)
        extra = ""
        if nm != "base":
            p = g2c_paired(f"{G}/vggt_base_eth3d.json", et, key="depth_absrel")
            extra = f" | {p['rel_change']:+.1%} [{p['ci95'][0]:+.1%}, {p['ci95'][1]:+.1%}]"
        print(f"  {nm:16s} {x:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {o:.3f} | {ab:.4f}{extra}")
    print("\n## RBA-select (frozen rule) on top: final-rule P(3D) per set (print s=0.08 / 0.16; scene pooled s>0, s=0)\n")
    rb = {"base": f"{RES}/rba_offline/base_rba_vggt.json", **{n: f"{RES}/rba_offline/{n}rba_vggt.json" for n in names}}
    for nm, p in rb.items():
        if not os.path.exists(p):
            print(f"  {nm}: missing {p}"); continue
        d = json.load(open(p))
        for st, title in SETS:
            S = d["sets"][st]; pr = S["paired"]; ps = S["rules"]["final"]["per_s"]; pb = S["rules"]["base"]["per_s"]
            t = lambda k: f"{pr[k]['base']:.2f}->{pr[k]['final']:.2f} ({pr[k]['diff']:+.3f} [{pr[k]['ci'][0]:+.3f}, {pr[k]['ci'][1]:+.3f}])"
            print(f"  {nm:16s} {title}: print s=0.08 {t('print_s0.08')}; s=0.16 {t('print_s0.16')}; scene s>0 {t('scene_s>0')}; scene s=0 {t('scene_s0')}; "
                  f"scene s=0.01 {pb['0.01'][2]:.2f}->{ps['0.01'][2]:.2f}, s=0.02 {pb['0.02'][2]:.2f}->{ps['0.02'][2]:.2f}; switched {S['switched_final']}")
    print("\n## G2.d with RBA-select on top (F3 hollow P(convex), F3tex, illusion stereo/GT, TUM pilot AUC at s=0.005)\n")
    gr = {"base": f"{RES}/g2d_rba/base_rba_report_g2d_vggt.json", **{n: f"{RES}/g2d_rba/{n}rba_report_g2d_vggt.json" for n in names}}
    for nm, p in gr.items():
        if not os.path.exists(p):
            print(f"  {nm}: missing {p}"); continue
        d = json.load(open(p))
        f3 = {x["s"]: x["p_convex_on_hollow"] for x in d["f3"]["per_s"]}; f3t = {x["s"]: x["p_convex_on_hollow"] for x in d["f3tex"]["per_s"]}
        tum = {x["s"]: x["auc"] for x in d["tum"]}
        print(f"  {nm:16s} F3 s=0.005 {f(f3.get(0.005))} s=0.01 {f(f3.get(0.01))}; F3tex s=0.005 {f(f3t.get(0.005))} s=0.01 {f(f3t.get(0.01))}; "
              f"illusion stereo/GT {f(d['illusion']['stereo_over_gt_median'])}; TUM pilot AUC s=0.005 {f(tum.get(0.005))}")


if __name__ == "__main__":
    main()
