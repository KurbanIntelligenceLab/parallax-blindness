"""Print the R2 tables (markdown) from the copied result files. usage: python3 r2_make_tables.py <paired.json> <run:step> [<run:step> ...]
Local layout: ops/reports/scratch_results/r2/<run>_s<step>/{report_v3_vggt.json,g2c_co3d.json,g2c_eth3d.json,report_g2d_vggt.json}"""
import json, sys
sys.path.insert(0, ".")
from r2_g2c_paired import paired
RES = "<local_root>/ops/reports/scratch_results"
pj = json.load(open(sys.argv[1])); runs = [a.split(":") for a in sys.argv[2:]]
names = [f"{r}" for r, _ in runs]
f = lambda x: f"{x:.2f}"
def cell(st, cls, s, r):
    v = pj[f"{st}|{cls}|{s}|{r}|vs_base"]
    sig = "*" if v["significant"] else ""
    return f"{f(v['p_ft'])} ({v['diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]){sig}"
for st, title in (("oodtum", "TUM"), ("oodeth", "ETH3D"), ("oodtum_raw", "TUM ham"), ("oodeth_raw", "ETH3D ham")):
    print(f"\n{title}: sınıf, s | n | hazır | v1d_s | " + " | ".join(names))
    for cls, s in (("print", 0.08), ("print", 0.16), ("scene", 0.0), ("scene", 0.08), ("scene", 0.16)):
        k = f"{st}|{cls}|{s}|{names[0]}|vs_base"; v = pj[k]
        v1 = pj[f"{st}|{cls}|{s}|v1d_s|vs_base"]
        print(f"{cls} s={s} | n={v['n_items']}/{v['n_groups']}g | {f(v['p_base'])} | {f(v1['p_ft'])} ({v1['diff']:+.2f} [{v1['ci95'][0]:+.2f}, {v1['ci95'][1]:+.2f}]) | " + " | ".join(cell(st, cls, s, r) for r in names))
print("\nvs v1d_s (paired, ft=R2 run, base=v1d_s): diff [CI]")
for st in ("oodtum", "oodeth"):
    for cls, s in (("print", 0.08), ("print", 0.16), ("scene", 0.0), ("scene", 0.08), ("scene", 0.16)):
        print(st, cls, s, " | ".join(f"{r}: {pj[f'{st}|{cls}|{s}|{r}|vs_v1d_s']['diff']:+.2f} [{pj[f'{st}|{cls}|{s}|{r}|vs_v1d_s']['ci95'][0]:+.2f}, {pj[f'{st}|{cls}|{s}|{r}|vs_v1d_s']['ci95'][1]:+.2f}]" for r in names))
# F3 hollow face
b3 = json.load(open(f"{RES}/g2d/images_vggt.json")); v3 = json.load(open(f"{RES}/g2d/report_g2d_vggt.json"))
rows = [("hazır", b3), ("v1d_s", v3)] + [(f"{r}", json.load(open(f"{RES}/r2/{r}_s{st}/report_g2d_vggt.json"))) for r, st in runs]
for fam in ("f3", "f3tex"):
    ss = [x["s"] for x in b3[fam]["per_s"]]
    print(f"\n{fam} P(convex on hollow) n={b3[fam]['n_items']}: s | " + " | ".join(str(s) for s in ss))
    for nm, d in rows:
        print(nm, "|", " | ".join(f(x["p_convex_on_hollow"]) for x in d[fam]["per_s"]), "| crossover_s", f"{d[fam]['crossover_s']:.3f}" if d[fam].get("crossover_s") else d[fam].get("crossover_s"))
# G2.c
G = f"{RES}/g2c"
def g2c(co, et):
    c = json.load(open(co))["summary"]["auc30"]; e = json.load(open(et))["summary"]
    return c["mean"], c["ci95"], e["pi3_kf5/depthcam_icp_overall"]["mean"], e["pi3_kf5/depth_absrel"]["mean"]
print("\nG2.c: CO3D AUC@30 | ETH kf5 depthcam Overall | ETH kf5 AbsRel")
for nm, co, et in [("hazır", f"{G}/vggt_base_co3d.json", f"{G}/vggt_base_eth3d.json"), ("v1d_s", f"{G}/g2c_v1d_s_s1000_co3d.json", f"{G}/g2c_v1d_s_s1000_eth3d.json")] + [(r, f"{RES}/r2/{r}_s{st}/g2c_co3d.json", f"{RES}/r2/{r}_s{st}/g2c_eth3d.json") for r, st in runs]:
    a, ci, o, ab = g2c(co, et); print(nm, f"{a:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {o:.3f} | {ab:.4f}")
for r, st in runs:
    for key in ("depthcam_icp_overall", "depth_absrel"):
        print(r, key, json.dumps(paired(f"{G}/vggt_base_eth3d.json", f"{RES}/r2/{r}_s{st}/g2c_eth3d.json", key=key)))
