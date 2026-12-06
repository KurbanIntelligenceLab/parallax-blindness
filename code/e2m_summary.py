"""E2M: one table from the six per-model glue outputs (e2m_eval.py run -> e2_<model>.json), plus VGGT's E2 read for reference.

Reads only the glue outputs (no recomputation): prereg verdict (P0, C1, C2, C3, K1) per model, and the descriptive Table 1 columns:
prints P(3D) at s = 0.08 and pooled s >= 0.04, base -> final (K2) and -> frozen gate; scene cost pooled over s > 0 and at the worst
level (>= 30 scenes) for K2 and the frozen gate; rotation control flattened; missing-data and GPU checks.
Usage: e2m_summary.py --eval_dir DIR [--vggt e2.json] [--out table.json]"""
import argparse, json, os

MODELS = ["vggt", "pi3", "pi3x", "mapanything", "da3", "cut3r", "dust3r"]


def row(name, res):
    c = res["copies"]["e2"]; v = c["verdict"]; ev = c["eval"]
    def ps(rule, s):
        x = ev[rule]["per_s"].get(s)
        return None if x is None else x["print"]
    out = dict(model=name, verdict=v["verdict"], P0=v["P0"]["base_print_hi"],
               C1_final=v["C1"]["final"], C1_diff=v["C1"]["diff"], C1_ci=v["C1"]["ci"], C1=v["C1"]["holds"],
               C2_pooled=v["C2"]["drop_pooled"], C2_worst=v["C2"]["drop_worst_ge30"], C2=v["C2"]["holds"],
               C3_rot=f"{v['C3']['rot_flat']}/{v['C3']['rot_n']}", C3_s0=f"{v['C3']['s0_scene_flat']}/{v['C3']['s0_scene_n']}", C3=v["C3"]["holds"],
               K1=(v["K1"] or {}).get("reading"), K1_n=(v["K1"] or {}).get("n"),
               p008_base=ev["base"]["per_s"]["0.08"]["print"], p008_k2=ps("f9", "0.08"), p008_frozen=ps("frozen", "0.08"),
               phi_base=ev["base"]["print_hi"], phi_k2=ev["f9"]["print_hi"], phi_frozen=ev["frozen"]["print_hi"],
               scene_k2=(ev["f9"]["scene_drop_pooled"], ev["f9"]["scene_drop_worst"]),
               scene_frozen=(ev["frozen"]["scene_drop_pooled"], ev["frozen"]["scene_drop_worst"]),
               missing=c["missing"], gpu_other=c["gpu"]["n_other"], cams_missing=c["cams_missing"], n_clusters=c["n_clusters"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True); ap.add_argument("--vggt", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for m in MODELS:
        p = a.vggt if m == "vggt" else os.path.join(a.eval_dir, m, f"e2_{m}.json")
        if p and os.path.exists(p):
            rows.append(row(m, json.load(open(p))))
        else:
            rows.append(dict(model=m, verdict="NO OUTPUT"))
    for r in rows:
        if "P0" not in r:
            print(f"{r['model']:12s} {r['verdict']}"); continue
        print(f"{r['model']:12s} {r['verdict']}")
        print(f"   P0 {r['P0']:.3f} | C1 final {r['C1_final']:.3f} diff {r['C1_diff']:+.3f} [{r['C1_ci'][0]:+.3f}, {r['C1_ci'][1]:+.3f}] {r['C1']}"
              f" | C2 {100 * r['C2_pooled']:.2f} / {100 * r['C2_worst']:.2f} pp {r['C2']} | C3 rot {r['C3_rot']} s0 {r['C3_s0']} {r['C3']}"
              f" | K1 {r['K1']} (n {r['K1_n']})")
        print(f"   Table 1: prints s=0.08 {100 * r['p008_base']:.0f} -> {100 * r['p008_k2']:.0f} (K2) / {100 * r['p008_frozen']:.0f} (frozen);"
              f" scene cost K2 {100 * r['scene_k2'][0]:.1f} / {100 * r['scene_k2'][1]:.1f}, frozen {100 * r['scene_frozen'][0]:.1f} / {100 * r['scene_frozen'][1]:.1f}"
              f" | missing {r['missing']} gpu_other {r['gpu_other']} cams_missing {r['cams_missing']} clusters {r['n_clusters']}")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
