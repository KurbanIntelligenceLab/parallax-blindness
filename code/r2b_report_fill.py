"""R2b: the numbers of ops/reports/R2b_retrain.md, printed as markdown (Turkish labels), from the local copies in ops/reports/scratch_results.
usage: python3 r2b_report_fill.py [pick, default r2g2_s1500] [ref, default r2_mix_s1500]
Prints (1) the ooddev table, (2) the combined test table (plain model and RBA-select on top, hazir / ref / pick), (3) paired differences with 95% CIs."""
import json, os, sys
from r2b_pooled import paired
from r2_g2c_paired import paired as g2c_paired

RES = "<local_root>/ops/reports/scratch_results"
pick = sys.argv[1] if len(sys.argv) > 1 else "r2g2_s1500"; ref = sys.argv[2] if len(sys.argv) > 2 else "r2_mix_s1500"


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def dev_table():
    d = json.load(open(f"{RES}/r2b/dev_selection.json"))
    out = ["| kontrol noktası | sahne P(3D) farkı, s>0 toplu | en kötü s düzeyi | baskı P(3D), s≥0.04 | val | uygun |", "|---|---|---|---|---|---|",
           "| hazır VGGT | - | - | 0.921 | - | - |"]
    for r in d["rows"]:
        name = r["tag"].replace("_step", " ")
        mark = " **(seçilen)**" if r["tag"] == d["pick"] else ""
        el = "referans" if r["reference"] else ("evet" if r["eligible"] else "hayır")
        val = "-" if r["ok_val"] is None else ("geçti" if r["ok_val"] else "kaldı")
        gain = -r["scene_drop_pooled_spos"]; worst = -r["scene_drop_worst_all_levels"]
        out.append(f"| {name}{mark} | {gain:+.3f} | {(min(worst, 0) if min(worst, 0) < 0 else 0.0):+.3f} (s={r['worst_level_all']:g}) | {r['print_pooled_hi']:.3f} | {val} | {el} |")
    return "\n".join(out), d


def main():
    t, d = dev_table()
    print("### ooddev\n" + t + "\n")
    base = json.load(open(f"{RES}/base/report_v3_vggt.json"))
    rep = {n: json.load(open(f"{RES}/r2/{n}/report_v3_vggt.json")) for n in (ref, pick)}
    rb = {"base": f"{RES}/rba_offline/base_rba_vggt.json", ref: f"{RES}/rba_offline/{ref}rba_vggt.json", pick: f"{RES}/rba_offline/{pick}rba_vggt.json"}
    rbj = {k: (json.load(open(p)) if os.path.exists(p) else None) for k, p in rb.items()}
    g2d = {"base": json.load(open(f"{RES}/g2d/images_vggt.json")), **{n: json.load(open(f"{RES}/r2/{n}/report_g2d_vggt.json")) for n in (ref, pick)}}
    g2dr = {k: (json.load(open(p)) if os.path.exists(p) else None) for k, p in {"base": f"{RES}/g2d_rba/base_rba_report_g2d_vggt.json", ref: f"{RES}/g2d_rba/{ref}rba_report_g2d_vggt.json", pick: f"{RES}/g2d_rba/{pick}rba_report_g2d_vggt.json"}.items()}
    cells = [("print", 0.08), ("print", 0.16), ("scene", "pos"), ("scene", 0.01), ("scene", 0.02)]
    print("### test (P(3D); each cell: plain model | + RBA-select)\n")
    print("| küme | ölçü | n | hazır | r2_mix | **seçilen** | hazır+RBA | r2_mix+RBA | seçilen+RBA |\n|---|---|---|---|---|---|---|---|---|")
    diffs = []
    for st, title in (("oodtum", "TUM"), ("oodeth", "ETH3D")):
        for cls, lv in cells:
            p = {n: paired(base[f"f1_{st}_rows"], rep[n][f"f1_{st}_rows"], base[f"f1_{st}_relief"], cls, lv) for n in (ref, pick)}
            lab = f"{'baskı' if cls == 'print' else 'sahne'} s{'>0' if lv == 'pos' else '=' + str(lv)}"
            def rba(k):
                j = rbj.get(k)
                if j is None:
                    return "-"
                S = j["sets"][st]
                if lv == "pos":
                    return f2(S["paired"]["scene_s>0"]["final"])
                v = S["rules"]["final"]["per_s"][str(lv)]
                return f2(v[0] if cls == "print" else v[2])
            if lv == "pos":
                rbase = f2(rbj["base"]["sets"][st]["paired"]["scene_s>0"]["final"]) if rbj["base"] else "-"
            else:
                rbase = rba("base")
            print(f"| {title} | {lab} | {p[ref]['n']} | {p[ref]['p_base']:.2f} | {p[ref]['p_ft']:.2f} | **{p[pick]['p_ft']:.2f}** | {rbase} | {rba(ref)} | {rba(pick)} |")
            diffs.append((title, lab, p[pick], p[ref]))
    for fam, lab in (("f3", "F3 oyuk yüz P(dışbükey)"), ("f3tex", "F3tex")):
        for s in (0.005, 0.01):
            row = []
            for k in ("base", ref, pick):
                row.append(f2(next(x["p_convex_on_hollow"] for x in g2d[k][fam]["per_s"] if abs(x["s"] - s) < 1e-9)))
            rr = []
            for k in ("base", ref, pick):
                j = g2dr[k]
                rr.append("-" if j is None else f2(next(x["p_convex_on_hollow"] for x in j[fam]["per_s"] if abs(x["s"] - s) < 1e-9)))
            print(f"| G2.d | {lab} s={s} | 25 | " + " | ".join(row[:1] + row[1:2] + ["**" + row[2] + "**"]) + " | " + " | ".join(rr) + " |")
    G = f"{RES}/g2c"
    def g2c(co, et):
        c = json.load(open(co))["summary"]["auc30"]; e = json.load(open(et))["summary"]
        return c["mean"], e["pi3_kf5/depthcam_icp_overall"]["mean"], e["pi3_kf5/depth_absrel"]["mean"]
    vals = {"base": g2c(f"{G}/vggt_base_co3d.json", f"{G}/vggt_base_eth3d.json"), ref: g2c(f"{RES}/r2/{ref}/g2c_co3d.json", f"{RES}/r2/{ref}/g2c_eth3d.json"), pick: g2c(f"{RES}/r2/{pick}/g2c_co3d.json", f"{RES}/r2/{pick}/g2c_eth3d.json")}
    for i, lab in enumerate(("CO3D AUC@30", "ETH3D kf5 depthcam Overall", "ETH3D kf5 AbsRel")):
        fm = (lambda x: f"{x:.2f}") if i == 0 else ((lambda x: f"{x:.3f}") if i == 1 else (lambda x: f"{x:.4f}"))
        print(f"| G2.c | {lab} | - | {fm(vals['base'][i])} | {fm(vals[ref][i])} | **{fm(vals[pick][i])}** | - | - | - |")
    print("\n### paired differences vs hazır VGGT (pick | ref), 95% CI, * = CI excludes 0")
    for title, lab, pp, pr in diffs:
        print(f"{title} {lab}: seçilen {pp['diff']:+.2f} [{pp['ci95'][0]:+.2f}, {pp['ci95'][1]:+.2f}]{'*' if pp['significant'] else ''} | r2_mix {pr['diff']:+.2f} [{pr['ci95'][0]:+.2f}, {pr['ci95'][1]:+.2f}]{'*' if pr['significant'] else ''}")
    for nm in (ref, pick):
        p = g2c_paired(f"{G}/vggt_base_eth3d.json", f"{RES}/r2/{nm}/g2c_eth3d.json", key="depth_absrel")
        print(f"G2.c ETH3D AbsRel change {nm}: {p['rel_change']:+.1%} [{p['ci95'][0]:+.1%}, {p['ci95'][1]:+.1%}] (13 scenes)")
    for k in (ref, pick):
        j = rbj.get(k)
        if j:
            for st in ("oodtum", "oodeth"):
                P = j["sets"][st]["paired"]
                print(f"RBA on {k} {st}: " + "; ".join(f"{n} {v['base']:.2f}->{v['final']:.2f} ({v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}])" for n, v in P.items()))


if __name__ == "__main__":
    main()
