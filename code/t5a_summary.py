"""Summarise harness_report.py JSONs (one per model / condition) as Markdown tables for the T5a report.

Reads the reports as they are (no recomputation): F1 crossover s* with its bootstrap CI and the number of
resamples without a crossing, P(print reported 3D) at s = 0.08 and 0.64, P(scene reported 3D) at s = 0,
confidence vs geometry AUROC at s = 0.32, F2 P(bowl reported dome) at FoV 1-8 deg (dots and texture patch),
F3 / F3tex crossover, TUM AUC per s, illusion stereo / GT relief ratio. Every cell: point [95% CI] and n.
"""
import argparse, json, os


def f(x, d=2):
    if x is None:
        return "–"
    if isinstance(x, str):
        return x
    return f"{x:.{d}f}"


def pc(pt, ci, d=2):
    if pt is None:
        return "–"
    if ci is None or ci[0] is None:
        return f(pt, d)
    return f"{f(pt, d)} [{f(ci[0], d)}, {f(ci[1], d)}]"


def row_at(per_s, s):
    for r in per_s:
        if abs(r["s"] - s) < 1e-9:
            return r
    return None


def f1_cells(rep, key):
    x = rep.get(key)
    if not x:
        return None
    r08, r64, r0, r32 = (row_at(x["per_s"], s) for s in (0.08, 0.64, 0.0, 0.32))
    cs = x["crossover_s"]
    cs_txt = cs if isinstance(cs, str) else pc(cs, x["crossover_s_ci"], 3)
    return {"n": x["n_items"], "sstar": cs_txt, "sstar_undef": x.get("crossover_boot_undefined"),
            "p08": pc(r08["p3d_print"], r08["p3d_print_ci"]) if r08 else "–",
            "p64": pc(r64["p3d_print"], r64["p3d_print_ci"]) if r64 else "–",
            "scene0": pc(r0["p3d_scene"], r0["p3d_scene_ci"]) if r0 else "–",
            "conf32": pc(r32.get("auc_conf"), r32.get("auc_conf_ci")) if r32 else "–",
            "geom32": pc(r32.get("auc_geometry"), r32.get("auc_geometry_ci")) if r32 else "–",
            "npairs32": r32["n_pairs"] if r32 else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="+", required=True, help="label=path pairs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reps = [(kv.split("=")[0], json.load(open(kv.split("=")[1]))) for kv in a.reports]
    L = []
    for f1key, title in [("f1_pilot", "F1 pilot (29 Hypersim scenes)"), ("f1_v2", "F1 held-out v2")]:
        L += [f"### {title}", "",
              "| Model | n items | crossover s* [95% CI] (boot. w/o crossing) | P(print 3D) s=0.08 | P(print 3D) s=0.64 | P(scene 3D) s=0 | AUROC conf s=0.32 | AUROC geometry s=0.32 |",
              "|---|---|---|---|---|---|---|---|"]
        for lab, r in reps:
            c = f1_cells(r, f1key)
            if c is None:
                continue
            L.append(f"| {lab} | {c['n']} | {c['sstar']} ({c['sstar_undef']}) | {c['p08']} | {c['p64']} | {c['scene0']} | {c['conf32']} | {c['geom32']} |")
        L.append("")
    L += ["### F3 (hollow face): crossover of P(hollow reported convex)", "",
          "| Model | F3 shaded n | F3 shaded s* [95% CI] (undef.) | F3 shaded P(convex) s=0.16 | F3tex n | F3tex s* [95% CI] (undef.) | F3tex P(convex) s=0.16 |", "|---|---|---|---|---|---|---|"]
    for lab, r in reps:
        cells = []
        for k in ("f3", "f3tex"):
            x = r.get(k)
            if not x:
                cells += ["–"] * 3; continue
            cs = x["crossover_s"]; r16 = row_at(x["per_s"], 0.16)
            cells += [str(x["n_items"]), (cs if isinstance(cs, str) else pc(cs, x["crossover_s_ci"], 3)) + f" ({x['crossover_boot_undefined']})",
                      pc(r16["p_convex_on_hollow"], r16["ci"]) if r16 else "–"]
        if any(c != "–" for c in cells):
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("")
    L += ["### F2 (bowl vs dome): P(bowl reported dome)", "",
          "| Model | mode | n seeds | FoV 1° | FoV 2° | FoV 4° | FoV 8° | FoV 60° |", "|---|---|---|---|---|---|---|---|"]
    for lab, r in reps:
        for mode, x in sorted((r.get("f2") or {}).items()):
            cells = []
            for fv in (1, 2, 4, 8, 60):
                rr = next((q for q in x["per_fov"] if abs(q["fov"] - fv) < 1e-6), None)
                cells.append(pc(rr["p_dome_on_bowl"], rr["ci"]) if rr else "–")
            L.append(f"| {lab} | {mode} | {x['n_items']} | " + " | ".join(cells) + " |")
    L.append("")
    L += ["### TUM RGB-D: AUC structure vs poster (relief), per s", ""]
    levels = sorted({t["s"] for _, r in reps for t in (r.get("tum") or [])})
    if levels:
        L += ["| Model | n (str/poster per s) | " + " | ".join(f"s={s}" for s in levels) + " |", "|---|---|" + "---|" * len(levels)]
        for lab, r in reps:
            t = {x["s"]: x for x in (r.get("tum") or [])}
            if not t:
                continue
            n = next(iter(t.values()))
            L.append(f"| {lab} | {n['n_scene']}/{n['n_print']} | " + " | ".join(pc(t[s]["auc"], t[s]["auc_ci"]) if s in t else "–" for s in levels) + " |")
    L.append("")
    L += ["### Real illusion set (Yao et al.): relief in the illusion mask", "",
          "| Model | n pairs | relief mono (median) | relief stereo (median) | stereo / GT (median ratio) | P(stereo flatter than mono) | GT relief (median) |", "|---|---|---|---|---|---|---|"]
    for lab, r in reps:
        x = r.get("illusion")
        if not x:
            continue
        L.append(f"| {lab} | {x['n_pairs']} | {pc(x['relief_mono_median'], x['relief_mono_median_ci'], 4)} | {pc(x['relief_stereo_median'], x['relief_stereo_median_ci'], 4)} | "
                 f"{pc(x['stereo_over_gt_median'], x['stereo_over_gt_median_ci'], 2)} | {pc(x['p_stereo_flatter'], x['p_stereo_flatter_ci'])} | {f(x['relief_gt_median'], 4)} |")
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
