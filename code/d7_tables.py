"""D7 report tables (markdown) from d7_fit.py eval output. No computation beyond formatting.

  python d7_tables.py D7_result.json [--probe p004]
"""
import argparse, json


def f(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def ci(d, key="auroc"):
    if not d:
        return "–"
    return f"{d[key]:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"


def rt(d):
    if not d:
        return "–"
    return f"{d['rate']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}] (n {d['n']})"


ROWS = [("phone_all", "Telefon: ekran / gerçek oda"), ("phone_sweep", "Telefon, yalnız kaydırma"),
        ("3dvi_stereo", "3DVI stereo (2 görüş), hepsi baskı"), ("3dvi_multi", "3DVI çoklu görüş (3), hepsi baskı"),
        ("pt_main", "PlanarTrack resim/poster/sabit ekran"), ("pt_moving_screen", "PlanarTrack hareketli ekran"),
        ("oulu_print", "OULU basılı yüz / gerçek yüz"), ("oulu_replay", "OULU video tekrarı / gerçek yüz"),
        ("ark", "ARKit TV'li odalar (gerçek 3B)")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("res"); ap.add_argument("--probe", default="p004")
    a = ap.parse_args()
    R = json.load(open(a.res)); p = a.probe; th = R["thresholds"][p]
    print(f"Probe {p}: t_rep {th['t_rep']:.4f} (dev scene n {th['n_dev_scene']}), t_trig {th['t_trig']:.4f} (dev print n {th['n_dev_print']})\n")
    print("| küme | s | baskı / gerçek (küme) | probe AUROC [GA] | t_rep: baskı işaretli | t_rep: gerçek işaretli | t_trig: baskı | t_trig: gerçek | RBA-select: baskı düzleşen | RBA-select: gerçek düzleşen |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lv in ("0.04", "s>=0.04"):
        d = R["dev"][p][lv]
        print(f"| twin dev (ooddev) | {lv} | {d['auc']['n_pos']} / {d['auc']['n_neg']} | {ci(d['auc'])} | {rt(d['tpr_rep'])} | {rt(d['fpr_rep'])} | "
              f"{rt(d['tpr_trig'])} | {rt(d['fpr_trig'])} | – | – |")
    for key, name in ROWS:
        for sname in ("all", "s>=0.04"):
            r = R["sets"].get(f"{key}|{sname}")
            if not r:
                continue
            q = r[p]
            auc = q["auc_within"] or q["auc_vs_ark"]
            tag = "" if q["auc_within"] else (" (ARKit'e karşı)" if q["auc_vs_ark"] else "")
            print(f"| {name} | {sname} | {r['n_pos']} / {r['n_neg']} ({r['clusters']}) | {ci(auc)}{tag} | {rt(q['flag_rep_pos'])} | {rt(q['flag_rep_neg'])} | "
                  f"{rt(q['flag_trig_pos'])} | {rt(q['flag_trig_neg'])} | {rt(r['rba_pos'])} | {rt(r['rba_neg'])} |")
    for sname in ("all", "s>=0.04"):
        r = R["sets"][f"pooled|{sname}"]
        print(f"| Hepsi birlikte | {sname} | {r['n_pos']} / {r['n_neg']} | {ci(r[p]['auc_within'])} | | | | | | |")
    print("\nOkuma:", json.dumps(R.get("reading", {}).get("verdict")))
    print("\nProbe ile RBA-select aynı baskılarda (t_rep): hem ikisi / yalnız probe / yalnız RBA / hiçbiri")
    for key, name in ROWS:
        r = R["sets"].get(f"{key}|all")
        if r and r.get("p004_vs_rba_pos"):
            v = r["p004_vs_rba_pos"]
            print(f"- {name}: {v['both']} / {v['probe_only']} / {v['rba_only']} / {v['neither']}")
    print("\nSkor ortancaları (baskı / gerçek):")
    for key, name in ROWS:
        r = R["sets"].get(f"{key}|all")
        if r:
            print(f"- {name}: {f(r[p]['score_median_pos'], 3)} / {f(r[p]['score_median_neg'], 3)}")


if __name__ == "__main__":
    main()
