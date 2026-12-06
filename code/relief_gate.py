"""T7 automatic gates for the relief-twin GPU pipeline (relief_twins.py unit tests; relief_audit.py results).

unit <unit_tests_relief.json>: exit 1 unless, over the lam' >= 0 test pairs, the independent frame-0 render of the lam'
twin matches the lam = 1 render (< 0.1% of pixels differ by > 2/255; visible-triangle change < 0.1% of pixels), every
frame of both twins is fully covered (> 99% of pixels with GT depth), the frame-0 depth reprojects into frame 3 for >= 70%
of pixels (both twins; occlusion lowers it) and the s = 0 twins are identical in all frames (< 0.1% of pixels > 2/255).
audit <json> [<json> ...] [--max 0.6]: prints the AUROC of every subset and exits 1 if any s > 0 subset ('all' and each s)
exceeds --max (CI ignored; the point estimate is the criterion, as in the D audits).
"""
import json, sys


def unit(path):
    s = json.load(open(path))["summary"]
    a = s["lam>=0"]
    checks = {"frame0_diff": a["frame0_indep_frac_gt2_max"] < 1e-3, "frame0_vis": a["vis_change_frac_max"] < 1e-3,
              "cover": min(a["depth_cover_min"], s["lam<0"]["depth_cover_min"]) > 0.99,
              "reproj": min(a["reproj_within_1pct_min"], s["lam<0"]["reproj_within_1pct_min"]) >= 0.7,
              "s0_identical": a["s0_all_frames_frac_gt2_max"] < 1e-3}
    print(json.dumps({"checks": checks, "lam>=0": a, "lam<0": s["lam<0"], "hollow_vis_change": s["hollow_vis_change"]}, indent=1))
    return all(checks.values())


def audit(paths, mx=0.6):
    ok = True
    for p in paths:
        r = json.load(open(p))
        for k, v in r["subsets"].items():
            if k == "all" or k.startswith("s="):
                auc = v.get("auroc", v.get("auroc_all"))
                flag = auc is not None and auc > mx
                ok &= not flag
                print(p.split("/")[-1], k, round(auc, 3) if auc is not None else None, "FAIL" if flag else "")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "unit":
        sys.exit(0 if unit(sys.argv[2]) else 1)
    args = sys.argv[2:]
    mx = 0.6
    if "--max" in args:
        i = args.index("--max"); mx = float(args[i + 1]); args = args[:i] + args[i + 2:]
    sys.exit(0 if audit(args, mx) else 1)
