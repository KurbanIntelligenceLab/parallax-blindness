"""Checkpoint selection rule (val only; TASKS.md "Checkpoint selection rule", tightened 21 Oct 03:18; v1d reads the
val-volume trajectory twins, advisor 07:53). Among a run's merged checkpoints, take the one with the lowest val
P(print reported 3D) averaged over s in {0.04, 0.08, 0.16} (levels present in the val set), among checkpoints with
  val P(scene reported 3D) >= 0.9 at every s (s = 0 from the rotation-only val pairs),
  val-replay depth AbsRel <= 1.05 x base,
  val-CO3D AUC@30 >= 0.95 x base.
If none qualifies, take the last checkpoint and say so. Inputs: outputs/val/<run>_step<k>/report.json (harness_report:
f1_valtraj, replay_val), outputs/nonreg/val_<run>_step<k>_co3d_val.json, and the same for the base tag.
--run a:b:c selects jointly over the checkpoints of several runs (e.g. v1d:v1d_s, the twin sampling ratio is a
hyperparameter chosen on val, advisor 21 Oct). --submit: sbatch the Gate 2 harness v3 on the selected checkpoint (Quartz)."""
import argparse, glob, json, os, re, subprocess
import numpy as np

R = "<project_root>"                  # checkpoints (read)
O = os.environ.get("OUTR", f"{R}/outputs")                              # val / nonreg / selection outputs (scratch while /N/project is full)
OPS = os.environ.get("OPSR", f"{R}/ops")                                 # sbatch scripts
TR = os.environ.get("TRAINR", f"{R}/outputs")                            # training outputs <TR>/train/<run>/ (R2 runs live on scratch)


def val_numbers(tag):
    rep = json.load(open(f"{O}/val/{tag}/report.json"))
    f = rep["f1_valtraj"]["per_s"]
    co = f"{O}/nonreg/val_{tag}_co3d_val.json"
    assert os.path.exists(co), f"missing val-CO3D result {co} (refusing to select without it)"
    auc30 = json.load(open(co))["summary"]["auc30"]["mean"]
    assert rep["f1_valtraj"].get("n_items", 0) > 0, f"no val trajectory outputs for {tag}"
    return {"per_s": {r["s"]: (r["p3d_print"], r["p3d_scene"], r["n_pairs"]) for r in f},
            "absrel": rep["replay_val"]["absrel"], "auc30": auc30}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name, or several joined by ':' (joint selection)")
    ap.add_argument("--base_tag", default="base_v3")
    ap.add_argument("--crit_s", default="0.04,0.08,0.16"); ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    base = val_numbers(a.base_tag)
    runs = a.run.split(":"); name = "_vs_".join(runs)
    cks = [(run, ck) for run in runs for ck in sorted(glob.glob(f"{TR}/train/{run}/vggt_merged_step*.pt"),
                                                      key=lambda p: int(re.search(r"step(\d+)", p).group(1)))]
    cs = [float(x) for x in a.crit_s.split(",")]
    rows = []
    for run, ck in cks:
        st = re.search(r"(step\d+)", ck).group(1); tag = f"{run}_{st}"
        v = val_numbers(tag)
        lv = [s for s in cs if s in v["per_s"]]
        crit = float(np.mean([v["per_s"][s][0] for s in lv])) if lv else None
        scene_min = min(p[1] for p in v["per_s"].values())
        ok_scene = scene_min >= 0.9
        ok_replay = v["absrel"] <= 1.05 * base["absrel"]
        ok_co3d = None if (v["auc30"] is None or base["auc30"] is None) else v["auc30"] >= 0.95 * base["auc30"]
        rows.append({"ckpt": ck, "tag": tag, "crit": crit, "crit_levels": {str(s): v["per_s"][s] for s in lv},
                     "scene_min": scene_min, "absrel": v["absrel"], "auc30": v["auc30"], "ok_scene": ok_scene,
                     "ok_replay": ok_replay, "ok_co3d": ok_co3d, "qualifies": bool(ok_scene and ok_replay and ok_co3d)})
        print(json.dumps(rows[-1]), flush=True)
    q = [r for r in rows if r["qualifies"]]
    sel = min(q, key=lambda r: r["crit"]) if q else rows[-1]
    out = {"run": a.run, "runs": runs, "base": {"absrel": base["absrel"], "auc30": base["auc30"]}, "rows": rows, "selected": sel["tag"],
           "selected_ckpt": sel["ckpt"], "none_qualified": not q,
           "note": "none qualified -> last checkpoint of the last run listed" if not q else "lowest crit among qualifying"}
    os.makedirs(f"{O}/val/selection", exist_ok=True)
    json.dump(out, open(f"{O}/val/selection/{name}.json", "w"), indent=1)
    print("SELECTED", sel["tag"], "(none qualified -> last)" if not q else "", flush=True)
    if a.submit:
        print(subprocess.run(["sbatch", f"--job-name=h3_{name}_sel", "--export", f"ALL,TAG={name}_sel,CK={sel['ckpt']},MODEL=vggt",
                              f"{OPS}/slurm/harness_ckpt_v3.sbatch"], capture_output=True, text=True).stdout, flush=True)
