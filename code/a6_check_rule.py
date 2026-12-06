"""Check that the A6 re-evaluation of the frozen RBA-select rule (a6_common.rule_record, from the decision-free fields) reproduces the logged
test numbers: VGGT prints at s = 0.08, TUM 0.84 -> 0.16, ETH 0.75 -> 0.15 (ops/LOG.md, 23 Oct 06:40 and 16:44). Uses the same inputs as
rba_test_eval.py: the base harness report (q of every print: predicted relief over the GT relief of its scene twin) and the rba_sel4_raw
fields. Run on Quartz:  PYTHONPATH=$S/code_src:$R/envs/quartz_overlay python a6_check_rule.py
Result (23 Oct): TUM n=405 base 0.837 -> 0.163 (switch 0.793); ETH n=928 base 0.751 -> 0.150 (switch 0.784)."""
import json, os
import numpy as np
from a6_common import rule_record, seq_key

R = "<project_root>"; S = "<scratch_root>"
base = f"{S}/outputs/harness/base/vggt"; rba = f"{S}/outputs/harness/rba_sel4_raw/vggt"
rep = json.load(open(f"{S}/outputs/harness/base/report_v3_vggt.json"))
for st in ("oodtum", "oodeth"):
    rows = rep[f"f1_{st}_rows"]
    n = b3 = a3 = sw = 0
    for item, d in rows.items():
        if "0.08" not in d or "print" not in d["0.08"]:
            continue
        sd = f"{R}/stimuli/f1_ood_v2_rn/traj/print/s0.0800/{item}"
        if not (os.path.exists(f"{base}/{seq_key(sd)}.npz") and os.path.exists(f"{rba}/{seq_key(sd)}.npz")):
            continue
        q = d["0.08"]["print"]
        rec = rule_record(dict(np.load(f"{rba}/{seq_key(sd)}.npz", allow_pickle=True)))
        n += 1; b3 += q > 0.5; sw += rec["switch"]; a3 += (q > 0.5) and not rec["switch"]
    print(f"{st} prints s=0.08: n={n} base P(3D)={b3 / n:.3f} switch={sw / n:.3f} after P(3D)={a3 / n:.3f}")
