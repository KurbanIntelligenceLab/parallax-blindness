"""D7: the real windows on which the twin-trained probe is tested, their labels and RBA-select's saved decisions (no method code).

Sets (window directories exactly as the earlier runs used them; labels from the earlier reports, never from a probe score):
  phone   captures/twin4_1029/sq: 17 screen clips (print = 1) and 16 real-room clips (0); one Quartz H100 run of all 33 clips
          (real4_1028 and twin_k1_1028 are reruns of subsets of the same clips and are not counted twice)
  3dvi    A6 3DVI real test frames, stereo (2 views) and multi (3 views): a flat paper / poster / screen that shows 3D content inside a
          real scene (print = 1; no real-only frames in this set)
  ark     A6b ARKitScenes rooms with a TV, 518 TV-centred crop (sq): real 3D rooms (0)
  pt      E1c PlanarTrack crops inside a picture / poster / static screen (main group, print = 1); moving screens kept as sub-group
  oulu    E1d OULU-NPU test: printed faces (1) vs real faces (0); video-replay attacks (sub-group, 1). Numbers only, no image is read here
Decision = final pipeline (frozen RBA-select + K2 fit check, e1b_eval.k2_record) recomputed from each window's saved decision-free
fields (refine_ba.py --decision select --lr_thresh inf --regions 3); the frozen literal rule (a6_common.rule_record) next to it.
Where an earlier report stored a decision, it is compared (agreement count printed and saved).

  python d7_sets.py --inputs $S/d7/inputs --out $S/d7/items.jsonl --lists $S/d7/lists
"""
import argparse, glob, json, os, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a6_common import rule_record, seq_key
from e1b_eval import k2_record

S = "<scratch_root>"
RBA_DIRS = {
    "phone": [f"{S}/captures/twin4_1029/out/vggt/sq/rba_raw/vggt"],
    "3dvi_stereo": [f"{S}/a6/outputs/3dvi_ms/rba_raw/vggt"],
    "3dvi_multi": [f"{S}/a6/outputs/3dvi_multi/rba_raw/vggt"],
    "ark": [f"{S}/a6b/ark/outputs/sq_00/rba_raw/vggt", f"{S}/a6b/ark/outputs/sq_01/rba_raw/vggt"],
    "pt": sorted(glob.glob(f"{S}/planartrack/out/shard_*/rba_raw/vggt")),
    "oulu": sorted(glob.glob(f"{S}/oulu_npu/e1d/out/test_*/rba_raw/vggt")),
}


def decisions(sd, dirs):
    for d in dirs:
        f = os.path.join(d, seq_key(sd) + ".npz")
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            zz = {k: z[k] for k in ("rba_hyp", "rba_regions", "rba_info", "rba_gate") if k in z.files}
            k2 = k2_record(zz); fr = rule_record(zz)
            return {"k2_switch": bool(k2["k2_switch"]), "k2_outcome": k2["k2_outcome"], "frozen_switch": bool(fr["switch"]),
                    "frozen_outcome": fr["outcome"], "rba_file": f}
    return {"k2_switch": False, "k2_outcome": "missing", "frozen_switch": False, "frozen_outcome": "missing", "rba_file": None}


def items(inp):
    out = []
    # phone (twin4_1029: all 33 clips in one run)
    for c in json.load(open(os.path.join(inp, "phone_clips.json"))):
        out.append(dict(set="phone", sub=c["kind"], sd=f"{S}/captures/twin4_1029/sq/{c['clip']}", label=int(c["truth"] == "flat"),
                        cluster=c["clip"], loc=c["scene"].replace("monitor", ""), s=float(c["s"]), name=c["clip"],
                        stored_frozen=None))
    tab = {r["clip"]: r for r in json.load(open(os.path.join(inp, "phone_table.json")))}
    for it in out:
        it["stored_frozen"] = bool(tab[it["name"]]["switch"])
    # 3DVI
    d = json.load(open(os.path.join(inp, "3dvi_eval.json")))["rows"]
    for mode in ("stereo", "multi"):
        for r in d[mode]:
            out.append(dict(set=f"3dvi_{mode}", sub=r["cat"], sd=r["sd"], label=1, cluster=r["scene"], s=r.get("s", float("nan")),
                            name=r["name"], mask_frac=r["mask_frac"], stored_frozen=bool(r.get("switch", False))))
    # ARKit rooms, sq
    for r in json.load(open(os.path.join(inp, "ark_eval.json")))["rows"]["sq"]:
        out.append(dict(set="ark", sub="room", sd=r["sd"], label=0, cluster=str(r["scene"]), s=r["s"], name=r["name"],
                        mask_frac=r["mask_frac"], stored_frozen=bool(r["switch"])))
    # PlanarTrack (E1c)
    for r in json.load(open(os.path.join(inp, "e1c_result.json")))["rows"]:
        out.append(dict(set="pt", sub=r["group"], sd=f"{S}/planartrack/win/sq/{r['win']}", label=1, cluster=r["obj"], s=r["s"],
                        name=r["win"], content=r.get("content"), stored_k2=bool(r["k2_switch"]), stored_frozen=bool(r["frozen_switch"])))
    # OULU-NPU (E1d)
    for r in json.load(open(os.path.join(inp, "e1d_result.json")))["rows"]:
        out.append(dict(set="oulu", sub=r["cls"], sd=f"{S}/oulu_npu/e1d/test/sq/{r['win']}", label=int(r["cls"] != "real"),
                        cluster=str(r["user"]), s=r.get("s", float("nan")), name=r["win"], stored_k2=bool(r["k2_switch"]),
                        stored_frozen=bool(r["frozen_switch"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--lists", required=True)
    a = ap.parse_args()
    rows = items(a.inputs)
    agree = Counter()
    for it in rows:
        it.update(decisions(it["sd"], RBA_DIRS[it["set"]]))
        it["sd_exists"] = os.path.isdir(it["sd"])
        for k_st, k_new in (("stored_k2", "k2_switch"), ("stored_frozen", "frozen_switch")):
            if it.get(k_st) is not None:
                agree[(it["set"], k_new, it[k_st] == it[k_new])] += 1
    os.makedirs(a.lists, exist_ok=True)
    with open(a.out, "w") as f:
        for it in rows:
            f.write(json.dumps(it, default=float) + "\n")
    for st in sorted({r["set"] for r in rows}):
        R = [r for r in rows if r["set"] == st]
        open(os.path.join(a.lists, f"{st}.txt"), "w").write("\n".join(r["sd"] for r in R) + "\n")
        print(f"[d7_sets] {st}: n {len(R)} (label 1: {sum(r['label'] for r in R)}), dirs missing {sum(not r['sd_exists'] for r in R)}, "
              f"rba missing {sum(r['k2_outcome'] == 'missing' for r in R)}, K2 flattened {sum(r['k2_switch'] for r in R)}, "
              f"frozen flattened {sum(r['frozen_switch'] for r in R)}", flush=True)
    rep = {f"{s}|{k}|{'same' if ok else 'diff'}": v for (s, k, ok), v in sorted(agree.items())}
    print("[d7_sets] agreement with stored decisions:", json.dumps(rep), flush=True)
    json.dump(rep, open(a.out.replace(".jsonl", "_agreement.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
