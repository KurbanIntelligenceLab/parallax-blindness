"""val-CO3D (held-out CO3Dv2 TRAIN-split sequences for checkpoint selection) + split hygiene checks.

1. Set lists: all set_lists/*.json of the 41 categories (fewview_dev/test/train, manyview_dev_0/1,
   manyview_test_0) are fetched from <cat>_000.zip (range requests) if missing.
   'Forbidden' sequences = every sequence of a held-out list (fewview_dev / fewview_test 'val' and 'test',
   every manyview list) plus the 399 sequences of the CO3D eval subset (data/co3d_subset/subset.json).
   set_lists_fewview_train is CO3D's seen-sequence protocol: its 'val'/'test' lists are all frames of all
   fewview train sequences, so every train sequence is in it by design; it is reported, not excluded.
2. Replay check: no replay item (stimuli/replay_co3d/list.txt) may use a forbidden sequence, and no
   replay frame (sequence, frame number) may occur in a held-out list (reported per list).
3. val-CO3D: per category one sequence among the eligible train sequences of
   fetch_co3d_train_replay.category_frames (quality > 0.5, >= 50 train frames) that is neither a
   replay sequence (all 13 x 41 built candidates, listed or dropped) nor forbidden;
   numpy default_rng([seed, category index, 7]). Its frames = its 'train' set-list entries in list order
   (the preprocess_co3d.py format, with 'train' in place of 'test').
4. Frames: exactly the protocol of the eval subset (fetch_co3d_subset.select_subset, i.e.
   test_co3d.py --fast_eval with random.seed(seed), np.random.seed(seed): categories in order, 10 random
   frames per sequence). Images fetched with fetch_co3d_subset.fetch_images.
Outputs in --out (data/co3d_val): subset.json (same format as data/co3d_subset/subset.json, read by
eval_nonreg.py --bench co3d_val), val_sequences.txt, checks.json.
"""
import argparse, gzip, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_co3d_subset import SEEN_CATEGORIES, select_subset, fetch_images                              # noqa: E402
from fetch_co3d_train_replay import category_frames                                                   # noqa: E402

SETLISTS = ["set_lists_fewview_dev.json", "set_lists_fewview_test.json", "set_lists_fewview_train.json",
            "set_lists_manyview_dev_0.json", "set_lists_manyview_dev_1.json", "set_lists_manyview_test_0.json"]


def fetch_setlists(cat, urls, raw_anno):
    from remotezip import RemoteZip
    need = [f"{cat}/set_lists/{s}" for s in SETLISTS if not os.path.exists(os.path.join(raw_anno, cat, "set_lists", s))]
    for u in urls:
        if not need:
            break
        with RemoteZip(u) as z:
            names = set(z.namelist())
            for n in [n for n in need if n in names]:
                z.extract(n, path=raw_anno)
                need.remove(n)
    return cat, need


def heldout_entries(raw_anno, cat):
    """{list name: set of (seq, frame_number)} of every held-out list: the 'val'/'test' lists of
    fewview_dev and fewview_test, and ALL lists of the manyview files (their sequences are eval-only).
    set_lists_fewview_train is not held out: its 'val'/'test' lists are, by design, every frame of every
    fewview TRAIN sequence (CO3D's seen-sequence protocol), so they are reported but not excluded."""
    out = {}
    for s in SETLISTS:
        p = os.path.join(raw_anno, cat, "set_lists", s)
        if not os.path.exists(p) or s == "set_lists_fewview_train.json":
            continue
        for k, v in json.load(open(p)).items():
            if k != "train" or s.startswith("set_lists_manyview"):
                out[f"{s[:-5]}:{k}"] = {(e[0], e[1]) for e in v}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno", required=True, help="data/co3d_subset (raw_anno/, subset.json, links.json)")
    ap.add_argument("--replay", required=True, help="stimuli/replay_co3d (list.txt, build_log.json)")
    ap.add_argument("--out", required=True, help="data/co3d_val")
    ap.add_argument("--replay_n_per_cat", type=int, default=13)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    raw_anno = os.path.join(a.anno, "raw_anno")
    links = json.load(open(os.path.join(a.anno, "links.json")))["full"]
    with ProcessPoolExecutor(a.workers) as ex:
        miss = [m for _, m in ex.map(fetch_setlists, SEEN_CATEGORIES, [links[c] for c in SEEN_CATEGORIES],
                                     [raw_anno] * len(SEEN_CATEGORIES)) if m]
    print(f"[setlists] fetched, not found: {miss} {time.time()-t0:.0f}s", flush=True)

    sub = json.load(open(os.path.join(a.anno, "subset.json")))
    eval_seqs = {(r["category"], r["seq"]) for r in sub["rows"]}
    held = {c: heldout_entries(raw_anno, c) for c in SEEN_CATEGORIES}
    forbidden = {(c, s) for c in SEEN_CATEGORIES for v in held[c].values() for s, _ in v} | eval_seqs

    # ---- replay check (listed items) ----
    items = [l.strip() for l in open(os.path.join(a.replay, "list.txt")) if l.strip()]
    rep_seq, rep_frames = set(), []
    for d in items:
        m = json.load(open(os.path.join(d, "meta.json")))
        rep_seq.add((m["category"], m["sequence"]))
        rep_frames += [(m["category"], m["sequence"], fn) for fn in m["src_frame_numbers"]]
    frame_hits = {}
    for c, s, fn in rep_frames:
        for k, v in held[c].items():
            if (s, fn) in v:
                frame_hits.setdefault(k, []).append((c, s, fn))
    seq_hits_lists = sorted({(c, s) for c, s in rep_seq} & {(c, s) for c in SEEN_CATEGORIES for v in held[c].values() for s, _ in v})
    replay_check = {"n_items": len(items), "n_sequences": len(rep_seq), "n_frames": len(rep_frames),
                    "overlap_with_eval_subset_sequences": sorted(rep_seq & eval_seqs),
                    "replay_sequences_in_any_nontrain_setlist": seq_hits_lists,
                    "replay_frames_in_nontrain_setlists": {k: len(v) for k, v in frame_hits.items()},
                    "nontrain_lists_checked": sorted({k for c in SEEN_CATEGORIES for k in held[c]})}
    print("[replay check]", json.dumps({k: v for k, v in replay_check.items() if k != "nontrain_lists_checked"}), flush=True)

    # ---- val-CO3D selection ----
    replay_all, annos, val_seqs, fnums = set(), {}, [], {}
    for ci, cat in enumerate(SEEN_CATEGORIES):
        seqs, _ = category_frames(raw_anno, cat)
        names = sorted(seqs)                                             # = select_items' sequence draw
        rng = np.random.default_rng([a.seed, ci])
        replay_all |= {(cat, names[k]) for k in rng.choice(len(names), min(a.replay_n_per_cat, len(names)), replace=False)}
        cand = [s_ for s_ in names if (cat, s_) not in replay_all and (cat, s_) not in forbidden]
        s = cand[int(np.random.default_rng([a.seed, ci, 7]).integers(len(cand)))]
        val_seqs.append((cat, s))
        sl = json.load(open(os.path.join(raw_anno, cat, "set_lists", "set_lists_fewview_dev.json")))
        vp = {f["frame_number"]: f["viewpoint"] for f in seqs[s]}
        ent = [(fn, fp) for sq, fn, fp in sl["train"] if sq == s]   # set-list order, as preprocess_co3d.py
        annos[cat] = {s: [{"filepath": fp, "frame_number": fn, "R": vp[fn]["R"], "T": vp[fn]["T"]} for fn, fp in ent]}
    assert rep_seq <= replay_all, "listed replay items are not a subset of the seeded candidates"
    rows, skipped = select_subset(annos, seed=a.seed)
    val_hits = 0
    for r in rows:
        r["frame_numbers"] = [annos[r["category"]][r["seq"]][i]["frame_number"] for i in r["ids"]]
        val_hits += sum((r["seq"], fn) in v for fn in r["frame_numbers"] for v in held[r["category"]].values())
    val_check = {"n_val_sequences": len(val_seqs), "n_rows": len(rows), "skipped": skipped,
                 "overlap_with_replay": sorted(set(val_seqs) & replay_all), "overlap_with_forbidden": sorted(set(val_seqs) & forbidden),
                 "val_frames_in_nontrain_setlists": int(val_hits)}
    print("[val check]", json.dumps(val_check), flush=True)

    # ---- fetch images ----
    by = {c: [r for r in rows if r["category"] == c] for c in SEEN_CATEGORIES}
    cats = [c for c in SEEN_CATEGORIES if by[c]]
    missing, nbytes = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        for cat, where, miss_c, nb in ex.map(fetch_images, cats, [links[c] for c in cats], [by[c] for c in cats], [a.out] * len(cats)):
            for r in by[cat]:
                r["zip"] = sorted({where.get(fp, "local") for fp in r["filepaths"]})
            missing += miss_c; nbytes += nb
    json.dump({"protocol": "vggt evaluation/test_co3d.py --fast_eval frame sampling, on held-out TRAIN-split sequences (val-CO3D)",
               "seed": a.seed, "n_frames": 10, "min_images": 50, "categories": SEEN_CATEGORIES,
               "image_root": os.path.join(a.out, "images"), "rows": rows, "skipped": skipped},
              open(os.path.join(a.out, "subset.json"), "w"))
    open(os.path.join(a.out, "val_sequences.txt"), "w").write("".join(f"{c}/{s}\n" for c, s in val_seqs))
    json.dump({"replay_check": replay_check, "val_check": val_check, "missing_images": missing, "new_image_bytes": nbytes,
               "runtime_s": time.time() - t0}, open(os.path.join(a.out, "checks.json"), "w"), indent=1)
    print(f"[done] val rows={len(rows)} missing={len(missing)} {nbytes/1e6:.1f} MB {time.time()-t0:.0f}s", flush=True)
    bad = (replay_check["overlap_with_eval_subset_sequences"] or replay_check["replay_sequences_in_any_nontrain_setlist"]
           or replay_check["replay_frames_in_nontrain_setlists"] or val_check["overlap_with_replay"]
           or val_check["overlap_with_forbidden"] or val_check["val_frames_in_nontrain_setlists"] or missing)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
