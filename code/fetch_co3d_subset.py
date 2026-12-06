"""Fetch a fixed CO3Dv2 test subset for camera-pose AUC@30 (VGGT protocol) with HTTP range requests.

Protocol = VGGT's own evaluation code (github.com/facebookresearch/vggt, branch `evaluation`, commit
4b8be14: evaluation/preprocess_co3d.py + evaluation/test_co3d.py run with `--fast_eval --seed 0`):
  * 41 categories (SEEN_CATEGORIES of test_co3d.py);
  * per category the 'test' frames of set_lists/set_lists_fewview_dev.json, only sequences with
    viewpoint_quality_score > 0.5 (preprocess_co3d.py, min_quality=0.5), frames in set-list order;
  * random.seed(0), np.random.seed(0); categories in SEEN_CATEGORIES order; sorted sequence names,
    random.sample(names, 10) when there are >= 10, sorted again; a sequence is used when it has >= 50
    frames and no frame with T[0]+T[1]+T[2] > 1e5, and then gets np.random.choice(n, 10, replace=False)
    frame indices (sequences that are skipped consume no random numbers, as in test_co3d.py).
This reproduces the sequences and frames of the official fast_eval run (README: feed-forward
AUC@30 = 89.98). Only the three annotation files of each category (in <cat>_000.zip) and the 10 chosen
JPEGs per sequence are read from the public zips (links.json of github.com/facebookresearch/co3d);
nothing else of the 5.5 TB dataset is downloaded.

Outputs in --out: anno/<cat>_test.jgz (preprocess_co3d.py format, PyTorch3D cameras),
images/<cat>/<seq>/images/frameXXXXXX.jpg, subset.json (one row per evaluated sequence: frame indices,
file paths, GT world-to-camera extrinsics in OpenCV convention, source zip), fetch_log.json.
"""
import argparse, gzip, json, os, random, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor
import numpy as np

LINKS_URL = "https://raw.githubusercontent.com/facebookresearch/co3d/{rev}/co3d/links.json"
SEEN_CATEGORIES = [  # evaluation/test_co3d.py, order matters for the random stream
    "apple", "backpack", "banana", "baseballbat", "baseballglove",
    "bench", "bicycle", "bottle", "bowl", "broccoli",
    "cake", "car", "carrot", "cellphone", "chair",
    "cup", "donut", "hairdryer", "handbag", "hydrant",
    "keyboard", "laptop", "microwave", "motorcycle", "mouse",
    "orange", "parkingmeter", "pizza", "plant", "stopsign",
    "teddybear", "toaster", "toilet", "toybus", "toyplane",
    "toytrain", "toytruck", "tv", "umbrella", "vase", "wineglass",
]
ANNO_FILES = ["set_lists/set_lists_fewview_dev.json", "sequence_annotations.jgz", "frame_annotations.jgz"]
N_SEQ, N_FRAMES, MIN_IMAGES, MIN_QUALITY = 10, 10, 50, 0.5


def convert_pt3d_RT_to_opencv(Rot, Trans):
    """PyTorch3D (R, T) -> OpenCV world-to-camera [3,4] (copied from test_co3d.py)."""
    rot = np.array(Rot, dtype=np.float64)
    tr = np.array(Trans, dtype=np.float64)
    tr[:2] *= -1
    rot[:, :2] *= -1
    rot = rot.transpose(1, 0)
    return np.hstack((rot, tr[:, None]))


def build_test_annotation(set_lists, seq_annos, frame_annos):
    """preprocess_co3d.py process_poses(), 'test' subset only -> {seq: [{filepath, R, T, ...}]}."""
    by_seq = {}
    for f in frame_annos:
        by_seq.setdefault(f["sequence_name"], {})[f["frame_number"]] = f
    good = {s["sequence_name"] for s in seq_annos if s["viewpoint_quality_score"] > MIN_QUALITY}
    out = {}
    for seq_name, frame_number, filepath in set_lists["test"]:
        if seq_name not in good:
            continue
        fd = by_seq[seq_name][frame_number]
        out.setdefault(seq_name, []).append({
            "filepath": filepath, "R": fd["viewpoint"]["R"], "T": fd["viewpoint"]["T"],
            "focal_length": fd["viewpoint"]["focal_length"],
            "principal_point": fd["viewpoint"]["principal_point"]})
    return out


def select_subset(annos, seed=0, n_seq=N_SEQ, n_frames=N_FRAMES, min_images=MIN_IMAGES, categories=SEEN_CATEGORIES):
    """Replicates the random stream of test_co3d.py --fast_eval (see module docstring)."""
    random.seed(seed)
    np.random.seed(seed)
    rows, skipped = [], []
    for cat in categories:
        if cat not in annos:
            skipped.append({"category": cat, "reason": "no annotation"})
            continue
        anno = annos[cat]
        names = sorted(anno.keys())
        if len(names) >= n_seq:
            names = random.sample(names, n_seq)
        for seq in sorted(names):
            data = anno[seq]
            if len(data) < min_images:
                skipped.append({"category": cat, "seq": seq, "reason": f"{len(data)} < {min_images} frames"})
                continue
            if any(d["T"][0] + d["T"][1] + d["T"][2] > 1e5 for d in data):
                skipped.append({"category": cat, "seq": seq, "reason": "translation > 1e5"})
                continue
            ids = np.random.choice(len(data), n_frames, replace=False)
            rows.append({"category": cat, "seq": seq, "n_test_frames": len(data), "ids": [int(i) for i in ids],
                         "filepaths": [data[i]["filepath"] for i in ids],
                         "extri_opencv": [convert_pt3d_RT_to_opencv(data[i]["R"], data[i]["T"]).tolist() for i in ids]})
    return rows, skipped


def fetch_annotations(cat, urls, out):
    """Extract the three annotation files of a category from its zip parts (normally <cat>_000.zip)."""
    from remotezip import RemoteZip
    dst = os.path.join(out, "raw_anno")
    need = {f"{cat}/{f}" for f in ANNO_FILES}
    got = {}
    for u in urls:
        if not need - set(got):
            break
        with RemoteZip(u) as z:
            names = set(z.namelist())
            for n in sorted(need & names):
                if n not in got:
                    z.extract(n, path=dst)
                    got[n] = u
    missing = sorted(need - set(got))
    assert not missing, f"{cat}: annotation files not found in any part: {missing}"
    p = lambda f: os.path.join(dst, cat, f)
    set_lists = json.load(open(p(ANNO_FILES[0])))
    seq_annos = json.loads(gzip.open(p(ANNO_FILES[1])).read())
    frame_annos = json.loads(gzip.open(p(ANNO_FILES[2])).read())
    anno = build_test_annotation(set_lists, seq_annos, frame_annos)
    os.makedirs(os.path.join(out, "anno"), exist_ok=True)
    with gzip.open(os.path.join(out, "anno", f"{cat}_test.jgz"), "w") as f:
        f.write(json.dumps(anno).encode("utf-8"))
    return cat, got


def fetch_images(cat, urls, rows, out):
    """Extract the chosen JPEGs of one category; zip parts are listed until every file is found."""
    from remotezip import RemoteZip
    dst = os.path.join(out, "images")
    need = {fp for r in rows for fp in r["filepaths"]}
    have = {fp for fp in need if os.path.exists(os.path.join(dst, fp))}
    todo, where, nbytes = need - have, {}, 0
    for u in urls:
        if not todo:
            break
        for attempt in range(5):
            try:
                with RemoteZip(u) as z:
                    infos = {i.filename: i for i in z.infolist()}
                    for fp in sorted(todo & set(infos)):
                        z.extract(fp, path=dst)
                        where[fp] = os.path.basename(u)
                        nbytes += infos[fp].file_size
                break
            except Exception as e:  # flaky network: retry this part
                print(f"  {cat} {u} attempt {attempt}: {e}", flush=True)
                time.sleep(10 * (attempt + 1))
        todo = todo - set(where)
    return cat, where, sorted(todo), nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--links", default=None, help="local co3d links.json (default: download from GitHub)")
    ap.add_argument("--co3d_rev", default="main")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--select_only", action="store_true", help="annotations + subset.json, no images")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.links:
        links = json.load(open(a.links))
    else:
        links = json.loads(urllib.request.urlopen(LINKS_URL.format(rev=a.co3d_rev), timeout=60).read())
        json.dump(links, open(os.path.join(a.out, "links.json"), "w"))
    full = links["full"]
    log = {"seed": a.seed, "protocol": "vggt evaluation/test_co3d.py --fast_eval", "anno_src": {}, "image_src": {}}

    todo = [c for c in SEEN_CATEGORIES if not os.path.exists(os.path.join(a.out, "anno", f"{c}_test.jgz"))]
    with ProcessPoolExecutor(a.workers) as ex:
        for cat, got in ex.map(fetch_annotations, todo, [full[c] for c in todo], [a.out] * len(todo)):
            log["anno_src"][cat] = got
            print(f"[anno] {cat} {time.time()-t0:.0f}s", flush=True)
    annos = {c: json.loads(gzip.open(os.path.join(a.out, "anno", f"{c}_test.jgz")).read()) for c in SEEN_CATEGORIES}
    rows, skipped = select_subset(annos, seed=a.seed)
    print(f"[select] {len(rows)} sequences, {len(skipped)} skipped, "
          f"{len({r['category'] for r in rows})} categories", flush=True)
    if a.select_only:
        json.dump({"rows": rows, "skipped": skipped}, open(os.path.join(a.out, "subset_preview.json"), "w"))
        return
    missing_all, total = [], 0
    by_cat = {c: [r for r in rows if r["category"] == c] for c in SEEN_CATEGORIES}
    cats = [c for c in SEEN_CATEGORIES if by_cat[c]]
    with ProcessPoolExecutor(a.workers) as ex:
        for cat, where, missing, nb in ex.map(fetch_images, cats, [full[c] for c in cats], [by_cat[c] for c in cats],
                                              [a.out] * len(cats)):
            for r in by_cat[cat]:
                r["zip"] = sorted({where.get(fp, "local") for fp in r["filepaths"]})
            log["image_src"][cat] = sorted(set(where.values()))
            missing_all += missing
            total += nb
            print(f"[images] {cat} {len(where)} new files, {nb/1e6:.1f} MB, missing {len(missing)} {time.time()-t0:.0f}s", flush=True)
    log.update(n_rows=len(rows), n_skipped=len(skipped), missing=missing_all, new_image_bytes=total,
               runtime_s=time.time() - t0)
    json.dump({"protocol": log["protocol"], "seed": a.seed, "n_frames": N_FRAMES, "min_images": MIN_IMAGES,
               "categories": SEEN_CATEGORIES, "image_root": os.path.join(a.out, "images"),
               "rows": rows, "skipped": skipped}, open(os.path.join(a.out, "subset.json"), "w"))
    json.dump(log, open(os.path.join(a.out, "fetch_log.json"), "w"), indent=1)
    print(f"[done] rows={len(rows)} missing={len(missing_all)} new={total/1e9:.2f} GB {time.time()-t0:.0f}s", flush=True)
    sys.exit(1 if missing_all else 0)


if __name__ == "__main__":
    main()
