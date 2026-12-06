"""Prevalence of flat pictured surfaces in a view: per-frame NYU40 label shares from Hypersim (Roberts et al., ICCV 2021, CC BY-SA 3.0).

The label images (frame.XXXX.semantic.hdf5 = NYU40 ids 1..40, -1 unlabeled; frame.XXXX.semantic_instance.hdf5 = object ids) are
not on the cluster, so they are read from the scene zips of the public release by HTTP range requests (remotezip, ~17 KB per file,
nothing else of the 1.9 TB set; same mechanism as hypersim_fetch_traj.py). Per frame the script keeps only numbers: the pixel share of
each of the 40 classes (+ unlabeled) and, for the flat-surface classes, the share of the LARGEST single instance, so a row of the
output is a view, not an image. One .npz per scene (re-runs skip finished scenes).
Frames: every --stride-th frame of every camera trajectory marked included_in_public_release in metadata_images_split_scene_v1.csv.
NYU40 ids used downstream (prevalence_tables.py): 11 picture, 19 mirror, 25 television, 26 paper, 30 whiteboard.
Usage: prevalence_hypersim.py --meta metadata_images_split_scene_v1.csv --out DIR [--stride 4] [--threads 16] [--max_scenes N]"""
import argparse, csv, io, os, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np

URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{}.zip"
FLAT_IDS = (11, 19, 25, 26, 30)           # picture, mirror, television, paper, whiteboard (largest-instance share kept for these)


def view_stats(sem, inst):
    s = np.where(sem < 0, 0, sem).astype(np.int64)
    share = np.bincount(s.ravel(), minlength=41)[:41] / s.size
    top = np.zeros(len(FLAT_IDS)); n_inst = np.zeros(len(FLAT_IDS))
    for j, c in enumerate(FLAT_IDS):
        m = sem == c
        if m.any():
            ids, cnt = np.unique(inst[m], return_counts=True)
            top[j] = cnt.max() / s.size; n_inst[j] = len(ids)
    return share.astype(np.float32), top.astype(np.float32), n_inst.astype(np.float32)


def do_scene(scene, frames, out_dir, tries=4):
    import h5py
    from remotezip import RemoteZip
    of = os.path.join(out_dir, scene + ".npz")
    if os.path.exists(of):
        return scene, "have", 0
    err = "?"
    for t in range(tries):                                        # the CDN drops some TLS connections under load
        try:
            rows, share, top, ninst = [], [], [], []
            with RemoteZip(URL.format(scene)) as z:
                names = set(z.namelist())
                for cam, fid in frames:
                    base = f"{scene}/images/scene_{cam}_geometry_hdf5/frame.{fid:04d}."
                    if base + "semantic.hdf5" not in names or base + "semantic_instance.hdf5" not in names:
                        continue
                    with h5py.File(io.BytesIO(z.read(base + "semantic.hdf5")), "r") as h:
                        sem = np.asarray(h["dataset"])
                    with h5py.File(io.BytesIO(z.read(base + "semantic_instance.hdf5")), "r") as h:
                        inst = np.asarray(h["dataset"])
                    a, b, c = view_stats(sem, inst)
                    rows.append((cam, fid)); share.append(a); top.append(b); ninst.append(c)
            np.savez_compressed(of + ".tmp.npz", cam=np.array([r[0] for r in rows]), fid=np.array([r[1] for r in rows]),
                                share=np.array(share), top=np.array(top), n_inst=np.array(ninst), flat_ids=np.array(FLAT_IDS))
            os.rename(of + ".tmp.npz", of)
            return scene, "ok", len(rows)
        except Exception as e:
            err = f"ERR {type(e).__name__}: {str(e)[:160]}"
            time.sleep(10 * (t + 1))
    return scene, err, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=4); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max_scenes", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    per = defaultdict(lambda: defaultdict(list)); n_all = n_inc = 0
    for r in csv.DictReader(open(a.meta)):
        n_all += 1
        if r["included_in_public_release"] != "True":
            continue
        n_inc += 1
        per[r["scene_name"]][r["camera_name"]].append(int(r["frame_id"]))
    scenes = sorted(per)
    if a.max_scenes:
        scenes = scenes[:a.max_scenes]
    work = []
    for sc in scenes:
        fr = [(cam, f) for cam, fs in sorted(per[sc].items()) for f in sorted(fs)[::a.stride]]
        work.append((sc, fr))
    print(f"[prevalence_hypersim] csv rows {n_all}, included {n_inc}, scenes {len(scenes)}, frames to read {sum(len(w[1]) for w in work)} "
          f"(stride {a.stride})", flush=True)
    t0 = time.time(); tot = 0
    with ThreadPoolExecutor(a.threads) as ex:
        for i, (sc, st, n) in enumerate(ex.map(lambda w: do_scene(w[0], w[1], a.out), work)):
            tot += n
            if st not in ("ok", "have") or i % 20 == 0:
                print(f"  {i + 1}/{len(work)} {sc} {st} {n} frames  ({time.time() - t0:.0f}s, {tot} total)", flush=True)
    print(f"[prevalence_hypersim] done, {tot} new frames, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
