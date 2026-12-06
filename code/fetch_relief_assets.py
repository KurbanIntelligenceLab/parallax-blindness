"""T7 assets: Google Scanned Objects meshes (relief-family twins) and Poly Haven background textures.

GSO (Downs et al. 2022, CC BY 4.0): the model list comes from the public Gazebo Fuel API (owner GoogleResearch, no
account), one zip per model (meshes/model.obj, materials/textures/texture.png, 5 catalogue thumbnails).
Faces are the held-out test family, so models that may carry a face are excluded in three steps:
  1. categories that are mostly figures, dolls, plush or character toys, or boxes with cover art
     (Toys, Action Figures, Stuffed Toys, Legos, Media Cases, Board Games);
  2. a name-token list (dolls, figures, animals, characters, ...);
  3. the OpenCV YuNet face detector (score >= 0.6, thumbnails at 1x and 2x) on the 5 thumbnails of every remaining
     model; any detection excludes the model (false positives only cost objects).
Kept models are converted to mesh.npz (one vertex per distinct (v, vt) pair of the OBJ corners, float32 positions in
metres, float32 uv with v flipped to image rows, int32 triangles; polygons fan-triangulated) and texture.png (area-resized
to 2048 x 2048, a power of two for mip-mapping). The zip is not kept (re-fetchable; its sha256 is in the manifest).
Poly Haven (CC0): 2K diffuse JPEGs of a seeded random subset of the texture catalogue (public API, no account).
Split for both: val if crc32(id) % 5 == 0, else train.
Writes <out>/gso/<name>/{mesh.npz, texture.png, info.json}, <out>/polyhaven/<id>.jpg, <out>/manifest_gso.jsonl,
<out>/manifest_polyhaven.jsonl (url, bytes, sha256, split, kept / exclusion reason) and <out>/summary.json.
Usage: fetch_relief_assets.py --out <dir> [--n_gso 0 (= all candidates)] [--n_tex 240] [--workers 4]
"""
import argparse, hashlib, io, json, os, time, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

FUEL = "https://fuel.gazebosim.org/1.0/GoogleResearch"
PH_API = "https://api.polyhaven.com"
YUNET_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
EXCL_CATS = {"Toys", "Action Figures", "Stuffed Toys", "Legos", "Media Cases", "Board Games"}
EXCL_TOKENS = set("""doll dolls figure figures figurine puppet mask masks face faces head heads baby babies kid kids child children
childrens girl girls boy boys man woman princess prince king queen character characters pony bear bunny rabbit dog dogs cat
puppy kitten lion tiger elephant monkey owl bird duck frog turtle turtles shark whale dolphin fish horse unicorn dragon dino
dinosaur triceratops squirrel racoon raccoon fox wolf cow pig sheep lamb chicken penguin giraffe zebra hippo rhino crocodile
alligator snail bee ladybug mario yoshi pikachu pokemon pokémon spiderman batman superman avengers marvel thor hulk
transformers bumblebee spongebob elmo sesame disney frozen elsa minion minions barbie lalaloopsy thomas henry lego legos
playmobil ninja grimlock ogre sonny""".split())
UA = {"User-Agent": "3drec-research-fetch/1.0 (IU; contact <your email>)"}


def split_of(name):
    return "val" if zlib.crc32(name.encode()) % 5 == 0 else "train"


def get(url, tries=4, timeout=120):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def parse_obj(text):
    """OBJ (v, vt, f) -> positions [N,3], uv [N,2] (v flipped: 0 = top image row), triangles [M,3] with one vertex per
    distinct (v, vt) corner pair."""
    V, T, corners = [], [], []
    for line in text.splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            T.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            c = []
            for tok in line.split()[1:]:
                p = tok.split("/")
                vi = int(p[0]); ti = int(p[1]) if len(p) > 1 and p[1] else 0
                vi = vi - 1 if vi > 0 else len(V) + vi
                ti = (ti - 1 if ti > 0 else len(T) + ti) if ti != 0 else -1
                c.append((vi, ti))
            for i in range(1, len(c) - 1):
                corners += [c[0], c[i], c[i + 1]]
    V = np.asarray(V, np.float64); T = np.asarray(T, np.float64) if T else np.zeros((1, 2))
    cor = np.asarray(corners, np.int64)
    if (cor[:, 1] < 0).any():
        raise ValueError("faces without texture coordinates")
    key = cor[:, 0] * (len(T) + 1) + cor[:, 1]
    uniq, inv = np.unique(key, return_inverse=True)
    vi, ti = uniq // (len(T) + 1), uniq % (len(T) + 1)
    uv = T[ti].copy(); uv[:, 1] = 1.0 - uv[:, 1]
    return V[vi].astype(np.float32), uv.astype(np.float32), inv.reshape(-1, 3).astype(np.int32)


class FaceCheck:
    def __init__(self, model):
        self.det = cv2.FaceDetectorYN.create(model, "", (320, 320), 0.6, 0.3, 5000)

    def score(self, img):
        best = 0.0
        for sc in (1.0, 2.0):
            x = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) if sc != 1 else img
            self.det.setInputSize((x.shape[1], x.shape[0]))
            _, f = self.det.detect(x)
            if f is not None and len(f):
                best = max(best, float(f[:, -1].max()))
        return best


def do_gso(name, out, face_model):
    url = f"{FUEL}/models/{name}/tip/{name}.zip"
    rec = {"name": name, "url": url, "split": split_of(name)}
    try:
        data = get(url)
        rec.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        z = zipfile.ZipFile(io.BytesIO(data))
        fc = FaceCheck(face_model)                                     # one detector per call (thread safety)
        scores = []
        for t in sorted(n for n in z.namelist() if n.startswith("thumbnails/") and n.endswith(".jpg")):
            img = cv2.imdecode(np.frombuffer(z.read(t), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                scores.append(fc.score(img))
        rec["face_scores"] = scores
        if any(s >= 0.6 for s in scores):
            rec["kept"] = False; rec["reason"] = "face_detector"
            return rec
        v, uv, f = parse_obj(z.read("meshes/model.obj").decode("utf-8", "replace"))
        tex = cv2.imdecode(np.frombuffer(z.read("materials/textures/texture.png"), np.uint8), cv2.IMREAD_COLOR)
        rec.update(n_vert=int(len(v)), n_tri=int(len(f)), tex_shape=list(tex.shape[:2]))
        d = os.path.join(out, "gso", name)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "mesh.npz"), v=v, uv=uv, f=f)
        if tex.shape[:2] != (2048, 2048):
            tex = cv2.resize(tex, (2048, 2048), interpolation=cv2.INTER_AREA if tex.shape[0] > 2048 else cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(d, "texture.png"), tex)
        rec["kept"] = True
        json.dump(rec, open(os.path.join(d, "info.json"), "w"))
    except Exception as e:
        rec["kept"] = False; rec["reason"] = f"error: {e}"
    return rec


def do_tex(tid, out):
    rec = {"id": tid, "split": split_of(tid)}
    try:
        files = json.loads(get(f"{PH_API}/files/{tid}"))
        url = files["Diffuse"]["2k"]["jpg"]["url"]
        data = get(url)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        rec.update(url=url, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), shape=list(img.shape[:2]),
                   gray_std=float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std() / 255))
        open(os.path.join(out, "polyhaven", f"{tid}.jpg"), "wb").write(data)
        rec["kept"] = True
    except Exception as e:
        rec["kept"] = False; rec["reason"] = f"error: {e}"
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_gso", type=int, default=0, help="0 = every candidate that passes the category / name filters")
    ap.add_argument("--n_tex", type=int, default=240)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "gso"), exist_ok=True); os.makedirs(os.path.join(a.out, "polyhaven"), exist_ok=True)
    t0 = time.time()
    face_model = os.path.join(a.out, "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(face_model):
        open(face_model, "wb").write(get(YUNET_URL))
    # ---- GSO catalogue
    models, page = [], 1
    while True:
        try:
            x = json.loads(get(f"{FUEL}/models?page={page}&per_page=100"))
        except Exception:
            break
        if not isinstance(x, list) or not x:
            break
        models += x; page += 1
    json.dump(models, open(os.path.join(a.out, "gso_catalogue.json"), "w"))
    excluded, cand = [], []
    for m in models:
        cats = set(m.get("categories") or [])
        toks = set(m["name"].lower().replace("-", "_").split("_"))
        if cats & EXCL_CATS:
            excluded.append({"name": m["name"], "kept": False, "reason": "category:" + ",".join(sorted(cats & EXCL_CATS))})
        elif toks & EXCL_TOKENS:
            excluded.append({"name": m["name"], "kept": False, "reason": "name:" + ",".join(sorted(toks & EXCL_TOKENS))})
        else:
            cand.append(m["name"])
    cand = sorted(cand, key=lambda n: zlib.crc32(("gso" + n).encode()))  # fixed pseudo-random order
    if a.n_gso > 0:
        cand = cand[:a.n_gso]
    print(f"catalogue {len(models)}, filtered out {len(excluded)}, candidates {len(cand)}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        recs = list(ex.map(lambda n: do_gso(n, a.out, face_model), cand))
    with open(os.path.join(a.out, "manifest_gso.jsonl"), "w") as f:
        for r in excluded + recs:
            f.write(json.dumps(r) + "\n")
    # ---- Poly Haven textures
    cat = json.loads(get(f"{PH_API}/assets?t=textures"))
    ids = sorted(cat)
    pick = [ids[i] for i in np.random.default_rng(0).choice(len(ids), min(a.n_tex, len(ids)), replace=False)]
    with ThreadPoolExecutor(a.workers) as ex:
        trecs = list(ex.map(lambda t: do_tex(t, a.out), pick))
    with open(os.path.join(a.out, "manifest_polyhaven.jsonl"), "w") as f:
        for r in trecs:
            f.write(json.dumps(r) + "\n")
    kept = [r for r in recs if r.get("kept")]
    summ = {"gso_catalogue": len(models), "gso_filtered_by_category_or_name": len(excluded), "gso_candidates": len(cand),
            "gso_face_detector_excluded": sum(1 for r in recs if r.get("reason") == "face_detector"),
            "gso_errors": sum(1 for r in recs if str(r.get("reason", "")).startswith("error")), "gso_kept": len(kept),
            "gso_kept_split": {s: sum(1 for r in kept if r["split"] == s) for s in ("train", "val")},
            "gso_zip_bytes": int(sum(r.get("bytes", 0) for r in recs)),
            "polyhaven_kept": sum(1 for r in trecs if r.get("kept")),
            "polyhaven_split": {s: sum(1 for r in trecs if r.get("kept") and r["split"] == s) for s in ("train", "val")},
            "polyhaven_bytes": int(sum(r.get("bytes", 0) for r in trecs)), "seconds": round(time.time() - t0)}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)
