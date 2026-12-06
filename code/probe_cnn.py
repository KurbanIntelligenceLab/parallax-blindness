"""Single-frame CNN shortcut probe (advisor decision D, item 2 / D12).

One frame cannot contain parallax. If a CNN separates scene from print twins from ONE frame (k >= 1;
frame 0 is identical by construction), the classes differ by something other than parallax. The
3-feature logistic audit (shortcut_audit.py) cannot see local cues such as polygon edges; a CNN, and
VGGT, can.

Training: ResNet-18 (ImageNet weights), one logit, on single frames k = 1..N-1 of train-volume twins
(render + traj; val and eval volumes excluded), random 256x256 crops at full resolution, horizontal
flip, AdamW, AMP. Evaluation: whole 518x518 frames (the network is fully convolutional up to global
pooling); per-sequence score = mean logit over frames 1..N-1. AUROC (print = positive) per eval set and
per s, with a bootstrap 95% CI over scenes (Hypersim scene / real sequence), and per frame index.
One GPU type is used for the whole probe (it is self-contained).
"""
import argparse, glob, json, os, random, time
from collections import defaultdict
import numpy as np
import cv2
import torch
import torch.nn as nn

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def scene_group(tag):
    return "_".join(tag.split("_")[:3]) if tag.startswith("ai_") else tag.rsplit("_", 1)[0]


def twin_seqs(root, keep_volume):
    """(seq_dir, label, s, group) for both members of every pair in a twin root (index_*.jsonl) or an
    F1-style root (list_f1*.txt with scene/print dirs)."""
    out = []
    idx = [] if os.path.isfile(root) else sorted(glob.glob(os.path.join(root, "index_*.jsonl")))
    if idx:
        for f in idx:
            for l in open(f):
                r = json.loads(l)
                if r["s"] <= 0 or not keep_volume(r.get("volume", "")):
                    continue
                g = r["src_scene"]
                out += [(r["scene_dir"], 0, r["s"], g), (r["print_dir"], 1, r["s"], g)]
    else:
        lists = [root] if os.path.isfile(root) else sorted(glob.glob(os.path.join(root, "list_f1*.txt")))
        for lf in lists:
            for sd in [l.strip() for l in open(lf) if l.strip()]:
                m = json.load(open(os.path.join(sd, "meta.json")))
                if m["s"] <= 0:
                    continue
                out.append((sd, 1 if m["cls"] == "print" else 0, m["s"], scene_group(os.path.basename(sd))))
    return out


def frames_of(sd):
    return sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))[1:]


AUG = False


def load(path):
    x = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    if AUG:                                                           # the training-time jitter (photo_aug.py), per frame
        import photo_aug
        rng = np.random.default_rng()
        x = photo_aug.jitter_frame(x, rng)
        if photo_aug.NOISE_JPEG:                                      # + fresh noise / JPEG re-encode (v1d training transform)
            x = photo_aug.noise_jpeg_frame(x, rng)
    return (x - MEAN) / STD


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, items, crop=256):
        self.items = [(f, y) for sd, y, s, g in items for f in frames_of(sd)]
        self.crop = crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        x = load(f)
        h, w = x.shape[:2]
        y0, x0 = random.randint(0, h - self.crop), random.randint(0, w - self.crop)
        x = x[y0:y0 + self.crop, x0:x0 + self.crop]
        if random.random() < 0.5:
            x = x[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), torch.tensor(float(y))


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = [(f, k, j) for j, (sd, y, s, g) in enumerate(items) for k, f in enumerate(frames_of(sd))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, k, j = self.items[i]
        return torch.from_numpy(np.ascontiguousarray(load(f).transpose(2, 0, 1))), k, j


def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else None


def boot(y, p, g, n=1000, seed=0):
    rng = np.random.default_rng(seed); ug = np.array(sorted(set(g))); bs = []
    idx_of = {u: np.nonzero(g == u)[0] for u in ug}
    for _ in range(n):
        ii = np.concatenate([idx_of[u] for u in rng.choice(ug, len(ug))])
        a = auroc(y[ii], p[ii])
        if a is not None:
            bs.append(a)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None


@torch.no_grad()
def evaluate(model, items, dev, workers, return_scores=False):
    dl = torch.utils.data.DataLoader(EvalSet(items), batch_size=32, num_workers=workers)
    logit = defaultdict(dict)
    for x, k, j in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x.to(dev)).float().squeeze(1).cpu().numpy()
        for zz, kk, jj in zip(z, k.tolist(), j.tolist()):
            logit[jj][kk] = float(zz)
    y = np.array([it[1] for it in items]); s = np.array([it[2] for it in items]); g = np.array([it[3] for it in items])
    p = np.array([np.mean(list(logit[j].values())) for j in range(len(items))])
    if return_scores:
        return p
    res = {"n_seq": len(items), "n_groups": len(set(g)), "auroc": auroc(y, p), "auroc_ci": boot(y, p, g), "per_s": {}, "per_frame": {}}
    for sv in sorted(set(s)):
        ii = np.nonzero(s == sv)[0]
        res["per_s"][str(sv)] = {"n_seq": int(len(ii)), "auroc": auroc(y[ii], p[ii]), "auroc_ci": boot(y[ii], p[ii], g[ii], n=500)}
    for kk in sorted({k for d in logit.values() for k in d}):
        pk = np.array([logit[j].get(kk, np.nan) for j in range(len(items))]); ok = np.isfinite(pk)
        res["per_frame"][str(kk + 1)] = auroc(y[ok], pk[ok])
    return res


def train_model(train, epochs, workers, dev):
    import torchvision
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(TrainSet(train), batch_size=64, shuffle=True, num_workers=workers, drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=epochs * len(dl))
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        for x, y in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.to(dev)).float().squeeze(1), y.to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return model.eval()


def cv_probe(items, epochs, workers, dev, folds=0):
    """Leave-one-group-out (group = real sequence): train on the others, score the held-out one; the
    pooled out-of-fold scores give the AUROC (does this set carry its OWN single-frame cue?).
    folds > 0: grouped K-fold instead (groups shuffled with seed 0 into K folds; for sets with many groups)."""
    groups = sorted({it[3] for it in items}); scores = {}
    if folds > 0:
        perm = np.random.default_rng(0).permutation(len(groups))
        parts = [{groups[i] for i in perm[k::folds]} for k in range(folds)]
    else:
        parts = [{g} for g in groups]
    for held in parts:
        model = train_model([it for it in items if it[3] not in held], epochs, workers, dev)
        test = [it for it in items if it[3] in held]
        r = evaluate(model, test, dev, workers, return_scores=True)
        for it, sc in zip(test, r):
            scores[it[0]] = sc
    y = np.array([it[1] for it in items]); p = np.array([scores[it[0]] for it in items])
    s = np.array([it[2] for it in items]); gg = np.array([it[3] for it in items])
    res = {"n_seq": len(items), "n_groups": len(groups), "n_folds": len(parts), "auroc": auroc(y, p), "auroc_ci": boot(y, p, gg), "per_s": {}}
    for sv in sorted(set(s)):
        ii = np.nonzero(s == sv)[0]
        res["per_s"][str(sv)] = {"n_seq": int(len(ii)), "auroc": auroc(y[ii], p[ii])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_roots", nargs="+", required=True)
    ap.add_argument("--eval_roots", nargs="+", required=True, help="name=root pairs")
    ap.add_argument("--train_exclude_volumes", default="003,005,035,001,002,007,010,012,013,019,021,022,023,026,027,028,029,031,033,034,041,042,043,045,046,053,055")
    ap.add_argument("--val_volumes", default="003,005,035")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", action="store_true", help="apply the training photometric jitter to every frame (train and eval)")
    ap.add_argument("--cv_roots", nargs="*", default=[], help="name=root: leave-one-sequence-out probe trained on that set itself")
    ap.add_argument("--noise_jpeg", action="store_true", help="with --aug: also the noise / JPEG re-encode of the v1d training transform")
    ap.add_argument("--cv_folds", type=int, default=0, help="0: leave-one-group-out (default); K: grouped K-fold")
    a = ap.parse_args()
    if a.noise_jpeg:
        import photo_aug
        photo_aug.NOISE_JPEG = True
    global AUG
    AUG = a.aug
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"
    excl = set(a.train_exclude_volumes.split(",")); valv = set(a.val_volumes.split(","))
    train = [it for r in a.train_roots for it in twin_seqs(r, lambda v: v not in excl)]
    val = {f"val_{os.path.basename(r.rstrip('/'))}": [it for it in twin_seqs(r, lambda v: v in valv)] for r in a.train_roots}
    import torchvision
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(TrainSet(train), batch_size=64, shuffle=True, num_workers=a.workers, drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=a.epochs * len(dl))
    lossf = nn.BCEWithLogitsLoss()
    rep = {"n_train_seq": len(train), "n_train_frames": len(dl.dataset), "epochs": a.epochs, "gpu": torch.cuda.get_device_name(0),
           "train_roots": a.train_roots, "log": []}
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tot = 0.0
        for i, (x, y) in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.to(dev)).float().squeeze(1), y.to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += float(loss)
        rep["log"].append({"epoch": ep + 1, "loss": tot / len(dl), "sec": time.time() - t0})
        print(json.dumps(rep["log"][-1]), flush=True)
    model.eval()
    rep["eval"] = {}
    for name, items in val.items():
        rep["eval"][name] = evaluate(model, items, dev, a.workers)
        print(name, json.dumps({k: rep["eval"][name][k] for k in ["n_seq", "auroc", "auroc_ci"]}), flush=True)
    for kv in a.eval_roots:
        name, root = kv.split("=")
        items = twin_seqs(root, lambda v: True)
        rep["eval"][name] = evaluate(model, items, dev, a.workers)
        print(name, json.dumps({k: rep["eval"][name][k] for k in ["n_seq", "auroc", "auroc_ci"]}), flush=True)
    torch.save(model.state_dict(), a.out.replace(".json", ".pt"))
    for kv in a.cv_roots:
        name, root = kv.split("=")
        items = [it for r in root.split(",") for it in twin_seqs(r, lambda v: True)]
        rep["eval"][f"cv_{name}"] = cv_probe(items, a.epochs, a.workers, dev, a.cv_folds)
        print(f"cv_{name}", json.dumps({k: rep["eval"][f"cv_{name}"][k] for k in ["n_seq", "n_groups", "auroc", "auroc_ci"]}), flush=True)
    rep["aug"] = a.aug; rep["noise_jpeg"] = a.noise_jpeg
    json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
