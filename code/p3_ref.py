"""P3 reference: trained pose conditioning, Pi3X (official repo, yyfz233/Pi3X) with the same preprocessing as pi3
(eval_nonreg.Pi3Runner.load), with no input, GT intrinsics only, or GT intrinsics + GT poses (OpenCV cam2world).
Pi3X takes pixel intrinsics with the pixel-centre-at-i+0.5 convention (T5a), so cx, cy get +0.5 from our
integer-convention K. Data and metrics as p3_run.py. Configs: none, k, kpose."""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_nonreg as EN
import p3_run as PR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["eth3d", "ood", "win", "items"])
    ap.add_argument("--configs", default="none,k,kpose")
    ap.add_argument("--seq_list", nargs="*", default=[])
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if EN.PI3_REPO not in sys.path:
        sys.path.insert(0, EN.PI3_REPO)
    from pi3.models.pi3x import Pi3X
    loader = EN.Pi3Runner.__new__(EN.Pi3Runner)                   # only for .load (pi3 preprocessing)
    model = Pi3X.from_pretrained("yyfz233/Pi3X").cuda().eval()
    dtype = torch.bfloat16
    if a.data == "eth3d":
        items = list(PR.eth3d_items(EN.ETH3D_ROOT, a.scenes.split(",") if a.scenes else None))
    elif a.data == "ood":
        items = list(PR.ood_items(a.seq_list))
    elif a.data == "items":
        items = list(PR.json_items(a.seq_list))
    else:
        items = list(PR.win_items(a.seq_list))
    rows, t0 = [], time.time()
    for n, item in enumerate(items):
        images = loader.load(item["paths"], item["bench"]).cuda()
        K = torch.as_tensor(item["K"], dtype=torch.float32).clone()
        K[:, 0, 2] += 0.5 - (item["off"] - 6.5); K[:, 1, 2] += 0.5 - (item["off"] - 6.5)   # -> centre at i + 0.5
        c2w = torch.as_tensor(np.linalg.inv(item["w2c"]), dtype=torch.float32)
        for c in a.configs.split(","):
            kw = {}
            if c in ("k", "kpose"):
                kw["intrinsics"] = K[None].cuda()
            if c == "kpose":
                kw["poses"] = c2w[None].cuda()
            torch.cuda.synchronize(); ts = time.time()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                pred = model(images[None], **kw)
            torch.cuda.synchronize()
            p = {"w2c": np.linalg.inv(pred["camera_poses"][0].double().cpu().numpy()),
                 "depth": pred["local_points"][0, ..., 2].float().cpu().numpy(), "fwd_s": time.time() - ts}
            row = {"key": item["key"], "cfg": "base" if c == "none" else f"pi3x_{c}", "S": images.shape[0],
                   **{kk: item[kk] for kk in ("s", "src_scene") if kk in item}}
            row.update(PR.metrics(p, item))
            rows.append(row)
            print(f"  {n}/{len(items)} {item['key']} {c}: absrel={row.get('depth_absrel', float('nan')):.4f} "
                  f"auc5={row['auc5']:.1f} auc30={row['auc30']:.1f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"meta": {"model": "pi3x", "data": a.data, "argv": sys.argv, "gpu": torch.cuda.get_device_name(0),
                        "slurm_job": os.environ.get("SLURM_JOB_ID"), "wall_s": time.time() - t0}, "rows": rows}, open(a.out, "w"))
    print(f"[p3_ref] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
