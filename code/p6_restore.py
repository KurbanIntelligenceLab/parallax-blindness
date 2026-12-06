"""P6 (GPU): restore-first baseline. Each degraded frame of an item is restored by an off-the-shelf model matched to its
degradation type, then the reconstruction model runs on the restored set (p6_infer.py --prefix rs).

Models (official code and weights, no training): Restormer (Zamir et al., CVPR 2022; MIT) `motion_deblurring.pth` for
motion blur (RealX3D motion_*, synthetic blur), `single_image_defocus_deblurring.pth` for defocus; Retinexformer
(Cai et al., ICCV 2023; MIT) `LOL_v2_real.pth` for low light (RealX3D lowlight, synthetic dark).
The degradation type is taken from the item (oracle choice) and only the frames labelled degraded are restored:
this is the most favourable version of restore-first (a blind pipeline would also have to classify and would touch
clean frames). Frames are resized to long side 1024 (INTER_AREA; the loader's own size) before restoration and
reflect-padded to a multiple of 8.
Output: restored PNGs under --out_img and, per input item file, <out_items>/rs_<name>.json with the same item ids and
the restored paths.
Usage: p6_restore.py --items F.json ... --code DIR --weights DIR --out_img DIR --out_items DIR [--split dev]
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

import p6_degrade as D

KIND = {"motion_mild": "motion", "motion_strong": "motion", "blur": "motion", "defocus_mild": "defocus",
        "defocus_strong": "defocus", "lowlight": "low", "dark": "low"}


def load_models(code, wdir, device):
    sys.path.insert(0, code)
    from restormer_arch import Restormer
    from RetinexFormer_arch import RetinexFormer
    ms = {}
    for k, f in (("motion", "motion_deblurring.pth"), ("defocus", "single_image_defocus_deblurring.pth")):
        m = Restormer(LayerNorm_type="WithBias")
        m.load_state_dict(torch.load(os.path.join(wdir, f), map_location="cpu", weights_only=True)["params"])
        ms[k] = m.to(device).eval()
    m = RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    sd = torch.load(os.path.join(wdir, "LOL_v2_real.pth"), map_location="cpu", weights_only=True)
    m.load_state_dict(sd.get("params", sd))
    ms["low"] = m.to(device).eval()
    return ms


@torch.no_grad()
def restore(model, img_bgr, device):
    x = torch.from_numpy(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).float().div(255).permute(2, 0, 1)[None].to(device)
    h, w = x.shape[-2:]
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    y = model(x)[..., :h, :w].clamp(0, 1)
    return cv2.cvtColor((y[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--code", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--out_img", required=True); ap.add_argument("--out_items", required=True)
    ap.add_argument("--split", default="")
    ap.add_argument("--ks", default="")
    a = ap.parse_args()
    device = "cuda"
    t0 = time.time()
    ms = load_models(a.code, a.weights, device)
    print(f"[restore] models loaded {time.time()-t0:.0f}s gpu={torch.cuda.get_device_name(0)}", flush=True)
    os.makedirs(a.out_items, exist_ok=True)
    done = {}
    for f in a.items:
        items = json.load(open(f))
        if a.split:
            items = [it for it in items if it.get("split") == a.split]
        if a.ks:
            items = [it for it in items if it.get("k") in {int(k) for k in a.ks.split(",")}]
        out = []
        for n, it in enumerate(items):
            kind = KIND[it["cond"]]
            paths = []
            for p, deg in zip(it["paths"], it["deg"]):
                if not deg:
                    paths.append(p); continue
                key = (kind, p)
                if key not in done:
                    op = os.path.join(a.out_img, kind, hashlib.md5(p.encode()).hexdigest()[:16] + ".png")
                    if not os.path.exists(op):
                        os.makedirs(os.path.dirname(op), exist_ok=True)
                        im = D.resize_long(cv2.imread(p, cv2.IMREAD_COLOR))
                        cv2.imwrite(op, restore(ms[kind], im, device))
                    done[key] = op
                paths.append(done[key])
            out.append(dict(it, paths=paths, restored=kind))
            if n % 25 == 0:
                print(f"  {os.path.basename(f)} {n}/{len(items)} {it['id']} {time.time()-t0:.0f}s", flush=True)
        json.dump(out, open(os.path.join(a.out_items, "rs_" + os.path.basename(f)), "w"))
    print("[restore] done", len(done), "frames", flush=True)


if __name__ == "__main__":
    main()
