"""P2 (Idea 4): zero-parallax counterfactual input -> "measured or guessed" map, training-free.

For each sequence (as the model saw it: the processed twin set, e.g. f1_ood_v2_rn):
  1. run the model on the real frames (as run_models.py);
  2. build the counterfactual: frame 0 kept bit-identical; frames k >= 1 replaced by the RAW frame 0 (same name in the
     unprocessed root, --raw_from/--raw_to) warped into camera k by the homography of the fronto-parallel plane at the
     median frame-0 depth, with the camera motion taken from the MODEL's own predicted relative cameras and focal
     (--cams model) or from the GT meta cameras, GT K and GT median depth (--cams gt, an analysis upper bound);
     the warp is gen_twins.warp_view (WARP_SS 2); pixels of view k that frame 0 does not cover are filled from the
     raw real frame k (--fill real, default; --fill grey keeps the twin generator's grey), so the appearance does not
     change outside the overlap (a grey border alone moved VGGT's frame-0 log-depth by 5-8 % at zero parallax);
     then the same eval processing as the twin set (photo_aug.eval_denoise_renoise, NL-means h 2 + fresh noise 2/255, seeded per sequence);
  3. run the model on the counterfactual.
The counterfactual has the same appearance and the same camera motion but no parallax, so a frame-0 pixel whose depth
does not change was not measured from parallax. Output per sequence: real outputs (depth_z, conf, cam_trans,
cam_quats, focal_px, res) and frame-0 outputs of the counterfactual (depth0_cf, conf0_cf, cam_trans_cf,
cam_quats_cf, focal_px_cf), depth0_null (frame 0 of the null counterfactual: real frames k re-noised), plane_d, cams, seq_dir, t.
"""
import argparse, glob, os, shutil, tempfile, time, zlib, json
import numpy as np
import cv2
import torch
from run_models import MODEL_CONFIG, load_views, focal_from_rays
from refine_mc import quat_to_R
from photo_aug import eval_denoise_renoise
import gen_twins

gen_twins.WARP_SS = 2


def outputs(res):
    depth, conf, ct, cq, foc = [], [], [], [], []
    for r in res:
        pc = r["pts3d_cam"][0].float().cpu().numpy(); pc = pc[0] if pc.ndim == 4 else pc
        depth.append(pc[..., 2].astype(np.float32))
        c = r.get("conf")
        conf.append((c[0].float().cpu().numpy() if c is not None else np.ones_like(pc[..., 2])).astype(np.float32).reshape(pc.shape[:2]))
        ct.append(r["cam_trans"][0].float().cpu().numpy()); cq.append(r["cam_quats"][0].float().cpu().numpy())
        foc.append(focal_from_rays(r["ray_directions"][0].float().cpu().numpy()))
    return np.stack(depth), np.stack(conf), np.stack(ct), np.stack(cq), np.array(foc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vggt"); ap.add_argument("--seq_list", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cams", default="model", choices=["model", "gt"])
    ap.add_argument("--raw_from", default="/stimuli/f1_ood_v2_rn/"); ap.add_argument("--raw_to", default="/stimuli/f1_ood_v2/")
    ap.add_argument("--fill", default="real", choices=["real", "grey"])
    ap.add_argument("--keep_frames", type=int, default=3, help="keep the counterfactual PNGs of the first N sequences")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    from mapanything.models import init_model_from_config
    device = "cuda"; cfg = MODEL_CONFIG[a.model]; RES = cfg["resolution"]
    assert RES == gen_twins.RES, "the twin warp is written for 518 px"
    model = init_model_from_config(a.model, device=device).eval()
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    os.makedirs(a.out_dir, exist_ok=True); keep_dir = os.path.join(a.out_dir, "_frames"); os.makedirs(keep_dir, exist_ok=True)
    tmp_root = tempfile.mkdtemp(prefix="p2cf_")
    print(f"[p2_cf] model={a.model} cams={a.cams} gpu={torch.cuda.get_device_name(0)} n_seq={len(seqs)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(a.out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        t0 = time.time()
        with torch.no_grad():
            real = outputs(model(load_views(sd, RES, cfg["norm_type"], device)))
        D, C, ct, cq, foc = real
        S, h, w = D.shape
        m = json.load(open(os.path.join(sd, "meta.json")))
        if a.cams == "model":
            f = foc * w / RES                                            # focal in px of the 518 image grid
            Ks = [np.array([[fk, 0, RES / 2], [0, fk, RES / 2], [0, 0, 1.0]]) for fk in f]
            Rm = [quat_to_R(q) for q in cq.astype(np.float64)]
            rel = [(Rm[k].T @ Rm[0], Rm[k].T @ (ct[0] - ct[k])) for k in range(S)]
            Dc = cv2.resize(D[0], (RES, RES), interpolation=cv2.INTER_NEAREST)
            cm = Dc[int(.1 * RES):int(.9 * RES), int(.1 * RES):int(.9 * RES)]
            plane_d = float(np.median(cm[cm > 0]))
        else:
            K = np.array(m["K"], float); Ks = [K] * S
            rel = [(np.array(c["R_cw"], float), np.array(c["t_cw"], float)) for c in m["cams"]]
            g = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0]
            plane_d = float(np.median(g[g > 0]))
        raw0 = cv2.imread(os.path.join(sd.replace(a.raw_from, a.raw_to), "00.png"))
        assert raw0 is not None, sd.replace(a.raw_from, a.raw_to)
        rgb0 = cv2.cvtColor(raw0, cv2.COLOR_BGR2RGB)
        td = os.path.join(tmp_root, key); os.makedirs(td, exist_ok=True)
        shutil.copy(os.path.join(sd, "00.png"), os.path.join(td, "00.png"))       # frame 0: the processed input itself
        rng = np.random.default_rng(zlib.crc32(("cf" + sd).encode())); cover = []
        for k in range(1, S):
            R, t = rel[k]
            img, _, vk = gen_twins.warp_view(rgb0, np.zeros(rgb0.shape[:2], np.float32), Ks[0], Ks[k], R, t, plane_d)
            bgr = cv2.cvtColor(np.clip(np.round(img * 255), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if a.fill == "real":
                rawk = cv2.imread(os.path.join(sd.replace(a.raw_from, a.raw_to), f"{k:02d}.png"))
                inner = cv2.erode(vk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)    # avoid the grey-blended rim
                bgr = np.where(inner[..., None], bgr, rawk)
            cover.append(float(vk.mean()))
            cv2.imwrite(os.path.join(td, f"{k:02d}.png"), eval_denoise_renoise(bgr, rng, 2 / 255, 2))
        with torch.no_grad():
            cf = outputs(model(load_views(td, RES, cfg["norm_type"], device)))
        # null counterfactual: the same real frames k, re-processed with fresh noise (frame 0 fixed): the noise floor of
        # the response, and a perturbation-variance baseline (ReVar3R-like)
        rng2 = np.random.default_rng(zlib.crc32(("null" + sd).encode()))
        for k in range(1, S):
            rawk = cv2.imread(os.path.join(sd.replace(a.raw_from, a.raw_to), f"{k:02d}.png"))
            cv2.imwrite(os.path.join(td, f"{k:02d}.png"), eval_denoise_renoise(rawk, rng2, 2 / 255, 2))
        with torch.no_grad():
            nul = outputs(model(load_views(td, RES, cfg["norm_type"], device)))
        if i < a.keep_frames:
            shutil.copytree(td, os.path.join(keep_dir, key), dirs_exist_ok=True)
        shutil.rmtree(td)
        np.savez_compressed(of, depth_z=D, conf=C, cam_trans=ct, cam_quats=cq, focal_px=foc, res=RES,
                            depth0_cf=cf[0][0], conf0_cf=cf[1][0], depth0_null=nul[0][0], cam_trans_cf=cf[2], cam_quats_cf=cf[3], focal_px_cf=cf[4],
                            plane_d=plane_d, cams=a.cams, fill=a.fill, cover=np.array(cover), model=a.model, seq_dir=sd, t=time.time() - t0)
        if i % 50 == 0:
            print(f"  {i}/{len(seqs)} {time.time() - t0:.2f}s plane_d={plane_d:.3f}", flush=True)
    print("[p2_cf] done", flush=True)


if __name__ == "__main__":
    main()
