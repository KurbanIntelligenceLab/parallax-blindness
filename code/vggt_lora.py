"""VGGT-1B + LoRA (peft) and the official VGGT training losses, for counterfactual twin training.

Model: VGGT-1B built from the local HF snapshot (no hub call), track head off. LoRA adapters are
put on the linear layers of the alternating-attention aggregator (frame and global blocks: attn.qkv,
attn.proj, mlp.fc1, mlp.fc2); the DINOv2 patch embedder and the heads stay frozen unless asked.
The frozen base model is the same network with the adapters disabled (peft `disable_adapter`), so
the distillation teacher costs no extra weights.

Losses: the official VGGT functions from `training/loss.py` (camera: L1 on absT_quaR_FoV pose
encoding over the 4 refinement stages; depth: aleatoric confidence term gamma*|d-d*|*c - alpha*log c,
plain regression term, multi-scale gradient term; points: same form, off by default as in the
official fine-tuning config) and the official batch normalisation
(`train_utils/normalization.py`: first camera = world, scale = mean distance of valid points).
Nothing in those files is changed. Training needs PYTHONPATH=envs/train_overlay (peft, iopath).
"""
import glob, json, os, sys
import numpy as np
import torch

ROOT = os.environ.get("R3D_ROOT", "<project_root>")
VGGT_REPO = os.path.join(ROOT, "code/third_party/vggt")
for p in [os.path.join(VGGT_REPO, "training"), VGGT_REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)
from vggt.models.vggt import VGGT                                                     # noqa: E402
from loss import compute_camera_loss, compute_depth_loss, compute_point_loss           # noqa: E402  (official)
from train_utils.normalization import normalize_camera_extrinsics_and_points_batch   # noqa: E402  (official)

LORA_TARGETS = r".*aggregator\.(frame|global)_blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))"
CAMERA_CFG = {"weight": 5.0, "loss_type": "l1"}                                       # official default.yaml
DEPTH_CFG = {"weight": 1.0, "gradient_loss_fn": "grad", "valid_range": 0.98}
POINT_CFG = {"weight": 1.0, "gradient_loss_fn": "normal", "valid_range": 0.98}


def vggt_snapshot():
    c = glob.glob(os.path.join(ROOT, "hf_cache/hub/models--facebook--VGGT-1B/snapshots/*/model.safetensors"))
    assert c, "VGGT-1B snapshot not found in hf_cache"
    return c[0]


def build_vggt(enable_point=False, ckpt=None):
    """Base VGGT-1B (or a merged fine-tuned state dict); the track head is never built."""
    from safetensors.torch import load_file
    model = VGGT(enable_camera=True, enable_depth=True, enable_point=enable_point, enable_track=False)
    sd = load_file(vggt_snapshot()) if ckpt is None else torch.load(ckpt, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f"missing keys: {missing[:5]}"
    assert all(k.startswith(("track_head", "point_head")) for k in unexpected), unexpected[:5]
    return model


def add_lora(model, r=16, alpha=32, dropout=0.0, train_heads=()):
    """Wrap the aggregator linears with LoRA; optionally unfreeze whole heads ('camera', 'depth')."""
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS, bias="none")
    pm = get_peft_model(model, cfg)
    for h in train_heads:
        for p in getattr(pm.base_model.model, f"{h}_head").parameters():
            p.requires_grad_(True)
    return pm


def param_report(pm):
    tot = sum(p.numel() for p in pm.parameters())
    tr = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    n_lora = sum(1 for n, _ in pm.named_modules() if n.endswith(".lora_A"))
    by = {}
    for n, p in pm.named_parameters():
        if p.requires_grad:
            k = "lora" if "lora_" in n else n.split(".")[3] if n.startswith("base_model.model.") else n.split(".")[0]
            by[k] = by.get(k, 0) + p.numel()
    return {"params_total": tot, "params_trainable": tr, "trainable_frac": tr / tot, "n_lora_modules": n_lora,
            "trainable_by_group": by}


def export_full_state_dict(pm, path=None):
    """Full VGGT-1B state dict (all heads, as in the release) with LoRA merged into the aggregator
    weights and any trained head weights copied in; adapters of `pm` are left intact. This is what
    the MapAnything VGGT wrapper loads with `load_custom_ckpt` (strict=True) in the eval harness."""
    import copy
    from safetensors.torch import load_file
    sd = load_file(vggt_snapshot())
    m = copy.deepcopy(pm).merge_and_unload()
    upd = {k: v.detach().float().cpu() for k, v in m.state_dict().items()}
    assert set(upd) <= set(sd), sorted(set(upd) - set(sd))[:5]
    sd.update({k: v.to(sd[k].dtype) for k, v in upd.items()})
    if path:
        torch.save(sd, path)
    return sd


# ----------------------------------------------------------------------------- data -> batch

def load_seq(seq_dir, depth_key="depth"):
    """A stimulus directory (00.png.., gt_depth.npz, meta.json with K and cams R_cw/t_cw, OpenCV
    camera-from-world) -> numpy dict in VGGT's per-sequence training format."""
    import cv2
    meta = json.load(open(os.path.join(seq_dir, "meta.json")))
    files = sorted(glob.glob(os.path.join(seq_dir, "[0-9][0-9].png")))
    imgs = np.stack([cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files]).astype(np.float32) / 255.0
    dep = np.load(os.path.join(seq_dir, "gt_depth.npz"))[depth_key].astype(np.float32)
    S, H, W = dep.shape
    Ks = np.asarray(meta["K_per_frame"], np.float32) if "K_per_frame" in meta else np.repeat(np.asarray(meta["K"], np.float32)[None], S, 0)
    ext = np.stack([np.c_[np.asarray(c["R_cw"]), np.asarray(c["t_cw"])] for c in meta["cams"]]).astype(np.float32)
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    rays = np.stack([np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1) for K in Ks])
    cam_pts = rays * dep[..., None]                                                     # [S,H,W,3]
    R, t = ext[:, :3, :3], ext[:, :3, 3]
    world = np.einsum("sij,shwj->shwi", np.transpose(R, (0, 2, 1)), cam_pts - t[:, None, None, :])
    mask = np.isfinite(dep) & (dep > 0)
    return {"images": imgs.transpose(0, 3, 1, 2), "depths": dep, "extrinsics": ext,
            "intrinsics": Ks, "cam_points": cam_pts, "world_points": world,
            "point_masks": mask}


def collate(seqs, device="cuda"):
    """List of load_seq dicts (same S, H, W) -> normalised batch on `device` (normalisation on CPU,
    as the official function requires)."""
    b = {k: torch.from_numpy(np.stack([s[k] for s in seqs])) for k in seqs[0]}
    b["point_masks"] = b["point_masks"].bool()
    e, cp, wp, d = normalize_camera_extrinsics_and_points_batch(
        extrinsics=b["extrinsics"], cam_points=b["cam_points"], world_points=b["world_points"],
        depths=b["depths"], point_masks=b["point_masks"])
    b.update(extrinsics=e, cam_points=cp, world_points=wp, depths=d)
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


def geometry_loss(pred, batch, use_point=False):
    """Official VGGT objective (camera*5 + depth [+ point]) and its parts, averaged over the batch."""
    out = {}
    cam = compute_camera_loss(pred, batch, **CAMERA_CFG)
    dep = compute_depth_loss(pred, batch, **DEPTH_CFG)
    total = cam["loss_camera"] * CAMERA_CFG["weight"] + (dep["loss_conf_depth"] + dep["loss_reg_depth"] + dep["loss_grad_depth"]) * DEPTH_CFG["weight"]
    out.update(cam); out.update(dep)
    if use_point and "world_points" in pred:
        pt = compute_point_loss(pred, batch, **POINT_CFG)
        total = total + (pt["loss_conf_point"] + pt["loss_reg_point"] + pt["loss_grad_point"]) * POINT_CFG["weight"]
        out.update(pt)
    out["objective"] = total
    return out
