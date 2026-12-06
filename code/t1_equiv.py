"""D2 equivalence test: the official VGGT trainer step vs our lean training loop on one identical batch
(twins and gate off: our loop's replay term).

Official path: the unmodified methods Trainer._process_batch, Trainer._run_steps_on_batch_chunks and
Trainer._step from training/trainer.py, called on a minimal stand-in object that holds what they
read (the loss instantiated by Hydra from training/config/default.yaml, its amp config, a GradScaler,
an optimizer wrapper; logging is a no-op), with accum_steps = 1 (the original VGGT training used no
gradient accumulation, README). Gradients are read after scaler.unscale_, as the trainer does
before clipping.
Ours: vggt_lora.collate + forward under bf16 autocast + vggt_lora.geometry_loss outside autocast,
exactly as train_twins.py.
Both start from the same weights: VGGT-1B + LoRA r16 with the LoRA B matrices set to small random
values, so that every adapter tensor receives a gradient. Every path runs twice; the repeat gives the
floor set by non-deterministic GPU kernels. Also reported: the per-sample average (our twin path with
g = 1) against the batch loss, and the config default accum_steps = 2 against 1.
"""
import argparse, collections, contextlib, json, os, types
import numpy as np
import torch
from vggt_lora import build_vggt, add_lora, load_seq, collate, geometry_loss, VGGT_REPO
from omegaconf import OmegaConf
from hydra.utils import instantiate
import trainer as official                                            # training/ is on sys.path (vggt_lora)


class Meter:
    def __init__(self):
        self.vals = []

    def update(self, v, n=1):
        self.vals.append(v)


class Opt:
    """Stand-in for train_utils.optimizer's wrapper: the step code only calls zero_grad / .optimizer."""
    def __init__(self, o):
        self.optimizer = o

    def zero_grad(self, set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)


def compare(ga, gb):
    a = torch.cat([g.flatten() for g in ga]); b = torch.cat([g.flatten() for g in gb])
    per = [float((x - y).norm() / x.norm().clamp(min=1e-30)) for x, y in zip(ga, gb)]
    return {"rel_l2": float((a - b).norm() / a.norm()), "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
            "max_abs": float((a - b).abs().max()), "max_abs_ref": float(a.abs().max()),
            "per_tensor_rel_l2_median": float(np.median(per)), "per_tensor_rel_l2_max": float(np.max(per))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--n_seq", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    seqs = [load_seq(l.strip()) for l in open(a.seq_list) if l.strip()][:a.n_seq]
    pm = add_lora(build_vggt(), r=16).cuda()
    gen = torch.Generator().manual_seed(1)
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            p.data.copy_(torch.randn(p.shape, generator=gen) * 1e-3)
    net = pm.base_model.model
    net.no_sync = contextlib.nullcontext                              # DDP method used by the trainer when accum > 1
    params = [p for p in pm.parameters() if p.requires_grad]
    cfg = OmegaConf.load(os.path.join(VGGT_REPO, "training/config/default.yaml"))
    loss_mod = instantiate(cfg.loss, _recursive_=False)

    def raw_batch():
        b = {k: torch.from_numpy(np.stack([s[k] for s in seqs])) for k in seqs[0]}
        b["point_masks"] = b["point_masks"].bool()
        return b

    def grads():
        return [p.grad.detach().float().clone() for p in params]

    def official_run(accum=1):
        st = types.SimpleNamespace(
            data_conf=OmegaConf.create({"train": {"common_config": {"repeat_batch": False}}}),
            optim_conf=cfg.optim, loss=loss_mod, model=net, steps={"train": 0},
            scaler=torch.cuda.amp.GradScaler(enabled=cfg.optim.amp.enabled),
            optims=[Opt(torch.optim.AdamW(params, lr=0.0))])
        st._update_and_log_scalars = lambda *x, **k: None
        st._log_tb_visuals = lambda *x, **k: None
        st._step = types.MethodType(official.Trainer._step, st)
        batch = official.Trainer._process_batch(st, raw_batch())
        batch = {k: v.cuda() for k, v in batch.items()}
        meters = collections.defaultdict(Meter)
        net.train()
        official.Trainer._run_steps_on_batch_chunks(st, official.chunk_batch_for_accum_steps(batch, accum), "train", meters)
        st.scaler.unscale_(st.optims[0].optimizer)
        return float(sum(meters["Loss/train_loss_objective"].vals)), grads(), batch

    def ours_run(per_sample=False):
        for p in params:
            p.grad = None
        b = collate(seqs, "cuda")
        net.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(images=b["images"])
        if per_sample:
            from train_twins import slice_pred, slice_batch
            L = sum(geometry_loss(slice_pred(pred, i), slice_batch(b, i))["objective"] for i in range(len(seqs))) / len(seqs)
        else:
            L = geometry_loss(pred, b)["objective"]
        L.backward()
        return float(L), grads(), b

    lo1, go1, bo = official_run()
    lo2, go2, _ = official_run()
    lu1, gu1, bu = ours_run()
    lu2, gu2, _ = ours_run()
    lps, gps, _ = ours_run(per_sample=True)
    lacc, gacc, _ = official_run(accum=2)
    rep = {"n_seq": len(seqs), "frames_per_seq": int(seqs[0]["images"].shape[0]), "n_trainable_tensors": len(params),
           "gpu": torch.cuda.get_device_name(0),
           "batch_max_abs_diff": {k: float((bo[k].float() - bu[k].float()).abs().max()) for k in bo if k in bu},
           "loss": {"official_1": lo1, "official_2": lo2, "ours_1": lu1, "ours_2": lu2, "ours_per_sample_g1": lps, "official_accum2": lacc},
           "grad_official_vs_official": compare(go1, go2), "grad_ours_vs_ours": compare(gu1, gu2),
           "grad_official_vs_ours": compare(go1, gu1),
           "grad_official_vs_ours_per_sample": compare(go1, gps), "grad_official_accum1_vs_accum2": compare(go1, gacc)}
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
