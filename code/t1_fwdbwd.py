"""T1: one-batch forward + backward of VGGT-1B + LoRA with the official losses, plus sanity checks.

For each batch size B (sequences of S frames, 518x518): forward under bf16 autocast (as the
official trainer), official camera + depth loss, backward, AdamW step on the trainable parameters.
Reports peak memory and the median step time over `--steps` steps (first step excluded as warm-up),
and the same with an extra no-grad teacher forward (adapters disabled) as T4's distillation needs.

Checks (all must hold):
  C1 at init (LoRA B = 0) the adapted model equals the base model exactly (adapter on vs off);
  C2 losses are finite and only LoRA (and explicitly unfrozen head) parameters receive gradients;
  C3 after one step the adapted output differs from the base output;
  C4 the merged export reproduces the adapted model's output.
"""
import argparse, json, os, time
import numpy as np
import torch
from vggt_lora import build_vggt, add_lora, param_report, load_seq, collate, geometry_loss, export_full_state_dict


def fwd(net, batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(images=batch["images"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--batch_sizes", default="1,2,4,8")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--train_heads", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    seqs_all = [l.strip() for l in open(a.seq_list) if l.strip()]
    heads = tuple(h for h in a.train_heads.split(",") if h)
    pm = add_lora(build_vggt(), r=a.rank, train_heads=heads).to(dev)
    net = pm.base_model.model
    rep = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rank": a.rank,
           "train_heads": list(heads), **param_report(pm), "lora_modules_example": [n for n, _ in pm.named_modules() if n.endswith(".lora_A")][:4]}
    print(json.dumps({k: v for k, v in rep.items() if k != "lora_modules_example"}, indent=1), flush=True)
    data = [load_seq(s) for s in seqs_all[:max(int(x) for x in a.batch_sizes.split(","))]]
    S = data[0]["images"].shape[0]

    # C1: zero-initialised LoRA => identical output
    net.eval()
    b1 = collate(data[:2], dev)
    with torch.no_grad():
        p_on = fwd(net, b1)
        with pm.disable_adapter():
            p_off = fwd(net, b1)
    rep["C1_init_equal_maxabs_depth"] = float((p_on["depth"] - p_off["depth"]).abs().max())
    rep["C1_init_equal_maxabs_pose"] = float((p_on["pose_enc"] - p_off["pose_enc"]).abs().max())

    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.05)
    rep["runs"] = []
    for B in [int(x) for x in a.batch_sizes.split(",")]:
        for teacher in [False, True]:
            net.train()
            batch = collate(data[:B], dev)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            times, losses = [], None
            try:
                for it in range(a.steps):
                    torch.cuda.synchronize(); t0 = time.time()
                    if teacher:
                        with torch.no_grad(), pm.disable_adapter():
                            tp = fwd(net, batch)
                        del tp
                    pred = fwd(net, batch)
                    L = geometry_loss(pred, batch)
                    opt.zero_grad(set_to_none=True)
                    L["objective"].backward()
                    torch.nn.utils.clip_grad_norm_([p for p in pm.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    torch.cuda.synchronize(); times.append(time.time() - t0)
                    losses = {k: float(v) for k, v in L.items()}
                    del pred, L
                r = {"B_seq": B, "S": S, "imgs": B * S, "teacher_fwd": teacher, "ok": True,
                     "peak_mem_GB": torch.cuda.max_memory_allocated() / 2**30,
                     "peak_reserved_GB": torch.cuda.max_memory_reserved() / 2**30,
                     "step_s_median": float(np.median(times[1:])), "step_s_all": times, "losses_last": losses}
            except torch.cuda.OutOfMemoryError as e:
                r = {"B_seq": B, "S": S, "imgs": B * S, "teacher_fwd": teacher, "ok": False, "error": "OOM"}
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            print(json.dumps({k: v for k, v in r.items() if k != "step_s_all"}), flush=True)
            rep["runs"].append(r)

    # C2: gradients only where intended (checked on the last successful step's .grad fields)
    opt.zero_grad(set_to_none=True)
    net.train()
    L = geometry_loss(fwd(net, b1), b1); L["objective"].backward()
    bad = [n for n, p in pm.named_parameters() if p.grad is not None and not p.requires_grad]
    got = [n for n, p in pm.named_parameters() if p.grad is not None]
    rep["C2_loss_finite"] = bool(all(np.isfinite(float(v)) for v in L.values()))
    rep["C2_n_params_with_grad"] = len(got)
    rep["C2_all_grads_lora_or_heads"] = all(("lora_" in n) or any(f"{h}_head" in n for h in heads) for n in got) and not bad
    opt.zero_grad(set_to_none=True)

    # C3 / C4: after training steps the adapter changes the output; merged export reproduces it
    net.eval()
    with torch.no_grad():
        p_on = fwd(net, b1)
        with pm.disable_adapter():
            p_off = fwd(net, b1)
    rep["C3_after_step_maxabs_depth"] = float((p_on["depth"] - p_off["depth"]).abs().max())
    sd = export_full_state_dict(pm)
    from vggt.models.vggt import VGGT
    m2 = VGGT(enable_point=True, enable_track=True)
    m2.load_state_dict(sd, strict=True)
    m2 = m2.to(dev).eval()
    with torch.no_grad():
        p_m = fwd(m2, b1)
    rel = (p_m["depth"] - p_on["depth"]).abs() / p_on["depth"].abs().clamp(min=1e-6)
    rep["C4_merged_vs_adapter_depth_relerr_median"] = float(rel.median())
    rep["C4_merged_vs_adapter_depth_relerr_p99"] = float(torch.quantile(rel.flatten()[::97].float(), 0.99))
    rep["C4_merged_strict_load"] = True
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k.startswith("C")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
