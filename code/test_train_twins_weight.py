"""R2b unit test: --scene_weight leaves the r2_mix twin loss bit-identical at 1.0 and doubles only the scene members at 2.0.
Runs without vggt_lora / GPU (the loss assembly line of train_twins.main is mirrored on random tensors)."""
import sys, types, random
stub = types.ModuleType("vggt_lora")
for n in ("build_vggt", "add_lora", "param_report", "load_seq", "collate", "geometry_loss", "export_full_state_dict"):
    setattr(stub, n, None)
sys.modules["vggt_lora"] = stub
import torch
import train_twins as T

assert [T.twin_member_weight(i, 4, 2.0) for i in range(8)] == [2.0] * 4 + [1.0] * 4
assert [T.twin_member_weight(i, 4, 1.0) for i in range(8)] == [1.0] * 8
torch.manual_seed(0)
for trial in range(200):
    P = random.choice([1, 2, 4]); lam = random.choice([0.5, 1.0])
    g = torch.rand(2 * P, dtype=torch.float32); g[random.randrange(2 * P)] = 1.0; g[random.randrange(2 * P)] = 0.0
    lg = [torch.rand((), requires_grad=True) for _ in range(2 * P)]; ld = [torch.rand((), requires_grad=True) for _ in range(2 * P)]
    old, new1, new2 = 0.0, 0.0, 0.0
    for i in range(2 * P):
        old = old + g[i] * lg[i] + lam * (1 - g[i]) * ld[i]                                   # the line before R2b
        w = T.twin_member_weight(i, P, 1.0); new1 = new1 + w * (g[i] * lg[i]) + w * (lam * (1 - g[i]) * ld[i])
        w = T.twin_member_weight(i, P, 2.0); new2 = new2 + w * (g[i] * lg[i]) + w * (lam * (1 - g[i]) * ld[i])
    assert torch.equal(old, new1), (old.item(), new1.item())                                   # bit-identical at w = 1
    ref2 = sum((2.0 if i < P else 1.0) * (g[i] * lg[i] + lam * (1 - g[i]) * ld[i]) for i in range(2 * P))
    assert abs(new2.item() - ref2.item()) < 1e-5
    g_old = torch.autograd.grad(old, lg + ld, retain_graph=True); g_new = torch.autograd.grad(new1, lg + ld, retain_graph=True)
    assert all(torch.equal(a, b) for a, b in zip(g_old, g_new))                                # identical gradients at w = 1
    g2 = torch.autograd.grad(new2, lg, retain_graph=True)
    assert all(abs(float(g2[i]) - (2.0 if i < P else 1.0) * float(g[i])) < 1e-6 for i in range(2 * P))
print("test_train_twins_weight OK (200 random trials)")
