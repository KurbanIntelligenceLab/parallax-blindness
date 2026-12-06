"""Check that a model, loaded exactly as run_models.py loads it, carries the trained checkpoint weights.

The pilot was bitten by a benchmark config that silently skipped the trained weights; several loaders here
use load_state_dict(strict=False) or from_pretrained(strict=False). For each model we load it through the
run_models.py code path, load the checkpoint file independently (safetensors / torch.load), match tensors
by key (exact, or the model key that ends with the checkpoint key), and report: matched tensors, checkpoint
tensors with no model counterpart, model tensors not in the checkpoint, and the max |model - ckpt| over the
matched tensors (must be 0). The checkpoint file's sha256 is reported too.
Output: one JSON per model.
"""
import argparse, glob, json, os, sys, time
import torch

R3D = os.environ.get("R3D_ROOT", "<project_root>")
HF = os.path.join(R3D, "hf_cache", "hub")


def hf_file(repo, fname="model.safetensors"):
    f = glob.glob(os.path.join(HF, "models--" + repo.replace("/", "--"), "snapshots", "*", fname))
    assert len(f) == 1, (repo, f)
    return f[0]


def load_like_run_models(name, device="cuda"):
    if name == "mapanything":
        from mapanything.models import MapAnything
        return MapAnything.from_pretrained("facebook/map-anything").to(device).eval()
    if name in ("dust3r", "mast3r", "cut3r"):
        from ext_models import load_ext_model
        return load_ext_model(name, device)
    from mapanything.models import init_model_from_config
    return init_model_from_config(name, device=device).eval()


def ckpt_for(name):
    from ext_models import CKPT
    return {"vggt": hf_file("facebook/VGGT-1B"), "pi3": hf_file("yyfz233/Pi3"), "pi3x": hf_file("yyfz233/Pi3X"),
            "mapanything": hf_file("facebook/map-anything"), "da3": hf_file("depth-anything/DA3-GIANT-1.1"),
            "dust3r": CKPT["dust3r"], "mast3r": CKPT["mast3r"], "cut3r": CKPT["cut3r"]}[name]


def load_ckpt(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["model"] if isinstance(ck, dict) and "model" in ck else ck


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_sha", action="store_true")
    a = ap.parse_args()
    from ext_models import compare_state_dict, sha256
    t0 = time.time()
    model = load_like_run_models(a.model)
    path = ckpt_for(a.model)
    res = {"model": a.model, "ckpt": os.path.realpath(path), "ckpt_bytes": os.path.getsize(path),
           "ckpt_sha256": None if a.no_sha else sha256(path)}
    res.update(compare_state_dict(model.state_dict(), load_ckpt(path)))
    res["ok"] = bool(res["matched"] > 0 and res["ckpt_unmatched"] == 0 and res["shape_mismatch"] == 0 and res["max_abs_diff"] == 0.0)
    res["seconds"] = time.time() - t0
    if "dust3r" in sys.modules:
        res["dust3r_module"] = sys.modules["dust3r"].__file__
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
