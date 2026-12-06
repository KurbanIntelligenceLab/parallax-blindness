"""Per-frame photometric jitter for twin training (shortcut fix, advisor decision D / D7).

The shortcut audit found that non-geometric per-frame statistics (sharpness, colour histogram, gain
relative to frame 0) separate scene from print twins. Training applies, to EVERY frame of EVERY
sequence (scene, print and replay alike, so the distribution is the same for both classes), an
independent random:
  gain   g ~ exp(U(-0.2, 0.2))           (exposure)
  gamma  c ~ exp(U(-0.2, 0.2))           (tone curve)
  blur / sharpen: with p = 0.5 a Gaussian blur, sigma ~ U(0.3, 1.2) px; otherwise an unsharp mask,
                  amount ~ U(0, 0.8), sigma = 1 px
so that such per-frame statistics carry no class information. Geometry is untouched.
"""
import numpy as np
import cv2


def jitter_frame(img, rng):
    """img: float32 HxWx3 in [0, 1] -> jittered copy."""
    x = np.clip(img, 0, 1) ** np.exp(rng.uniform(-0.2, 0.2)) * np.exp(rng.uniform(-0.2, 0.2))
    if rng.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
    else:
        b = cv2.GaussianBlur(x, (0, 0), 1.0)
        x = x + rng.uniform(0, 0.8) * (x - b)
    return np.clip(x, 0, 1).astype(np.float32)


NOISE_JPEG = False   # correlated-noise fix (advisor 07:53): fresh per-frame noise + JPEG re-encode, all sequences


def noise_jpeg_frame(img, rng):
    """Fresh Gaussian noise (sigma ~ U(2, 6)/255) and a JPEG re-encode (quality ~ U(60, 95)) of one frame, so the
    source frame's own noise / JPEG pattern no longer repeats across the warped print frames."""
    x = np.clip(img + rng.normal(0, rng.uniform(2, 6) / 255, img.shape).astype(np.float32), 0, 1)
    ok, buf = cv2.imencode(".jpg", (x[..., ::-1] * 255).round().astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(60, 95))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255


def jitter_seq_chw(images, rng):
    """images: float32 [S,3,H,W] in [0, 1] (vggt_lora.load_seq layout) -> jittered copy."""
    out = []
    for f in images:
        x = jitter_frame(f.transpose(1, 2, 0), rng)
        if NOISE_JPEG:
            x = noise_jpeg_frame(x, rng)
        out.append(x.transpose(2, 0, 1))
    return np.stack(out)


def jitter_seq_bgr_uint8(frames, rng):
    """frames: list of uint8 HxWx3 (cv2) -> jittered uint8 list (for the audits; same transform as training)."""
    out = []
    for f in frames:
        x = jitter_frame(f.astype(np.float32) / 255, rng)
        if NOISE_JPEG:
            x = noise_jpeg_frame(x, rng)
        out.append(np.clip(np.round(x * 255), 0, 255).astype(np.uint8))
    return out


def eval_denoise_renoise(frame_bgr, rng, sigma=2 / 255, h=2):
    """Eval-side fix for both classes alike: mild denoise (non-local means, strength h; h = 0: none) + fresh noise sigma.
    Locked 21 Oct (advisor): h = 2, sigma = 2/255 (sweep in ops/reports/G2_ood_processing_check.md); f1_ood_rn and the
    first val_traj_rn were made with the earlier h = 3."""
    d = (cv2.fastNlMeansDenoisingColored(frame_bgr, None, h, h, 5, 15) if h > 0 else frame_bgr).astype(np.float32) / 255
    return np.clip(np.round((d + rng.normal(0, sigma, d.shape)) * 255), 0, 255).astype(np.uint8)
