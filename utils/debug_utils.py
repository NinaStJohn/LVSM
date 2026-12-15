# Copyright (c) 2025 Nina St John. Debug utilities for LVSM project.

import csv
import os
import torch
from einops import rearrange
from PIL import Image
import numpy as np

try:
    from utils.dist_utils import print_rank0, is_rank0
except ImportError:
    # Fallback if dist_utils isn't available / different name in this repo
    def is_rank0():
        return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0

    def print_rank0(*args, **kwargs):
        if is_rank0():
            print(*args, **kwargs)


def _to_uint8_image(tensor_01):
    """
    tensor_01: [c, h, w] or [h, w, c], values in [0,1], torch or numpy.
    Returns HWC uint8 numpy array ready for PIL.
    """
    if isinstance(tensor_01, torch.Tensor):
        arr = tensor_01.detach().float().cpu().numpy()
    else:
        arr = tensor_01

    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC

    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0).astype(np.uint8)

    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    return arr


def log_tensor_stats(tensor, name, log_path=None, step=None):
    """
    Lightweight, text-only stats logger. No image I/O -- safe for high-frequency
    call sites (e.g. every step) where saving PNGs would be too slow.

    Args:
        tensor: any shape torch.Tensor
        name: str, identifies the call site (e.g. "post_vae_encode_input")
        log_path: optional path to append a text log line to, in addition to stdout
        step: optional training step, prepended to the log line
    """
    if not is_rank0():
        return

    t = tensor.detach()
    step_str = f"step={step} " if step is not None else ""
    line = (
        f"{step_str}[{name}] shape={tuple(t.shape)} dtype={t.dtype} "
        f"min={t.min().item():.4f} max={t.max().item():.4f} "
        f"mean={t.mean().item():.4f} std={t.std().item():.4f}"
    )

    print_rank0(line)

    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")
        _append_csv_row(
            log_path,
            dict(
                step=step, name=name, shape="x".join(map(str, t.shape)),
                dtype=str(t.dtype).replace("torch.", ""),
                min=f"{t.min().item():.4f}", max=f"{t.max().item():.4f}",
                mean=f"{t.mean().item():.4f}", std=f"{t.std().item():.4f}",
            ),
        )


CSV_FIELDS = ["step", "name", "shape", "dtype", "min", "max", "mean", "std", "mse"]


def _append_csv_row(log_path, row):
    """Append one row to debug_log.csv next to the .txt log (header written once)."""
    csv_path = os.path.splitext(log_path)[0] + ".csv"
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval="")
        if new:
            w.writeheader()
        w.writerow(row)


@torch.no_grad()
def log_scalar_metrics(pred_latent, target_latent, pred_img01, target_img01, out_dir, step=None,
                       is_input_copy=None, loss_dict=None, token_px=8):
    """
    Cheap per-step scalars, one wide CSV row per call -> <out_dir>/debug_scalars.csv.
    Everything is computed on-GPU and pulled to CPU with a single sync.

    Args:
        pred_latent / target_latent: [b, v, c, h, w] transformer output / VAE-encoded target
        pred_img01 / target_img01: [b, v, 3, H, W] decoded prediction / target, in [0, 1]
        is_input_copy: optional bool [b, v]; True where a target view is also an input view
        loss_dict: optional {name: scalar} of the loss terms for this batch
        token_px: output-token size in pixels (4 * target patch size), for seam metrics

    The first 11 + 2*C columns keep their original order; new columns are appended.
    """
    if not is_rank0():
        return
    os.makedirs(out_dir, exist_ok=True)
    F = torch.nn.functional

    p, t = pred_latent.detach().float(), target_latent.detach().float()
    pi, ti = pred_img01.detach().float(), target_img01.detach().float()
    b, v, c, h, w = p.shape
    n = b * v

    # per-channel std over (b, v, h, w)
    ch_p = p.std(dim=(0, 1, 3, 4))
    ch_t = t.std(dim=(0, 1, 3, 4))
    mse_img = ((pi - ti) ** 2).mean()

    scalars = torch.stack([
        p.std(), t.std(), p.std() / t.std().clamp_min(1e-8),
        ((p - t) ** 2).mean(),
        (t ** 2).mean(),  # baseline: MSE of predicting all-zeros
        F.cosine_similarity(p.flatten(1), t.flatten(1), dim=1).mean(),
        10.0 * torch.log10(1.0 / mse_img.clamp_min(1e-10)),  # decoded PSNR
        (~torch.isfinite(p)).float().mean(),
        (~torch.isfinite(pi)).float().mean(),
        ((pi < 0) | (pi > 1)).float().mean(),  # out-of-range fraction
        ti.mean(),
    ]).tolist()
    ch_vals = torch.cat([ch_p, ch_t]).tolist()

    cols = ["pred_std", "target_std", "std_ratio", "latent_mse", "latent_mse_zero_baseline",
            "latent_cosine", "decoded_psnr", "pred_latent_nonfinite_frac",
            "render_nonfinite_frac", "render_out_of_range_frac", "target_img_mean"]
    cols += [f"pred_std_ch{i}" for i in range(c)] + [f"target_std_ch{i}" for i in range(c)]
    vals = scalars + ch_vals

    # ---- appended metrics -------------------------------------------------
    named = {}
    named["pred_mean"] = p.mean()
    named["target_mean"] = t.mean()
    named["latent_mse_over_baseline"] = ((p - t) ** 2).mean() / (t ** 2).mean().clamp_min(1e-12)
    # best single rescale of the prediction: cos * sqrt(T/P) (1.0 = scale already optimal)
    named["best_rescale_gain"] = scalars[5] * (t.pow(2).mean() / p.pow(2).mean().clamp_min(1e-12)).sqrt()
    # collapse detector: how much do predictions differ between samples (per position, avg)?
    named["pred_cross_sample_std"] = p.reshape(n, c, h, w).std(dim=0).mean()
    named["target_cross_sample_std"] = t.reshape(n, c, h, w).std(dim=0).mean()
    # image-space
    pic = pi.clamp(0, 1)
    named["decoded_psnr_clamped"] = 10.0 * torch.log10(1.0 / ((pic - ti) ** 2).mean().clamp_min(1e-10))
    named["pred_img_mean"] = pic.mean()
    named["pred_img_std"] = pic.std()
    named["target_img_std"] = ti.std()
    # sharpness (mean |horizontal diff|) and seam ratio at token boundaries
    W = pi.shape[-1]
    if W > token_px >= 2:
        bmask = ((torch.arange(W - 1, device=pi.device) + 1) % token_px) == 0
        for tag, img in (("pred", pic), ("target", ti)):
            dx = (img[..., 1:] - img[..., :-1]).abs()
            named[f"{tag}_sharp"] = dx.mean()
            named[f"{tag}_seam_ratio"] = dx[..., bmask].mean() / dx[..., ~bmask].mean().clamp_min(1e-8)
    # per-channel cosine and MSE of the latent
    pf = p.permute(2, 0, 1, 3, 4).reshape(c, -1)
    tf = t.permute(2, 0, 1, 3, 4).reshape(c, -1)
    ch_cos = F.cosine_similarity(pf, tf, dim=1)
    ch_mse = ((pf - tf) ** 2).mean(dim=1)
    ch_tmean = tf.mean(dim=1)
    # input copies vs genuinely new views
    ps_mse = ((p - t) ** 2).reshape(n, -1).mean(1)
    ps_psnr = 10.0 * torch.log10(1.0 / ((pic - ti) ** 2).reshape(n, -1).mean(1).clamp_min(1e-10))
    nan = torch.tensor(float("nan"), device=p.device)
    if is_input_copy is None:  # keep the column set stable
        for k in ("n_input_copy", "latent_mse_copy", "decoded_psnr_copy", "latent_mse_new", "decoded_psnr_new"):
            named[k] = nan
    else:
        m = is_input_copy.reshape(-1).to(p.device).bool()
        named["n_input_copy"] = m.float().sum()
        for tag, mk in (("copy", m), ("new", ~m)):
            named[f"latent_mse_{tag}"] = ps_mse[mk].mean() if mk.any() else nan
            named[f"decoded_psnr_{tag}"] = ps_psnr[mk].mean() if mk.any() else nan
    # loss terms
    if loss_dict:
        for k, x in loss_dict.items():
            named[f"loss_{k}"] = x.detach().float() if torch.is_tensor(x) else torch.tensor(float(x), device=p.device)

    names = list(named.keys())
    vals += torch.stack([x.reshape(()) for x in named.values()]).tolist()
    cols += names
    cols += [f"cos_ch{i}" for i in range(c)] + [f"mse_ch{i}" for i in range(c)] + [f"target_mean_ch{i}" for i in range(c)]
    vals += torch.cat([ch_cos, ch_mse, ch_tmean]).tolist()

    path = os.path.join(out_dir, "debug_scalars.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["step"] + cols)
        wr.writerow([step] + [f"{x:.6g}" for x in vals])


def dump_tensor_state(
    tensor,
    name,
    out_dir,
    step=None,
    is_latent=False,
    vae=None,
    max_items=4,
    already_01=False,
    save_png=True,
):
    """
    Full debug dump: logs stats (via log_tensor_stats) AND saves a PNG visualization.
    Rank-0 only.

    Args:
        tensor: expected shape [b, v, c, h, w] or [n, c, h, w] (batch-of-views flattened is fine too).
            If is_latent=True, c should be the VAE latent channel count (e.g. 16).
            If is_latent=False, assumed already in [-1, 1] pixel range (LVSM convention)
            unless already_01=True is passed via a pre-rescaled tensor.
        name: str tag for filenames/log lines, e.g. "02_target_latent_encoded"
        out_dir: directory to write PNGs and the debug log into
        step: optional training step, used in filename and log line
        is_latent: if True, tensor is decoded through `vae` before visualization
        vae: required if is_latent=True; the frozen first_stage_model (AutoencoderKL)
        max_items: cap on how many images (flattened over batch*view) to save per call,
            to avoid flooding disk on large batches
        save_png: if False only the stats line is logged (no VAE decode, no PNG)
    """
    if not is_rank0():
        return

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "debug_log.txt")

    log_tensor_stats(tensor, name, log_path=log_path, step=step)
    if not save_png:
        return

    t = tensor.detach()

    # Flatten any leading batch/view dims down to [n, c, h, w]
    if t.dim() == 5:
        b, v, c, h, w = t.shape
        t = t.reshape(b * v, c, h, w)
    elif t.dim() != 4:
        print_rank0(f"[{name}] dump_tensor_state: unsupported ndim={t.dim()}, skipping image save")
        return

    n = min(t.shape[0], max_items)
    t = t[:n]

    if is_latent:
        if vae is None:
            print_rank0(f"[{name}] dump_tensor_state: is_latent=True but no vae provided, skipping image save")
            return
        with torch.no_grad():
            decoded = vae.decode(t)
        # log post-decode stats too, since this is where scale mismatches usually show up
        log_tensor_stats(decoded, f"{name}_decoded", log_path=log_path, step=step)
        pixel_01 = decoded * 0.5 + 0.5
    elif already_01:
        pixel_01 = t # No rescale, already [0,1]
    else:
        # assume already pixel-space in [-1, 1] (LVSM convention)
        pixel_01 = t * 0.5 + 0.5

    pixel_01 = pixel_01.clamp(0.0, 1.0)

    # tile the n items horizontally into one strip image
    strip = rearrange(pixel_01, "n c h w -> h (n w) c")
    img = _to_uint8_image(strip)

    step_str = f"step{step}_" if step is not None else ""
    filename = f"{step_str}{name}.png"
    Image.fromarray(img).save(os.path.join(out_dir, filename))


@torch.no_grad()
def vae_roundtrip_test(vae, image_batch, out_dir, step=None, max_items=4):
    """
    Standalone isolation test: encode -> decode through the frozen VAE only,
    no transformer involved. Use this to determine whether cast/warp artifacts
    originate in the VAE itself vs. downstream in the LVSM transformer pipeline.

    Args:
        vae: frozen first_stage_model (AutoencoderKL)
        image_batch: [b, v, c, h, w] or [n, c, h, w], values in [-1, 1]
            (pass input.image_pixel or target.image, pre-VAE-encode)
        out_dir: directory to write results into
        step: optional training step, for filename/log tagging
        max_items: cap on images saved per call
    """
    if not is_rank0():
        return

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "debug_log.txt")

    t = image_batch.detach()
    if t.dim() == 5:
        b, v, c, h, w = t.shape
        t = t.reshape(b * v, c, h, w)

    n = min(t.shape[0], max_items)
    t = t[:n]

    log_tensor_stats(t, "vae_roundtrip_input_raw", log_path=log_path, step=step)

    z = vae.encode(t).sample()
    log_tensor_stats(z, "vae_roundtrip_latent", log_path=log_path, step=step)

    recon = vae.decode(z)
    log_tensor_stats(recon, "vae_roundtrip_decoded_raw", log_path=log_path, step=step)

    input_01 = (t * 0.5 + 0.5).clamp(0.0, 1.0)
    recon_01 = (recon * 0.5 + 0.5).clamp(0.0, 1.0)

    # side-by-side: input strip on top, reconstruction strip on bottom
    input_strip = rearrange(input_01, "n c h w -> h (n w) c")
    recon_strip = rearrange(recon_01, "n c h w -> h (n w) c")
    comparison = torch.cat(
        (torch.from_numpy(np.array(_to_uint8_image(input_strip))),
         torch.from_numpy(np.array(_to_uint8_image(recon_strip)))),
        dim=0,
    ).numpy()

    step_str = f"step{step}_" if step is not None else ""
    Image.fromarray(comparison).save(
        os.path.join(out_dir, f"{step_str}vae_roundtrip_input_vs_recon.png")
    )

    # quick numeric divergence check
    mse = torch.nn.functional.mse_loss(recon_01, input_01).item()
    print_rank0(f"[vae_roundtrip_test] step={step} MSE(input_01, recon_01)={mse:.6f}")
    with open(log_path, "a") as f:
        f.write(f"step={step} [vae_roundtrip_test] MSE(input_01, recon_01)={mse:.6f}\n")
    _append_csv_row(log_path, dict(step=step, name="vae_roundtrip_test", mse=f"{mse:.6f}"))