# Per-channel check of the frozen VAE latents (no transformer, no training).
#
# For each of the 16 latent channels, over real training images:
#   var_mu      variance of the posterior mean across images/positions   (the "signal")
#   mean_var    mean posterior variance sigma^2                          (the sampling "noise")
#   signal_frac var_mu / (var_mu + mean_var)    ~0 -> the sampled target is almost pure noise
#   kl          mean KL(q || N(0,1)) per image for this channel (nats)
#   mse_zero    pixel MSE increase when this channel of the mean latent is set to 0
#   target_std  std of the sampled latent (what training regresses; compare with the debug CSV)
# plus pixel MSE of decode(mean) vs decode(sample) against the input.
#
# Run from the LVSM/ folder, same arguments as training (no torchrun needed), e.g.
#   python scripts/vae_channel_check.py --config configs/LVSM/LVSM_scene_decode_only_ae.yaml \
#       training.batch_size_per_gpu=2 training.num_workers=2 check_batches=40 check_out=vae_channel_check.csv
import importlib, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from training_utils import init_config  # noqa: E402

config = init_config()
n_batches = int(config.get("check_batches", 40))
out_csv = config.get("check_out", "vae_channel_check.csv")
dev = "cuda" if torch.cuda.is_available() else "cpu"

cfg = config.model.first_stage_config
module_path, class_name = cfg.target.rsplit(".", 1)
vae = getattr(importlib.import_module(module_path), class_name)(
    embed_dim=cfg.embed_dim, ddconfig=cfg.ddconfig, lossconfig=cfg.lossconfig)
ck = cfg.params.get("ckpt_path", None)
if ck:
    vae.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
vae = vae.to(dev).eval()

dataset_name = config.training.get("dataset_name", "data.dataset.Dataset")
module, cname = dataset_name.rsplit(".", 1)
dataset = importlib.import_module(module).__dict__[cname](config)
loader = torch.utils.data.DataLoader(
    dataset, batch_size=config.training.batch_size_per_gpu, shuffle=True,
    num_workers=config.training.num_workers, drop_last=True)

C = cfg.embed_dim
s_mu = torch.zeros(C, dtype=torch.float64); s_mu2 = torch.zeros(C, dtype=torch.float64)
s_var = torch.zeros(C, dtype=torch.float64); s_z = torch.zeros(C, dtype=torch.float64)
s_z2 = torch.zeros(C, dtype=torch.float64); s_kl = torch.zeros(C, dtype=torch.float64)
n_pos = 0; n_img = 0
dmse = torch.zeros(C, dtype=torch.float64); dmse_base = 0.0; n_dec = 0
mse_mean = 0.0; mse_sample = 0.0

with torch.no_grad():
    for bi, data in enumerate(loader):
        if bi >= n_batches:
            break
        img = data["image"].to(dev).float()          # [b, v, 3, H, W]
        x = img.flatten(0, 1)
        if bi == 0:
            print(f"image range {x.min().item():.3f} .. {x.max().item():.3f} (expecting [-1,1] like training; rescaling if [0,1])")
        if x.min() >= 0:
            x = x * 2 - 1
        post = vae.encode(x)
        mu, var = post.mean.double(), post.var.double()
        z = post.sample().double()
        s_mu += mu.sum((0, 2, 3)).cpu(); s_mu2 += (mu ** 2).sum((0, 2, 3)).cpu()
        s_var += var.sum((0, 2, 3)).cpu(); s_z += z.sum((0, 2, 3)).cpu(); s_z2 += (z ** 2).sum((0, 2, 3)).cpu()
        s_kl += (0.5 * (mu ** 2 + var - 1 - post.logvar.double())).sum((0, 2, 3)).cpu()
        n_pos += mu.shape[0] * mu.shape[2] * mu.shape[3]; n_img += mu.shape[0]
        # channel ablations on a few images (decoder cost)
        xs, ms = x[:4], post.mean[:4]
        rec = vae.decode(ms)
        base = ((rec - xs) ** 2).mean().item() / 4          # to [0,1]-scale MSE: /4
        dmse_base += base; n_dec += 1
        mse_mean += base
        mse_sample += ((vae.decode(post.sample()[:4]) - xs) ** 2).mean().item() / 4
        for c in range(C):
            m2 = ms.clone(); m2[:, c] = 0
            dmse[c] += ((vae.decode(m2) - xs) ** 2).mean().item() / 4 - base

mu_m = s_mu / n_pos
var_mu = s_mu2 / n_pos - mu_m ** 2
mean_var = s_var / n_pos
z_m = s_z / n_pos
z_std = (s_z2 / n_pos - z_m ** 2).sqrt()
rows = []
print(f"\n{n_img} images, {n_pos} positions per channel; pixel MSE ([0,1] scale) decode(mean)={mse_mean / n_dec:.5f}  decode(sample)={mse_sample / n_dec:.5f}\n")
print("ch  var_mu  mean_var  signal_frac  kl/img  z_std  mse_zero_delta")
for c in range(C):
    sf = (var_mu[c] / (var_mu[c] + mean_var[c])).item()
    r = dict(ch=c, var_mu=var_mu[c].item(), mean_var=mean_var[c].item(), signal_frac=sf,
             kl_per_image=(s_kl[c] / n_img).item(), z_std=z_std[c].item(), mse_zero_delta=(dmse[c] / n_dec).item())
    rows.append(r)
    print(f"{c:2d}  {r['var_mu']:.4f}  {r['mean_var']:.4f}    {sf:.3f}      {r['kl_per_image']:.1f}  {r['z_std']:.3f}  {r['mse_zero_delta']:.5f}")
import csv
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\nwrote {out_csv}")
