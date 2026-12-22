# training/train_pair.py
import os
import math
import time
import yaml
import torch
import numpy as np

from torch.utils.data import DataLoader
from torch import optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import GradScaler, autocast

from training.dataset_pair import OpenLabelPairDataset     
from training.lstmvae_pair import LSTMVAE_Pair             

# ------------------ loss & beta schedule ------------------
def loss_fn(recon, x, mu, logvar, beta=1e-3):
    recon_loss = ((recon - x) ** 2).mean()
    kl = -0.5 * torch.mean(1 + logvar - mu**2 - torch.exp(logvar))
    return recon_loss + beta * kl, recon_loss, kl

def cosine_anneal_beta(step, warm_steps, beta_target):
    if step >= warm_steps:
        return beta_target
    return beta_target * 0.5 * (1 - math.cos(math.pi * step / max(1, warm_steps)))

# ------------------ collate for pair ------------------
def collate_pair(batch):
    """
    batch: list of (window(T,12), p1, p2, scalers)
    returns:
       x  : (B,T,12)
       p1 : (B,)
       p2 : (B,)
    """
    windows, p1s, p2s = [], [], []
    for win, p1, p2, _ in batch:
        windows.append(win)
        p1s.append(p1)
        p2s.append(p2)

    x  = torch.tensor(np.stack(windows, axis=0), dtype=torch.float32)
    p1 = torch.tensor(p1s, dtype=torch.long)
    p2 = torch.tensor(p2s, dtype=torch.long)
    return x, p1, p2

# ------------------ train ------------------
def train(config):
    # parse
    lr           = float(config["train"].get("lr", 4e-4))
    beta_target  = float(config["train"].get("beta", 5e-2))  # <<<< stronger KL for residuals
    batch_size   = int(config["train"].get("batch", 32))
    epochs       = int(config["train"].get("epochs", 60))    # a bit longer
    weight_decay = float(config["train"].get("weight_decay", 1e-2))
    grad_clip    = float(config["train"].get("grad_clip", 1.0))
    acc_steps    = int(config["train"].get("grad_accum_steps", 1))
    num_workers  = int(config["train"].get("num_workers", 4))

    window       = int(config["data"].get("window_size", 40))
    stride       = int(config["data"].get("stride", 5))
    openlabel_paths    = config["data"]["paths"]
    paths_library_json = config["data"].get("paths_library_json", "cleaned/paths_library.json")
    lane_half_width_px = float(config["data"].get("lane_half_width_px", 40.0))

    latent_dim   = int(config["model"].get("latent_dim", 16))
    hidden_dim   = int(config["model"].get("hidden_dim", 128))
    emb_dim      = int(config["model"].get("emb_dim", 8))

    # dataset
    dataset = OpenLabelPairDataset(
        openlabel_paths,
        window_size=window,
        stride=stride,
        paths_library_json=paths_library_json,
        lane_half_width_px=lane_half_width_px
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collate_pair
    )

    num_paths = dataset.num_paths
    print("\n=== Pair-VAE (Residual + Dual Path Embedding) ===")
    print(f"Samples: {len(dataset)}  |  Paths: {num_paths}")
    print(f"Window/Stride: {window}/{stride}  |  Latent/Hidden: {latent_dim}/{hidden_dim}  |  Emb: {emb_dim}")
    print(f"LR: {lr}  |  Beta(target): {beta_target} \n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LSTMVAE_Pair(
        num_paths=num_paths,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        emb_dim=emb_dim
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, len(loader) // max(1, acc_steps))
    total_steps     = max(1, epochs * steps_per_epoch)

    scheduler = OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.10,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=100.0
    )

    scaler = GradScaler('cuda', enabled=(device == 'cuda'))
    beta_warm_steps = int(0.30 * total_steps)

    os.makedirs("models", exist_ok=True)
    ema, ema_alpha = None, 0.10
    global_step = 0

    print(f"Training device: {device}; workers: {num_workers}; batches/epoch: {len(loader)}", flush=True)
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for it, (x, p1, p2) in enumerate(loader):
            x  = x.to(device, non_blocking=True)
            p1 = p1.to(device, non_blocking=True)
            p2 = p2.to(device, non_blocking=True)

            with autocast('cuda', enabled=(device == 'cuda')):
                beta_now = cosine_anneal_beta(global_step, beta_warm_steps, beta_target)
                recon, mu, logvar = model(x, p1, p2)
                loss, l_rec, l_kl = loss_fn(recon, x, mu, logvar, beta_now)
                loss = loss / acc_steps

            scaler.scale(loss).backward()

            if ((it + 1) % acc_steps) == 0:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            with torch.no_grad():
                total_now = (l_rec + l_kl * beta_now).item()
                ema = total_now if ema is None else (1 - ema_alpha) * ema + ema_alpha * total_now

        print(f"Epoch {epoch:03d} | elapsed_s={time.perf_counter()-epoch_start:.1f} | loss={ema:.4f} | rec={l_rec.item():.4f} | kl={l_kl.item():.4f} | "
              f"beta={beta_now:.6f} | lr={optimizer.param_groups[0]['lr']:.6e}")

        ckpt = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "num_paths": num_paths,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "emb_dim": emb_dim,
            "config": config,
            "paths_library_json": paths_library_json,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        torch.save(ckpt, f"models/lstmvae_pair_epoch{epoch}.pth")

    print("\nTraining complete.\n")

if __name__ == "__main__":
    cfg = yaml.safe_load(open("model/config_pair.yaml"))
    train(cfg)