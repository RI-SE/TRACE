# training/train_single.py
import os
import math
import time
import yaml
import torch

from torch.utils.data import DataLoader
from torch import optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import GradScaler, autocast

from training.dataset_single import OpenLabelSingleDataset
from training.lstmvae_single import LSTMVAE_Single


# ----------------------- utilities -----------------------
def as_float(x): return float(x)
def as_int(x): return int(float(x))

def loss_fn(recon, x, mu, logvar, beta=1e-3):
    """
    Weighted MSE for residual features to balance scales:
      Columns: [d_norm, d_dot_norm, psi_norm, psi_dot_norm]
    """
    # recon, x: (B,T,4)
    w = torch.tensor([1.0, 0.5, 2.0, 1.0], device=x.device, dtype=x.dtype)  # shape (4,)
    diff = (recon - x) * w  # broadcast on last dim
    recon_loss = (diff ** 2).mean()

    kl = -0.5 * torch.mean(1 + logvar - mu**2 - torch.exp(logvar))
    return recon_loss + beta * kl, recon_loss, kl

def cosine_anneal_beta(step, warm_steps, beta_target):
    if step >= warm_steps:
        return beta_target
    return beta_target * 0.5 * (1 - math.cos(math.pi * step / max(1, warm_steps)))

def set_seed(seed: int = 42):
    try:
        import random, numpy as np
        random.seed(seed)
        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------- dataloader collate -----------------------
def collate_fn_single(batch):
    """
    batch: list of tuples (window, path_id, scalers)
      - window: (T,4) float32
      - path_id: int
      - scalers: dict (unused in training; kept for possible debugging)
    Returns:
      x: (B,T,4) float32 tensor
      p: (B,) long tensor
    """
    import numpy as np
    import torch

    windows, pids = [], []
    for window, pid, _scalers in batch:
        windows.append(window)      # (T,4)
        pids.append(pid)

    x = torch.tensor(np.stack(windows, axis=0), dtype=torch.float32)  # (B,T,4)
    p = torch.tensor(pids, dtype=torch.long)                          # (B,)
    return x, p


# ----------------------- training -----------------------
def train(config):
    # ---- Parse config -------------------------------------------------------
    set_seed(as_int(config.get("seed", 42)))

    # Data
    window       = as_int(config["data"].get("window_size", 40))
    stride       = as_int(config["data"].get("stride", 5))
    paths_list   = config["data"]["paths"]
    pathlib_json = config["data"].get("paths_library_json", "cleaned/paths_library.json")
    lane_hw_px   = as_float(config["data"].get("lane_half_width_px", 40.0))

    # Model / Train
    latent_dim   = as_int(config["model"].get("latent_dim", 16))
    hidden_dim   = as_int(config["model"].get("hidden_dim", 128))
    emb_dim      = as_int(config["model"].get("emb_dim", 8))

    lr           = as_float(config["train"].get("lr", 4e-4))
    beta_tgt     = as_float(config["train"].get("beta", 5e-2))  # higher beta for residuals
    batch        = as_int(config["train"].get("batch", 32))
    epochs       = as_int(config["train"].get("epochs", 60))
    weight_decay = as_float(config["train"].get("weight_decay", 1e-2))
    grad_clip    = as_float(config["train"].get("grad_clip", 1.0))
    acc_steps    = as_int(config["train"].get("grad_accum_steps", 1))
    num_workers  = as_int(config["train"].get("num_workers", 4))

    # ---- Dataset (residual + path embedding; cached cleaned JSON/paths) ----
    dataset = OpenLabelSingleDataset(
        paths_list,
        window_size=window,
        stride=stride,
        paths_library_json=pathlib_json,
        lane_half_width_px=lane_hw_px
    )

    if len(dataset) == 0:
        raise RuntimeError("Dataset produced 0 windows. Check cleaner thresholds or input files.")

    loader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        drop_last=True,
        collate_fn=collate_fn_single
    )

    num_paths = dataset.num_paths

    print("\n=== Single-VAE (Residual+Path Embedding) ===")
    print(f"Train windows         : {len(dataset)}")
    print(f"Window/Stride         : {window} / {stride}")
    print(f"Num paths discovered  : {num_paths}")
    print(f"latent_dim / hidden   : {latent_dim} / {hidden_dim}")
    print(f"path emb dim          : {emb_dim}")
    print(f"batch / epochs        : {batch} / {epochs}")
    print("================================================\n")

    # ---- Model / Optim / Sched ---------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = LSTMVAE_Single(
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
    ema = None
    ema_alpha = 0.10
    global_step = 0

    # ---- Training loop ------------------------------------------------------
    print(f"Training device: {device}; workers: {num_workers}; batches/epoch: {len(loader)}", flush=True)
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for it, (x, p) in enumerate(loader):
            x = x.to(device, non_blocking=True)     # (B,T,4)
            p = p.to(device, non_blocking=True)     # (B,)

            with autocast('cuda', enabled=(device == 'cuda')):
                beta_now = cosine_anneal_beta(global_step, beta_warm_steps, beta_tgt)
                recon, mu, logvar = model(x, p)     # model expects (x, path_id)
                loss, l_rec, l_kl = loss_fn(recon, x, mu, logvar, beta=beta_now)
                loss = loss / acc_steps

            scaler.scale(loss).backward()

            if ((it + 1) % acc_steps) == 0:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            with torch.no_grad():
                total_now = (l_rec + l_kl * beta_now).item()
                ema = total_now if ema is None else (1 - ema_alpha) * ema + ema_alpha * total_now
                per_feat_mse = ((recon - x) ** 2).mean(dim=(0,1))  # shape (4,)
                # Per-batch console output caused major QProcess/GUI overhead.
                # Report the last batch once per epoch instead.                

        print("per-feature MSE (last batch):", per_feat_mse.tolist())
        print(
            f"Epoch {epoch:03d} | elapsed_s={time.perf_counter()-epoch_start:.1f} | "
            f"loss={ema:.4f} | rec={l_rec.item():.4f} | kl={l_kl.item():.4f} | "
            f"beta={beta_now:.6f} | lr={optimizer.param_groups[0]['lr']:.6e}"
        )

        ckpt = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "num_paths": num_paths,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "emb_dim": emb_dim,
            "config": config,
            "paths_library_json": pathlib_json,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        torch.save(ckpt, f"models/lstmvae_single_epoch{epoch}.pth")

    print("\nTraining finished.\n")


if __name__ == "__main__":
    cfg = yaml.safe_load(open("model/config_single.yaml"))
    train(cfg)