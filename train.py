"""
train.py
--------
Full training loop for the MultimodalFusionModel.

Features
--------
- Combined loss: MSE (regression) + CrossEntropy (classification)
- AdamW optimiser + CosineAnnealingLR scheduler
- Early stopping on validation loss
- Best-model checkpoint (checkpoints/best_model.pt)
- tqdm progress bars
- Per-epoch metric logging to logs/train_log.csv
"""

import os
import csv
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import MultimodalFusionModel
from utils.metrics import (
    regression_metrics, classification_metrics, print_metrics,
    plot_training_curves,
)

# ──────────────────────────────────────────────────────
# Loss
# ──────────────────────────────────────────────────────
class CombinedLoss(nn.Module):
    """
    Weighted sum of:
      - MSELoss  on temperature regression output
      - CrossEntropyLoss on weather-type classification output
    """

    def __init__(self, reg_weight: float = 1.0, cls_weight: float = 1.0):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ce  = nn.CrossEntropyLoss()
        self.rw  = reg_weight
        self.cw  = cls_weight

    def forward(self, reg_pred, reg_true, cls_pred, cls_true):
        reg_loss = self.mse(reg_pred, reg_true.float())
        cls_loss = self.ce(cls_pred, cls_true.long())
        total    = self.rw * reg_loss + self.cw * cls_loss
        return total, reg_loss.item(), cls_loss.item()


# ──────────────────────────────────────────────────────
# Early stopping
# ──────────────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience: int = 8, delta: float = 1e-4):
        self.patience   = patience
        self.delta      = delta
        self.best_loss  = float("inf")
        self.counter    = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter   = 0
            return True          # improved → save checkpoint
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False


# ──────────────────────────────────────────────────────
# One epoch
# ──────────────────────────────────────────────────────
def _run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()

    total_loss = 0.0
    all_reg_true, all_reg_pred = [], []
    all_cls_true, all_cls_pred = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    desc = "  Train" if train else "  Val  "

    with ctx:
        pbar = tqdm(loader, desc=desc, leave=False, ncols=100)
        for batch in pbar:
            ts_window, sat_img, hist, reg_tgt, cls_tgt = [b.to(device) for b in batch]

            reg_out, cls_out = model(ts_window, sat_img, hist)
            loss, rl, cl = criterion(reg_out, reg_tgt, cls_out, cls_tgt)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            all_reg_true.extend(reg_tgt.cpu().numpy().flatten().tolist())
            all_reg_pred.extend(reg_out.detach().cpu().numpy().flatten().tolist())
            all_cls_true.extend(cls_tgt.cpu().numpy().tolist())
            all_cls_pred.extend(cls_out.argmax(dim=-1).detach().cpu().numpy().tolist())

            pbar.set_postfix(loss=f"{loss.item():.4f}")

    import numpy as np
    avg_loss = total_loss / max(len(loader), 1)
    reg_m    = regression_metrics(np.array(all_reg_true), np.array(all_reg_pred))
    cls_m    = classification_metrics(np.array(all_cls_true), np.array(all_cls_pred))
    return avg_loss, reg_m, cls_m


# ──────────────────────────────────────────────────────
# Main training function
# ──────────────────────────────────────────────────────
def train(
    train_ds,
    val_ds,
    config: dict,
):
    """
    Train the multimodal fusion model.

    Parameters
    ----------
    train_ds / val_ds : MultimodalDataset instances
    config            : dict with hyperparameters (see main.py)

    Returns
    -------
    model       : trained MultimodalFusionModel
    history     : dict with loss lists
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Train] Device: {device}")

    # ── Data loaders ──────────────────────────────────
    train_loader = DataLoader(
        train_ds,
        batch_size  = config["batch_size"],
        shuffle     = True,
        num_workers = 0,
        pin_memory  = device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = config["batch_size"] * 2,
        shuffle     = False,
        num_workers = 0,
    )

    # ── Model ─────────────────────────────────────────
    model = MultimodalFusionModel(
        sensor_features = config.get("sensor_features", 4),
        hist_features   = config.get("hist_features",   7),
        num_classes     = config.get("num_classes",     3),
        cnn_embed       = config.get("cnn_embed",       128),
        lstm_embed      = config.get("lstm_embed",      128),
        hist_embed      = config.get("hist_embed",      64),
        seq_len         = config.get("seq_len",         24),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Trainable parameters: {total_params:,}")

    # ── Optimiser & scheduler ─────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = config.get("lr", 1e-3),
        weight_decay = config.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max = config.get("epochs", 30),
        eta_min = 1e-5,
    )
    criterion = CombinedLoss(
        reg_weight = config.get("reg_weight", 1.0),
        cls_weight = config.get("cls_weight", 1.0),
    )
    early_stop = EarlyStopping(
        patience = config.get("patience", 8),
    )

    # ── Log file ──────────────────────────────────────
    os.makedirs("logs", exist_ok=True)
    log_path = "logs/train_log.csv"
    log_fields = ["epoch","train_loss","val_loss","rmse","mae","r2","acc","f1","lr"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    # ── Training loop ─────────────────────────────────
    os.makedirs("checkpoints", exist_ok=True)
    history = {"train_loss": [], "val_loss": []}
    best_ckpt = "checkpoints/best_model.pt"
    epochs = config.get("epochs", 30)

    print(f"[Train] Starting training for up to {epochs} epochs …\n")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        tr_loss, tr_reg, tr_cls = _run_epoch(
            model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_reg, va_cls = _run_epoch(
            model, val_loader,  criterion, optimizer, device, train=False)

        scheduler.step()
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)

        improved = early_stop.step(va_loss)
        if improved:
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "optim_state":  optimizer.state_dict(),
                "val_loss":     va_loss,
                "config":       config,
            }, best_ckpt)

        lr_now = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        print(f"Epoch [{epoch:3d}/{epochs}]  "
              f"Train={tr_loss:.4f}  Val={va_loss:.4f}  "
              f"RMSE={va_reg['RMSE']:.3f}  Acc={va_cls['Accuracy']:.3f}  "
              f"LR={lr_now:.2e}  {'✓' if improved else ' '}  ({elapsed:.1f}s)")

        # Append to log
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow({
                "epoch":      epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss":   round(va_loss, 5),
                "rmse":       round(va_reg["RMSE"], 4),
                "mae":        round(va_reg["MAE"],  4),
                "r2":         round(va_reg["R2"],   4),
                "acc":        round(va_cls["Accuracy"], 4),
                "f1":         round(va_cls["F1"],       4),
                "lr":         round(lr_now, 8),
            })

        if early_stop.should_stop:
            print(f"\n[Train] Early stopping at epoch {epoch}.")
            break

    # ── Loss plot ─────────────────────────────────────
    plot_training_curves(
        history["train_loss"],
        history["val_loss"],
        "logs/loss_curve.png",
    )

    print(f"\n[Train] Best checkpoint → {best_ckpt}")
    return model, history, best_ckpt
