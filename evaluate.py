"""
evaluate.py
-----------
Loads the best checkpoint and runs evaluation on the test set.
Saves:
  - logs/predictions_vs_actual.png
  - logs/confusion_matrix.png
  - prints full classification report
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import MultimodalFusionModel
from utils.metrics import (
    regression_metrics, classification_metrics, print_metrics,
    plot_predictions, plot_confusion_matrix,
)
from sklearn.metrics import classification_report

WEATHER_CLASSES = ["clear", "cloudy", "rain"]


def evaluate(test_ds, ckpt_path: str = "checkpoints/best_model.pt"):
    """
    Run full evaluation on test_ds using the saved checkpoint.

    Returns
    -------
    reg_metrics  : dict  (RMSE, MAE, R2)
    cls_metrics  : dict  (Accuracy, F1)
    y_true_reg   : np.ndarray – actual temperatures
    y_pred_reg   : np.ndarray – predicted temperatures
    y_true_cls   : np.ndarray – actual weather labels
    y_pred_cls   : np.ndarray – predicted weather labels
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load checkpoint ──────────────────────────────
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt.get("config", {})

    model = MultimodalFusionModel(
        sensor_features = cfg.get("sensor_features", 4),
        hist_features   = cfg.get("hist_features",   7),
        num_classes     = cfg.get("num_classes",     3),
        cnn_embed       = cfg.get("cnn_embed",       128),
        lstm_embed      = cfg.get("lstm_embed",      128),
        hist_embed      = cfg.get("hist_embed",      64),
        seq_len         = cfg.get("seq_len",         24),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    all_reg_true, all_reg_pred = [], []
    all_cls_true, all_cls_pred = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="  Evaluating", ncols=90):
            ts_window, sat_img, hist, reg_tgt, cls_tgt = [b.to(device) for b in batch]
            reg_out, cls_out = model(ts_window, sat_img, hist)

            all_reg_true.extend(reg_tgt.cpu().numpy().flatten().tolist())
            all_reg_pred.extend(reg_out.cpu().numpy().flatten().tolist())
            all_cls_true.extend(cls_tgt.cpu().numpy().tolist())
            all_cls_pred.extend(cls_out.argmax(dim=-1).cpu().numpy().tolist())

    y_true_reg = np.array(all_reg_true)
    y_pred_reg = np.array(all_reg_pred)
    y_true_cls = np.array(all_cls_true)
    y_pred_cls = np.array(all_cls_pred)

    reg_m = regression_metrics(y_true_reg, y_pred_reg)
    cls_m = classification_metrics(y_true_cls, y_pred_cls)

    print("\n[Evaluate] Test set results:")
    print_metrics(reg_m, cls_m)
    print("\nClassification Report:")
    print(classification_report(
        y_true_cls, y_pred_cls,
        target_names = WEATHER_CLASSES,
        zero_division = 0,
    ))

    # ── Plots ─────────────────────────────────────────
    os.makedirs("logs", exist_ok=True)
    plot_predictions(
        y_true_reg, y_pred_reg,
        save_path="logs/predictions_vs_actual.png",
        title="Temperature Prediction vs Actual (Test Set)",
    )
    plot_confusion_matrix(
        y_true_cls, y_pred_cls,
        save_path="logs/confusion_matrix.png",
    )

    return reg_m, cls_m, y_true_reg, y_pred_reg, y_true_cls, y_pred_cls
