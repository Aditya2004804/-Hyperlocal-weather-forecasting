"""
main.py
-------
Entry point for the Hyperlocal Weather Forecasting pipeline.

Steps
-----
1. Generate synthetic data (if not already present)
2. Build train / val / test datasets
3. Train the multimodal fusion model
4. Evaluate on the test set
5. Run SHAP + LIME explainability
6. Print summary
"""

import os
import sys
import torch
import argparse

# ── Make project root importable ──────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from utils.data_generator import generate_all
from utils.dataset        import make_splits
from train                import train
from evaluate             import evaluate
from explainability       import run_explainability


# ──────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    # Data
    "data_dir":        "data",
    "iot_csv":         "data/iot_sensors.csv",
    "hist_csv":        "data/historical_weather.csv",
    "img_dir":         "data/satellite_images",
    "seq_len":         24,

    # Model dimensions
    "sensor_features": 4,
    "hist_features":   7,
    "num_classes":     3,
    "cnn_embed":       128,
    "lstm_embed":      128,
    "hist_embed":      64,

    # Training
    "epochs":          30,
    "batch_size":      32,
    "lr":              1e-3,
    "weight_decay":    1e-4,
    "patience":        8,
    "reg_weight":      1.0,
    "cls_weight":      1.0,

    # Splits
    "val_frac":        0.15,
    "test_frac":       0.15,

    # XAI
    "n_shap_samples":  20,
    "n_lime_samples":  3,
}


def parse_args():
    p = argparse.ArgumentParser(description="Hyperlocal Weather Forecasting")
    p.add_argument("--skip-data",  action="store_true", help="Skip data generation")
    p.add_argument("--skip-train", action="store_true", help="Skip training (use existing ckpt)")
    p.add_argument("--skip-xai",   action="store_true", help="Skip SHAP/LIME")
    p.add_argument("--epochs",     type=int, default=DEFAULT_CONFIG["epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    return p.parse_args()


def banner(text: str):
    w = 60
    print("\n" + "═" * w)
    print(f"  {text}")
    print("═" * w)


def main():
    args   = parse_args()
    config = {**DEFAULT_CONFIG, "epochs": args.epochs, "batch_size": args.batch_size}

    # ── 1. Data generation ────────────────────────────
    banner("STEP 1 – Synthetic Data Generation")
    if args.skip_data and os.path.exists(config["iot_csv"]):
        print("[Main] Skipping data generation (files exist).")
    else:
        generate_all(config["data_dir"])

    # ── 2. Datasets ───────────────────────────────────
    banner("STEP 2 – Dataset Preparation")
    train_ds, val_ds, test_ds, prep = make_splits(
        iot_csv   = config["iot_csv"],
        hist_csv  = config["hist_csv"],
        img_dir   = config["img_dir"],
        seq_len   = config["seq_len"],
        val_frac  = config["val_frac"],
        test_frac = config["test_frac"],
    )

    # ── 3. Training ───────────────────────────────────
    banner("STEP 3 – Model Training")
    if args.skip_train and os.path.exists("checkpoints/best_model.pt"):
        print("[Main] Skipping training (checkpoint exists).")
        # Still need a model object for XAI
        from models import MultimodalFusionModel
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt   = torch.load("checkpoints/best_model.pt", map_location=device)
        model  = MultimodalFusionModel(**{
            k: ckpt["config"][k]
            for k in ["sensor_features","hist_features","num_classes",
                      "cnn_embed","lstm_embed","hist_embed","seq_len"]
        }).to(device)
        model.load_state_dict(ckpt["model_state"])
    else:
        model, history, ckpt_path = train(train_ds, val_ds, config)

    # ── 4. Evaluation ─────────────────────────────────
    banner("STEP 4 – Evaluation on Test Set")
    reg_m, cls_m, y_true_r, y_pred_r, y_true_c, y_pred_c = evaluate(
        test_ds,
        ckpt_path="checkpoints/best_model.pt",
    )

    # ── 5. XAI ────────────────────────────────────────
    if not args.skip_xai:
        banner("STEP 5 – Explainable AI (SHAP + LIME)")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_explainability(
            model        = model,
            test_ds      = test_ds,
            device       = device,
            log_dir      = "logs",
            n_shap_samples = config["n_shap_samples"],
            n_lime_samples = config["n_lime_samples"],
        )

    # ── Summary ───────────────────────────────────────
    banner("PIPELINE COMPLETE")
    print(f"  Regression  → RMSE={reg_m['RMSE']:.4f}  MAE={reg_m['MAE']:.4f}  R²={reg_m['R2']:.4f}")
    print(f"  Classification → Acc={cls_m['Accuracy']:.4f}  F1={cls_m['F1']:.4f}")
    print("\n  Output files:")
    outputs = [
        "checkpoints/best_model.pt",
        "logs/loss_curve.png",
        "logs/predictions_vs_actual.png",
        "logs/confusion_matrix.png",
        "logs/shap_summary.png",
        "logs/shap_force_sample0.png",
        "logs/lime_explanation_sample0.png",
        "logs/train_log.csv",
    ]
    for f in outputs:
        status = "✓" if os.path.exists(f) else "✗"
        print(f"  [{status}] {f}")


if __name__ == "__main__":
    main()
