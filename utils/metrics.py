"""
utils/metrics.py
----------------
Regression + classification metrics and all visualisation helpers.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")           # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, f1_score, confusion_matrix,
    classification_report,
)

WEATHER_CLASSES = ["clear", "cloudy", "rain"]


# ──────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return {"Accuracy": acc, "F1": f1}


def print_metrics(reg: dict, cls: dict):
    print(f"  Regression  → RMSE={reg['RMSE']:.4f}  MAE={reg['MAE']:.4f}  R²={reg['R2']:.4f}")
    print(f"  Classification → Acc={cls['Accuracy']:.4f}  F1={cls['F1']:.4f}")


# ──────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────
def plot_training_curves(train_losses: list, val_losses: list, save_path: str):
    """Dual-axis training / validation loss curve."""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", color="#2196F3", linewidth=2)
    plt.plot(val_losses,   label="Val Loss",   color="#FF5722", linewidth=2, linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] Loss curve → {save_path}")


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, save_path: str,
                     n_samples: int = 200, title: str = "Prediction vs Actual"):
    """Scatter + time-series comparison of regression output."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Time-series comparison
    idx = np.arange(min(n_samples, len(y_true)))
    axes[0].plot(idx, y_true[:n_samples], label="Actual",    color="#4CAF50", linewidth=1.5)
    axes[0].plot(idx, y_pred[:n_samples], label="Predicted", color="#F44336",
                 linewidth=1.5, linestyle="--")
    axes[0].set_title("Time-series: Actual vs Predicted")
    axes[0].set_xlabel("Sample")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Scatter
    axes[1].scatter(y_true, y_pred, alpha=0.4, color="#9C27B0", s=15)
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axes[1].plot([mn, mx], [mn, mx], "k--", linewidth=1.5, label="Perfect fit")
    axes[1].set_xlabel("Actual")
    axes[1].set_ylabel("Predicted")
    axes[1].set_title("Scatter: Actual vs Predicted")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] Predictions  → {save_path}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          save_path: str, classes: list = WEATHER_CLASSES):
    """Normalised confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=classes, yticklabels=classes,
                linewidths=0.5, linecolor="white")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Normalised)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] Confusion matrix → {save_path}")


def plot_feature_importance_bar(importances: dict, save_path: str,
                                title: str = "Feature Importance"):
    """Simple horizontal bar chart for feature importances."""
    names  = list(importances.keys())
    values = list(importances.values())
    order  = np.argsort(values)
    names  = [names[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.45)))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(names)))
    ax.barh(names, values, color=colors)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] Feature importance → {save_path}")
