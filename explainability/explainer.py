"""
explainability/explainer.py
---------------------------
Explainable AI module providing:
  1. SHAP – KernelExplainer on tabular fusion features
  2. LIME – TabularExplainer on per-sample sensor windows
  3. Helper to generate and save all XAI plots
"""

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import shap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")

SENSOR_NAMES   = ["temperature", "humidity", "pressure", "wind_speed"]
WEATHER_CLASSES = ["clear", "cloudy", "rain"]


# ──────────────────────────────────────────────────────
# Tabular proxy
# ──────────────────────────────────────────────────────
def _build_tabular_proxy(model_fn, feature_names: list):
    """
    Returns a function  f(X) → np.ndarray  that:
      - accepts (N, num_feats)
      - returns (N, num_classes) softmax probabilities
    Used by both SHAP and LIME.
    """
    import torch
    import torch.nn.functional as F

    def proxy(X: np.ndarray) -> np.ndarray:
        X_t = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            logits = model_fn(X_t)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        return probs

    return proxy


# ──────────────────────────────────────────────────────
# 1.  SHAP explainer
# ──────────────────────────────────────────────────────
class SHAPExplainer:
    """
    Uses SHAP KernelExplainer to compute feature attributions
    on flattened sensor windows (seq_len × num_feats).

    Parameters
    ----------
    predict_fn   : callable (N, F) → (N, C) – numpy in, numpy out
    background   : np.ndarray  (K, F) – background dataset
    feature_names: list[str]
    """

    def __init__(self, predict_fn, background: np.ndarray, feature_names: list):
        print("[SHAP] Fitting KernelExplainer … (may take a moment)")
        # Sub-sample background to keep it fast
        bg = background[:50] if len(background) > 50 else background
        self.explainer     = shap.KernelExplainer(predict_fn, bg)
        self.feature_names = feature_names

    def explain(self, X: np.ndarray, n_samples: int = 30):
        """
        Compute SHAP values for X (subset for speed).
        Returns shap_values: list of (N, F) arrays, one per class.
        """
        X_sub = X[:n_samples]
        shap_values = self.explainer.shap_values(X_sub, nsamples=100, silent=True)
        return shap_values, X_sub

    def plot_summary(self, shap_values, X_sub, save_path: str):
        """Bar-style SHAP summary for the first class (clear)."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(10, 6))

        # Mean absolute SHAP across classes and samples
        if isinstance(shap_values, list):
            combined = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        else:
            combined = np.abs(shap_values)

        mean_shap = combined.mean(axis=0)

        # Trim feature names to actual length
        names = self.feature_names[:len(mean_shap)]
        order = np.argsort(mean_shap)
        names_sorted  = [names[i] for i in order]
        values_sorted = mean_shap[order]

        colors = plt.cm.coolwarm(np.linspace(0.2, 0.8, len(names_sorted)))
        plt.barh(names_sorted, values_sorted, color=colors)
        plt.xlabel("Mean |SHAP value|")
        plt.title("SHAP Feature Importance (mean |SHAP| across classes)")
        plt.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[SHAP] Summary plot → {save_path}")

    def plot_force(self, shap_values, X_sub, sample_idx: int, save_path: str):
        """Waterfall chart for a single prediction."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        sv = shap_values[0][sample_idx] if isinstance(shap_values, list) else shap_values[sample_idx]
        names = self.feature_names[:len(sv)]

        plt.figure(figsize=(10, 4))
        pos_mask = sv > 0
        neg_mask = sv < 0
        x_pos = np.where(pos_mask, sv, 0)
        x_neg = np.where(neg_mask, sv, 0)
        idx = np.arange(len(names))
        plt.barh(idx, x_pos, color="#ef5350", label="Positive SHAP")
        plt.barh(idx, x_neg, color="#42a5f5", label="Negative SHAP")
        plt.yticks(idx, names)
        plt.axvline(0, color="black", linewidth=0.8)
        plt.xlabel("SHAP value")
        plt.title(f"SHAP Waterfall – Sample {sample_idx}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[SHAP] Force plot → {save_path}")


# ──────────────────────────────────────────────────────
# 2.  LIME explainer
# ──────────────────────────────────────────────────────
class LIMEExplainer:
    """
    LIME Tabular explainer for sensor window features.
    """

    def __init__(
        self,
        training_data: np.ndarray,
        feature_names: list,
        class_names:   list = WEATHER_CLASSES,
        mode:          str  = "classification",
    ):
        self.explainer = LimeTabularExplainer(
            training_data  = training_data,
            feature_names  = feature_names,
            class_names    = class_names,
            mode           = mode,
            discretize_continuous = True,
            random_state   = 42,
        )
        self.feature_names = feature_names
        self.class_names   = class_names

    def explain_instance(self, instance: np.ndarray, predict_fn, top_k: int = 10):
        """
        Returns a LIME Explanation object for `instance` (1-D array).
        """
        exp = self.explainer.explain_instance(
            instance,
            predict_fn,
            num_features = min(top_k, len(self.feature_names)),
            num_samples  = 500,
        )
        return exp

    def plot_explanation(self, exp, sample_idx: int, save_path: str):
        """Bar chart of LIME feature weights for a single sample."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        weights = exp.as_list()
        labels  = [w[0] for w in weights]
        values  = [w[1] for w in weights]

        colors = ["#ef5350" if v > 0 else "#42a5f5" for v in values]

        plt.figure(figsize=(9, max(4, len(labels) * 0.5)))
        plt.barh(labels, values, color=colors)
        plt.axvline(0, color="black", linewidth=0.8)
        plt.xlabel("LIME weight")
        plt.title(f"LIME Local Explanation – Sample {sample_idx}")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[LIME] Explanation plot → {save_path}")


# ──────────────────────────────────────────────────────
# 3.  Orchestrator
# ──────────────────────────────────────────────────────
def run_explainability(
    model,
    test_ds,
    device,
    log_dir: str = "logs",
    n_shap_samples: int = 30,
    n_lime_samples: int = 5,
):
    """
    High-level wrapper that:
      1. Builds a tabular proxy from flattened LSTM windows + hist feats
      2. Runs SHAP on background set
      3. Runs LIME on a few test samples
      4. Saves all plots
    """
    import torch
    from torch.utils.data import DataLoader

    os.makedirs(log_dir, exist_ok=True)

    # ── Collect tabular data (flatten window + hist) ──
    loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    all_windows, all_hist = [], []
    all_cls_true = []

    for batch in loader:
        ts_window, sat_img, hist, reg_tgt, cls_tgt = batch
        # Flatten time-series window: (B, T, F) → (B, T*F)
        flat = ts_window.view(ts_window.size(0), -1).numpy()
        all_windows.append(flat)
        all_hist.append(hist.numpy())
        all_cls_true.extend(cls_tgt.numpy().tolist())

    X_window = np.concatenate(all_windows, axis=0)   # (N, T*F)
    X_hist   = np.concatenate(all_hist,   axis=0)    # (N, H)
    X_tab    = np.concatenate([X_window, X_hist], axis=1)  # (N, T*F+H)

    seq_len     = test_ds.ts_ds.seq_len
    sensor_feat = 4
    hist_feat   = X_hist.shape[1]
    F_total     = X_tab.shape[1]

    # Build feature name list
    feat_names_ts = [f"{sn}_t{t}" for t in range(seq_len) for sn in SENSOR_NAMES]
    hist_names    = ["temp_max","temp_min","temp_mean","humidity",
                     "precipitation","cloud_cover","dew_point"][:hist_feat]
    all_feat_names = feat_names_ts + hist_names

    # ── Proxy predict function ────────────────────────
    model.eval()

    def predict_tabular(X_np: np.ndarray) -> np.ndarray:
        """Reconstruct tensors from flat X and call model."""
        import torch.nn.functional as F_torch
        n = X_np.shape[0]
        T_F = seq_len * sensor_feat
        x_win = torch.tensor(X_np[:, :T_F],   dtype=torch.float32)
        x_his = torch.tensor(X_np[:, T_F:],   dtype=torch.float32)
        x_win = x_win.view(n, seq_len, sensor_feat)

        # Create dummy satellite images (neutral grey)
        x_img = torch.full((n, 3, 64, 64), 0.5)

        with torch.no_grad():
            _, cls_out = model(x_win.to(device), x_img.to(device), x_his.to(device))
        probs = F_torch.softmax(cls_out.cpu(), dim=-1).numpy()
        return probs

    # ── SHAP ──────────────────────────────────────────
    print("\n[XAI] Running SHAP …")
    bg = X_tab[np.random.choice(len(X_tab), min(100, len(X_tab)), replace=False)]
    shap_exp = SHAPExplainer(predict_tabular, bg, all_feat_names)
    shap_vals, X_sub = shap_exp.explain(X_tab, n_samples=n_shap_samples)

    shap_exp.plot_summary(shap_vals, X_sub, os.path.join(log_dir, "shap_summary.png"))
    shap_exp.plot_force(shap_vals, X_sub, 0, os.path.join(log_dir, "shap_force_sample0.png"))

    # ── LIME ──────────────────────────────────────────
    print("\n[XAI] Running LIME …")
    lime_exp = LIMEExplainer(X_tab, all_feat_names)

    for i in range(min(n_lime_samples, len(X_tab))):
        exp  = lime_exp.explain_instance(X_tab[i], predict_tabular, top_k=15)
        lime_exp.plot_explanation(
            exp, i,
            os.path.join(log_dir, f"lime_explanation_sample{i}.png"),
        )

    print("\n[XAI] Explainability plots saved to:", log_dir)
