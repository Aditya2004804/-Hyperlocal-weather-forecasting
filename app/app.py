"""
app/app.py
----------
Flask web application for the Hyperlocal Weather Forecasting system.

Routes
------
GET  /              – Dashboard / upload form
POST /predict       – Upload sensor CSV → return predictions + SHAP plot
GET  /results       – Show latest results and XAI plots
GET  /logs/<file>   – Serve generated plot images
"""

import os
import sys
import io
import base64
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, request, jsonify, render_template, send_from_directory, redirect, url_for
from werkzeug.utils import secure_filename

from models import MultimodalFusionModel
from utils.dataset import WeatherPreprocessor
from utils.metrics import regression_metrics, classification_metrics

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

WEATHER_CLASSES = ["clear", "cloudy", "rain"]
CKPT_PATH       = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_model.pt")
LOGS_DIR        = os.path.join(os.path.dirname(__file__), "..", "logs")

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


# ──────────────────────────────────────────────────────
# Model loader (singleton)
# ──────────────────────────────────────────────────────
_model_cache = {}

def get_model():
    if "model" not in _model_cache:
        if not os.path.exists(CKPT_PATH):
            return None, None
        device = torch.device("cpu")
        ckpt   = torch.load(CKPT_PATH, map_location=device)
        cfg    = ckpt.get("config", {})
        model  = MultimodalFusionModel(
            sensor_features = cfg.get("sensor_features", 4),
            hist_features   = cfg.get("hist_features",   7),
            num_classes     = cfg.get("num_classes",     3),
            cnn_embed       = cfg.get("cnn_embed",       128),
            lstm_embed      = cfg.get("lstm_embed",      128),
            hist_embed      = cfg.get("hist_embed",      64),
            seq_len         = cfg.get("seq_len",         24),
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _model_cache["model"]  = model
        _model_cache["device"] = device
        _model_cache["cfg"]    = cfg
        print("[Flask] Model loaded from checkpoint.")
    return _model_cache["model"], _model_cache["device"]


# ──────────────────────────────────────────────────────
# Prediction helper
# ──────────────────────────────────────────────────────
def predict_from_df(df: pd.DataFrame, seq_len: int = 24):
    """
    Run a quick prediction on the last `seq_len` rows of the uploaded CSV.
    Returns temperature prediction + weather class probabilities.
    """
    model, device = get_model()
    if model is None:
        return None

    prep = WeatherPreprocessor()
    # Fill missing values with median
    for col in prep.SENSOR_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = 20.0  # fallback

    try:
        scaled = prep.fit_transform_sensors(df)
    except Exception:
        scaled = df[prep.SENSOR_COLS].values

    # Take last seq_len rows as window
    if len(scaled) < seq_len:
        pad = np.zeros((seq_len - len(scaled), scaled.shape[1]))
        scaled = np.vstack([pad, scaled])
    window = scaled[-seq_len:]

    ts_tensor   = torch.tensor(window, dtype=torch.float32).unsqueeze(0)   # (1, T, F)
    img_tensor  = torch.full((1, 3, 64, 64), 0.5)                           # neutral image
    hist_tensor = torch.zeros(1, 7)                                          # zero hist feats

    with torch.no_grad():
        reg_out, cls_out = model(ts_tensor, img_tensor, hist_tensor)
        probs = F.softmax(cls_out, dim=-1).squeeze().tolist()

    temp_pred = float(reg_out.squeeze().item())
    cls_pred  = int(cls_out.argmax(dim=-1).item())

    return {
        "temperature":    round(temp_pred, 2),
        "weather_class":  WEATHER_CLASSES[cls_pred],
        "probabilities":  {cls: round(p, 4) for cls, p in zip(WEATHER_CLASSES, probs)},
    }


# ──────────────────────────────────────────────────────
# Helper – encode plot to base64 for inline display
# ──────────────────────────────────────────────────────
def img_to_b64(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ──────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────
@app.route("/")
def index():
    model, _ = get_model()
    model_ready = model is not None
    return render_template("index.html", model_ready=model_ready)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    filename = secure_filename(f.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    f.save(save_path)

    try:
        df = pd.read_csv(save_path)
    except Exception as e:
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400

    result = predict_from_df(df)
    if result is None:
        return jsonify({"error": "Model not loaded. Run main.py first."}), 503

    return jsonify(result)


@app.route("/results")
def results():
    plots = {
        "loss_curve":          img_to_b64(os.path.join(LOGS_DIR, "loss_curve.png")),
        "predictions":         img_to_b64(os.path.join(LOGS_DIR, "predictions_vs_actual.png")),
        "confusion_matrix":    img_to_b64(os.path.join(LOGS_DIR, "confusion_matrix.png")),
        "shap_summary":        img_to_b64(os.path.join(LOGS_DIR, "shap_summary.png")),
        "shap_force":          img_to_b64(os.path.join(LOGS_DIR, "shap_force_sample0.png")),
        "lime_explanation":    img_to_b64(os.path.join(LOGS_DIR, "lime_explanation_sample0.png")),
    }

    # Read last row of training log
    log_path = os.path.join(LOGS_DIR, "train_log.csv")
    last_metrics = {}
    if os.path.exists(log_path):
        try:
            log_df = pd.read_csv(log_path)
            if not log_df.empty:
                last_metrics = log_df.iloc[-1].to_dict()
        except Exception:
            pass

    return render_template("results.html", plots=plots, metrics=last_metrics)


@app.route("/health")
def health():
    model, _ = get_model()
    return jsonify({"status": "ok", "model_loaded": model is not None})


# ──────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n[Flask] Starting Hyperlocal Weather Forecasting API …")
    print("[Flask] Open http://127.0.0.1:5000  in your browser\n")
    app.run(debug=True, port=5000)
