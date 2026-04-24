# Hyperlocal Weather Forecasting Using Multimodal Data with Explainable AI

A production-ready deep learning pipeline that fuses **IoT sensor data**, **satellite imagery**,
and **historical weather records** to predict temperature (regression) and weather type
(classification), with full **SHAP** and **LIME** explainability.

---

## Project Structure

```
project/
├── data/                        # Auto-generated synthetic data
│   ├── iot_sensors.csv
│   ├── historical_weather.csv
│   └── satellite_images/
│       ├── sat_0000_clear.png
│       ├── manifest.csv
│       └── ...
├── models/
│   ├── __init__.py
│   ├── cnn_model.py             # SatelliteCNN – image feature extractor
│   ├── lstm_model.py            # SensorLSTM  – time-series encoder
│   └── fusion_model.py          # MultimodalFusionModel (CNN + LSTM + MLP)
├── utils/
│   ├── __init__.py
│   ├── data_generator.py        # Synthetic data generation
│   ├── dataset.py               # PyTorch Datasets + preprocessing
│   └── metrics.py               # Metrics + all visualisation helpers
├── explainability/
│   ├── __init__.py
│   └── explainer.py             # SHAP KernelExplainer + LIME TabularExplainer
├── app/
│   ├── app.py                   # Flask web application
│   └── templates/
│       ├── index.html           # Upload + predict UI
│       └── results.html         # Dashboard with all plots
├── checkpoints/                 # best_model.pt saved here
├── logs/                        # Plots + training CSV log saved here
├── main.py                      # Full pipeline orchestrator
├── train.py                     # Training loop
├── evaluate.py                  # Test-set evaluation
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline (data → train → evaluate → XAI)

```bash
python main.py
```

This will:
- Generate all synthetic data into `data/`
- Train the multimodal model (up to 30 epochs with early stopping)
- Evaluate on the held-out test set
- Run SHAP + LIME and save all plots to `logs/`

### 3. (Optional) Fewer epochs for a quick smoke test

```bash
python main.py --epochs 5
```

### 4. (Optional) Skip already-done steps

```bash
# Re-use existing data; skip XAI
python main.py --skip-data --skip-xai

# Only evaluate (checkpoint must exist)
python main.py --skip-data --skip-train --skip-xai
```

---

## Web Application

After training, launch the Flask dashboard:

```bash
cd app
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### Pages
| URL | Description |
|-----|-------------|
| `/` | Upload a sensor CSV → get a live temperature + weather prediction |
| `/results` | Dashboard showing all training plots, confusion matrix, SHAP & LIME |
| `/health` | JSON health check |

---

## Model Architecture

```
Satellite Image (3×64×64)
        │
   SatelliteCNN ──────────────┐
   (4 Conv blocks)             │
   → 128-dim embedding         │
                               ▼
Sensor Window (24×4)    ┌──────────────┐
        │               │  Gated Fusion │  → 256 → 128
   SensorLSTM ─────────►│  (concat +   │
   (BiLSTM+Attention)   │   sigmoid)   │       │
   → 128-dim embedding  └──────────────┘       │
                               ▲           ┌────┴────┐
Historical Features (7)        │           │         │
        │               HistoricalMLP  Reg Head  Cls Head
   HistoricalMLP ──────────────┘      (temp °C) (3 classes)
   → 64-dim embedding
```

---

## Output Files

| File | Description |
|------|-------------|
| `checkpoints/best_model.pt` | Best model weights (lowest val loss) |
| `logs/train_log.csv` | Per-epoch metrics log |
| `logs/loss_curve.png` | Training & validation loss curves |
| `logs/predictions_vs_actual.png` | Regression output vs ground truth |
| `logs/confusion_matrix.png` | Normalised confusion matrix |
| `logs/shap_summary.png` | Global SHAP feature importance bar chart |
| `logs/shap_force_sample0.png` | SHAP waterfall for sample 0 |
| `logs/lime_explanation_sample0.png` | LIME local explanation for sample 0 |

---

## Key Design Decisions

| Concern | Solution |
|---------|----------|
| Leakage-free splits | Time-ordered (no shuffle) train/val/test split |
| Missing IoT values | Median imputation via `sklearn.SimpleImputer` |
| Loss | Combined `MSELoss` (regression) + `CrossEntropyLoss` (classification) |
| Overfitting | Dropout, weight decay, CosineAnnealingLR, early stopping |
| Explainability | SHAP KernelExplainer + LIME TabularExplainer on flattened features |
| No real data | All three modalities auto-generated with realistic patterns |

---

## Extending to Real Data

Replace the synthetic CSVs with real files using the same column schema:

**IoT sensors** (`data/iot_sensors.csv`):
```
timestamp,temperature,humidity,pressure,wind_speed,weather_label
```

**Historical weather** (`data/historical_weather.csv`):
```
date,temp_max,temp_min,temp_mean,humidity,precipitation,cloud_cover,dew_point,weather_label
```

**Satellite images** (`data/satellite_images/`):
Place PNG/JPG files and update `manifest.csv`:
```
filename,label,label_id
img001.png,clear,0
```

Then run:
```bash
python main.py --skip-data
```
