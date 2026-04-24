"""
utils/dataset.py
----------------
Custom PyTorch Dataset classes and preprocessing helpers.

Covers:
  - TimeSeriesDataset  : sliding-window LSTM dataset from IoT CSV
  - SatelliteDataset   : image dataset with augmentation
  - MultimodalDataset  : fuses time-series + image + historical features
  - Preprocessing      : normalization, missing-value imputation, splits
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import joblib


# ──────────────────────────────────────────────────────
# Label mapping
# ──────────────────────────────────────────────────────
WEATHER_CLASSES = ["clear", "cloudy", "rain"]
LABEL2IDX = {c: i for i, c in enumerate(WEATHER_CLASSES)}


# ──────────────────────────────────────────────────────
# 1.  Preprocessing helpers
# ──────────────────────────────────────────────────────
class WeatherPreprocessor:
    """
    Handles imputation, scaling, and label encoding for
    tabular sensor / historical data.
    """

    def __init__(self, scaler_path: str = "checkpoints/scaler.pkl"):
        self.scaler_path = scaler_path
        self.imputer  = SimpleImputer(strategy="median")
        self.scaler   = StandardScaler()
        self._fitted  = False

    # ---- Sensor features ----
    SENSOR_COLS = ["temperature", "humidity", "pressure", "wind_speed"]

    def fit_transform_sensors(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.SENSOR_COLS].values
        X = self.imputer.fit_transform(X)
        X = self.scaler.fit_transform(X)
        os.makedirs(os.path.dirname(self.scaler_path), exist_ok=True)
        joblib.dump((self.imputer, self.scaler), self.scaler_path)
        self._fitted = True
        return X

    def transform_sensors(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            self.imputer, self.scaler = joblib.load(self.scaler_path)
            self._fitted = True
        X = df[self.SENSOR_COLS].values
        X = self.imputer.transform(X)
        return self.scaler.transform(X)

    @staticmethod
    def encode_labels(series: pd.Series) -> np.ndarray:
        return series.map(LABEL2IDX).fillna(0).astype(int).values


# ──────────────────────────────────────────────────────
# 2.  Time-series (LSTM) Dataset
# ──────────────────────────────────────────────────────
class TimeSeriesDataset(Dataset):
    """
    Produces sliding windows of length `seq_len` from normalised
    sensor features.  Each item = (window_tensor, reg_target, cls_label).

    reg_target  : next-step temperature (float)
    cls_label   : weather type of the next step (int)
    """

    def __init__(
        self,
        features: np.ndarray,   # shape (N, num_features)
        raw_temp: np.ndarray,   # original (un-scaled) temperature for target
        labels:   np.ndarray,   # integer class labels, length N
        seq_len:  int = 24,
    ):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.raw_temp = torch.tensor(raw_temp, dtype=torch.float32)
        self.labels   = torch.tensor(labels,   dtype=torch.long)
        self.seq_len  = seq_len
        self.N        = len(features) - seq_len

    def __len__(self):
        return max(self.N, 0)

    def __getitem__(self, idx):
        window   = self.features[idx : idx + self.seq_len]   # (seq_len, feat)
        reg_tgt  = self.raw_temp[idx + self.seq_len]          # scalar
        cls_tgt  = self.labels[idx + self.seq_len]            # scalar int
        return window, reg_tgt.unsqueeze(0), cls_tgt


# ──────────────────────────────────────────────────────
# 3.  Satellite Image Dataset
# ──────────────────────────────────────────────────────
class SatelliteDataset(Dataset):
    """
    Loads satellite PNG images from a manifest CSV.
    Applies standard ImageNet normalisation + optional augment.
    """

    TRAIN_TF = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225]),
    ])

    EVAL_TF = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225]),
    ])

    def __init__(self, manifest_csv: str, img_dir: str, train: bool = True):
        self.manifest = pd.read_csv(manifest_csv)
        self.img_dir  = img_dir
        self.tf       = self.TRAIN_TF if train else self.EVAL_TF

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row   = self.manifest.iloc[idx]
        path  = os.path.join(self.img_dir, row["filename"])
        img   = Image.open(path).convert("RGB")
        img   = self.tf(img)
        label = int(row["label_id"])
        return img, label


# ──────────────────────────────────────────────────────
# 4.  Multimodal Dataset
# ──────────────────────────────────────────────────────
class MultimodalDataset(Dataset):
    """
    Aligns time-series windows, historical tabular features,
    and satellite images so each sample has all three modalities.

    The dataset length is the minimum of the three sub-datasets.
    Images cycle if the image dataset is smaller.
    """

    def __init__(
        self,
        ts_features:   np.ndarray,   # (N, num_sensor_feats)  normalised
        hist_features: np.ndarray,   # (N, num_hist_feats)    normalised
        raw_temp:      np.ndarray,   # (N,) original temperature
        labels:        np.ndarray,   # (N,) int labels
        manifest_csv:  str,
        img_dir:       str,
        seq_len:       int  = 24,
        train:         bool = True,
    ):
        self.ts_ds  = TimeSeriesDataset(ts_features, raw_temp, labels, seq_len)
        self.img_ds = SatelliteDataset(manifest_csv, img_dir, train)

        # Normalise historical features to match ts length
        n = len(self.ts_ds)
        self.hist = torch.tensor(hist_features[:n], dtype=torch.float32)

    def __len__(self):
        return len(self.ts_ds)

    def __getitem__(self, idx):
        window, reg_tgt, cls_tgt = self.ts_ds[idx]
        img, _ = self.img_ds[idx % len(self.img_ds)]
        hist   = self.hist[idx]
        return window, img, hist, reg_tgt, cls_tgt


# ──────────────────────────────────────────────────────
# 5.  Data-split factory
# ──────────────────────────────────────────────────────
def make_splits(
    iot_csv:   str,
    hist_csv:  str,
    img_dir:   str,
    seq_len:   int = 24,
    val_frac:  float = 0.15,
    test_frac: float = 0.15,
    seed:      int   = 42,
):
    """
    Full pipeline: load → impute → scale → window → split.
    Returns (train_ds, val_ds, test_ds, preprocessor).
    """
    # ── Load IoT ──────────────────────────────────────
    iot = pd.read_csv(iot_csv)
    prep = WeatherPreprocessor()
    ts_scaled = prep.fit_transform_sensors(iot)
    raw_temp  = iot["temperature"].fillna(iot["temperature"].median()).values.astype(np.float32)
    ts_labels = prep.encode_labels(iot["weather_label"])

    # ── Load Historical ───────────────────────────────
    hist = pd.read_csv(hist_csv)
    hist_cols = ["temp_max","temp_min","temp_mean","humidity",
                 "precipitation","cloud_cover","dew_point"]
    hist_arr = hist[hist_cols].fillna(hist[hist_cols].median()).values
    hist_scaler = StandardScaler()
    hist_arr = hist_scaler.fit_transform(hist_arr).astype(np.float32)

    # Align lengths: tile historical data to match IoT length
    n = len(ts_scaled)
    if len(hist_arr) < n:
        repeats  = (n // len(hist_arr)) + 1
        hist_arr = np.tile(hist_arr, (repeats, 1))[:n]

    # ── Manifest ──────────────────────────────────────
    manifest_csv = os.path.join(img_dir, "manifest.csv")

    # ── Splits (time-ordered; no shuffle to avoid leakage) ──
    n_test = int(n * test_frac)
    n_val  = int(n * val_frac)
    n_tr   = n - n_val - n_test

    def slice_ds(start, end, train_flag):
        return MultimodalDataset(
            ts_scaled[start:end],
            hist_arr[start:end],
            raw_temp[start:end],
            ts_labels[start:end],
            manifest_csv, img_dir,
            seq_len=seq_len,
            train=train_flag,
        )

    train_ds = slice_ds(0,      n_tr,        True)
    val_ds   = slice_ds(n_tr,   n_tr+n_val,  False)
    test_ds  = slice_ds(n_tr+n_val, n,       False)

    print(f"[Dataset] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")
    return train_ds, val_ds, test_ds, prep
