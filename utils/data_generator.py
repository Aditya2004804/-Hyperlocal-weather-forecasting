"""
utils/data_generator.py
-----------------------
Generates realistic synthetic data for:
  - IoT sensor readings (CSV)
  - Satellite images (PNG)
  - Historical weather records (CSV)
All files are saved to the /data directory.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
import random
from datetime import datetime, timedelta

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
WEATHER_TYPES  = ["clear", "cloudy", "rain"]
WEATHER_LABELS = {"clear": 0, "cloudy": 1, "rain": 2}
NUM_SENSORS    = 500    # rows in IoT CSV
NUM_HISTORY    = 500    # rows in historical CSV
NUM_IMAGES     = 150    # satellite PNG files
IMG_SIZE       = 64     # pixels (keep small for fast training)
RANDOM_SEED    = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────
# 1.  IoT Sensor Data
# ─────────────────────────────────────────────
def generate_iot_data(save_path: str) -> pd.DataFrame:
    """
    Simulates hourly IoT sensor readings.
    Temperature, humidity, pressure, wind speed all follow
    realistic seasonal / diurnal patterns with added noise.
    """
    start = datetime(2023, 1, 1)
    timestamps = [start + timedelta(hours=i) for i in range(NUM_SENSORS)]

    hour_arr = np.array([t.hour for t in timestamps])
    day_arr  = np.array([t.timetuple().tm_yday for t in timestamps])

    # Diurnal cycle  (peaks at ~14:00)
    diurnal = np.sin((hour_arr - 6) * np.pi / 12)
    # Seasonal cycle (peaks mid-summer)
    seasonal = np.sin((day_arr - 80) * 2 * np.pi / 365)

    temperature = (
        20 + 10 * seasonal + 5 * diurnal + np.random.normal(0, 1, NUM_SENSORS)
    )
    humidity = (
        60 - 10 * seasonal - 5 * diurnal + np.random.normal(0, 3, NUM_SENSORS)
    ).clip(20, 100)
    pressure = (
        1013 + 5 * np.sin(day_arr * 2 * np.pi / 365) + np.random.normal(0, 2, NUM_SENSORS)
    )
    wind_speed = np.abs(
        5 + 3 * np.sin(day_arr * 2 * np.pi / 365) + np.random.normal(0, 1.5, NUM_SENSORS)
    )

    # Assign a weather label based on humidity + wind thresholds
    weather = []
    for h, w in zip(humidity, wind_speed):
        if h > 75 or w > 8:
            weather.append("rain")
        elif h > 55:
            weather.append("cloudy")
        else:
            weather.append("clear")

    df = pd.DataFrame({
        "timestamp":   timestamps,
        "temperature": temperature.round(2),
        "humidity":    humidity.round(2),
        "pressure":    pressure.round(2),
        "wind_speed":  wind_speed.round(2),
        "weather_label": weather,
    })

    # Introduce 2 % missing values to test imputation
    for col in ["temperature", "humidity", "pressure", "wind_speed"]:
        mask = np.random.random(len(df)) < 0.02
        df.loc[mask, col] = np.nan

    df.to_csv(save_path, index=False)
    print(f"[DataGen] IoT sensor data  → {save_path}  ({len(df)} rows)")
    return df


# ─────────────────────────────────────────────
# 2.  Historical Weather Data
# ─────────────────────────────────────────────
def generate_historical_data(save_path: str) -> pd.DataFrame:
    """
    Creates daily historical weather records with derived features
    such as dew point and heat index.
    """
    start = datetime(2020, 1, 1)
    dates = [start + timedelta(days=i) for i in range(NUM_HISTORY)]
    day_arr = np.array([d.timetuple().tm_yday for d in dates])

    temp_max  = 25 + 10 * np.sin((day_arr - 80) * 2 * np.pi / 365) + np.random.normal(0, 2, NUM_HISTORY)
    temp_min  = temp_max - 8 + np.random.normal(0, 1, NUM_HISTORY)
    temp_mean = (temp_max + temp_min) / 2
    humidity  = (65 - 10 * np.sin((day_arr - 80) * 2 * np.pi / 365) + np.random.normal(0, 5, NUM_HISTORY)).clip(20, 100)
    precip    = np.maximum(0, np.random.exponential(2, NUM_HISTORY) * (humidity > 65).astype(float))
    cloud_cov = (humidity / 100 * 80 + np.random.normal(0, 10, NUM_HISTORY)).clip(0, 100)

    # Dew point approximation
    dew_point = temp_mean - ((100 - humidity) / 5)

    weather = []
    for p, c in zip(precip, cloud_cov):
        if p > 1:
            weather.append("rain")
        elif c > 50:
            weather.append("cloudy")
        else:
            weather.append("clear")

    df = pd.DataFrame({
        "date":          [d.strftime("%Y-%m-%d") for d in dates],
        "temp_max":      temp_max.round(2),
        "temp_min":      temp_min.round(2),
        "temp_mean":     temp_mean.round(2),
        "humidity":      humidity.round(2),
        "precipitation": precip.round(2),
        "cloud_cover":   cloud_cov.round(2),
        "dew_point":     dew_point.round(2),
        "weather_label": weather,
    })

    df.to_csv(save_path, index=False)
    print(f"[DataGen] Historical data  → {save_path}  ({len(df)} rows)")
    return df


# ─────────────────────────────────────────────
# 3.  Satellite Images
# ─────────────────────────────────────────────
def _draw_clear_sky(draw: ImageDraw.Draw, size: int):
    """Gradient blue sky with a sun blob."""
    for y in range(size):
        blue = int(180 + 75 * (1 - y / size))
        draw.line([(0, y), (size, y)], fill=(100, 180, blue))
    # Sun
    cx, cy, r = random.randint(10, 50), random.randint(10, 50), random.randint(5, 12)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 240, 100))


def _draw_cloudy_sky(draw: ImageDraw.Draw, size: int):
    """Grey base with several cloud patches."""
    for y in range(size):
        g = int(170 + 50 * (y / size))
        draw.line([(0, y), (size, y)], fill=(g, g, g + 10))
    # Cloud blobs
    for _ in range(random.randint(4, 8)):
        cx, cy = random.randint(0, size), random.randint(0, size)
        rx, ry = random.randint(8, 20), random.randint(5, 12)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(220, 220, 225))


def _draw_rainy_sky(draw: ImageDraw.Draw, size: int):
    """Dark grey background with rain streaks."""
    for y in range(size):
        g = int(80 + 40 * (y / size))
        draw.line([(0, y), (size, y)], fill=(g, g, g + 20))
    # Rain streaks
    for _ in range(random.randint(30, 60)):
        x = random.randint(0, size)
        y = random.randint(0, size)
        draw.line([(x, y), (x + random.randint(-2, 2), y + random.randint(5, 15))],
                  fill=(150, 180, 200), width=1)


def generate_satellite_images(save_dir: str) -> list:
    """
    Generates NUM_IMAGES PNG images (one per weather class,
    cycling through classes) and saves them with a CSV manifest.
    """
    os.makedirs(save_dir, exist_ok=True)
    records = []
    drawers = {
        "clear":  _draw_clear_sky,
        "cloudy": _draw_cloudy_sky,
        "rain":   _draw_rainy_sky,
    }

    for i in range(NUM_IMAGES):
        label = WEATHER_TYPES[i % 3]
        img   = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        draw  = ImageDraw.Draw(img)
        drawers[label](draw, IMG_SIZE)

        # Mild blur to simulate real satellite sensor noise
        img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

        fname = f"sat_{i:04d}_{label}.png"
        img.save(os.path.join(save_dir, fname))
        records.append({"filename": fname, "label": label, "label_id": WEATHER_LABELS[label]})

    manifest = pd.DataFrame(records)
    manifest.to_csv(os.path.join(save_dir, "manifest.csv"), index=False)
    print(f"[DataGen] Satellite images → {save_dir}  ({NUM_IMAGES} images)")
    return records


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def generate_all(data_dir: str = "data"):
    os.makedirs(data_dir, exist_ok=True)
    generate_iot_data(os.path.join(data_dir, "iot_sensors.csv"))
    generate_historical_data(os.path.join(data_dir, "historical_weather.csv"))
    generate_satellite_images(os.path.join(data_dir, "satellite_images"))
    print("[DataGen] All synthetic data generated successfully.\n")


if __name__ == "__main__":
    generate_all()
