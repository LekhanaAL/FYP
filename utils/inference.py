"""
Shared inference service for the web apps (Flask, FastAPI, Streamlit, React).

The model needs a 6-band Sentinel-2 L2A GeoTIFF (B2, B3, B4, B8, B11, B12 at 10 m).
Ordinary RGB images (PNG/JPG) are rejected with a clear message: the previous apps
duplicated RGB channels into 6 fake bands, which produced meaningless masks.
"""

import base64
import io
import os
import threading
import time

import numpy as np
import tensorflow as tf
import tifffile
from PIL import Image

from config.config import NUM_BANDS, EVAL_TILE, BAND_POS, CHECKPOINT_DIR
from data.scene_dataset import predict_scene, mndwi
from models.deepwaternet import DeepWaterNet

WEIGHTS_PATH = os.environ.get('MODEL_WEIGHTS', os.path.join(CHECKPOINT_DIR, 'run', 'best.weights.h5'))
PIXEL_AREA_KM2 = (10 * 10) / 1e6          # Sentinel-2 10 m pixels
MAX_PIXELS = int(os.environ.get('MAX_PIXELS', 4000 * 4000))
ALLOWED_EXTENSIONS = {'.tif', '.tiff'}

_model = None
_lock = threading.Lock()


class InputError(ValueError):
    """Bad user input: report as HTTP 400, not 500."""


def get_model():
    global _model
    with _lock:
        if _model is None:
            if not os.path.exists(WEIGHTS_PATH) or os.path.getsize(WEIGHTS_PATH) < 1024:
                raise RuntimeError(
                    f"Model weights not found at {WEIGHTS_PATH}. Train with train.py, "
                    "or run `git lfs pull` if the file is an LFS pointer.")
            m = DeepWaterNet()
            m(tf.zeros((1, EVAL_TILE, EVAL_TILE, NUM_BANDS)))
            m.load_weights(WEIGHTS_PATH)
            _model = m
    return _model


def load_scene(data, filename=''):
    """Bytes of a 6-band GeoTIFF -> (H, W, 6) float32 reflectance in [0, 1]."""
    ext = os.path.splitext(filename)[1].lower()
    if filename and ext not in ALLOWED_EXTENSIONS:
        raise InputError(
            f"'{ext}' files aren't supported. Upload a 6-band Sentinel-2 GeoTIFF "
            "(B2, B3, B4, B8, B11, B12); RGB images don't have the bands the model needs.")
    try:
        arr = tifffile.imread(io.BytesIO(data))
    except Exception:
        raise InputError("Could not read the file as a GeoTIFF.")

    if arr.ndim == 3 and arr.shape[0] == NUM_BANDS and arr.shape[-1] != NUM_BANDS:
        arr = np.transpose(arr, (1, 2, 0))          # (C, H, W) -> (H, W, C)
    if arr.ndim != 3 or arr.shape[-1] != NUM_BANDS:
        raise InputError(f"Expected {NUM_BANDS} bands (B2, B3, B4, B8, B11, B12); got array shape {arr.shape}.")
    h, w = arr.shape[:2]
    if h < 32 or w < 32:
        raise InputError("Image is too small (minimum 32x32 pixels).")
    if h * w > MAX_PIXELS:
        raise InputError(f"Image is too large ({h}x{w}); the limit is {MAX_PIXELS:,} pixels.")

    arr = arr.astype(np.float32)
    if np.nanmax(arr) > 1.5:                        # L2A digital numbers -> reflectance
        arr = arr / 10000.0
    return np.clip(np.nan_to_num(arr), 0, 1)


def load_truth(data):
    m = tifffile.imread(io.BytesIO(data))
    m = np.squeeze(m)
    if m.ndim != 2:
        raise InputError(f"Ground-truth mask must be single-band; got shape {m.shape}.")
    return m > 0


def _png_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def rgb_preview(image):
    rgb = image[..., [BAND_POS['RED'], BAND_POS['GREEN'], BAND_POS['BLUE']]]
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return (np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def overlay(rgb, mask):
    out = rgb.astype(np.float32).copy()
    out[mask] = 0.45 * out[mask] + 0.55 * np.array([30, 144, 255], np.float32)
    return out.astype(np.uint8)


def iou(pred, truth):
    union = np.sum(pred | truth)
    return float(np.sum(pred & truth) / union) if union else 1.0


def run(data, filename='', truth_data=None, threshold=0.5):
    """Full pipeline: returns a JSON-serialisable dict plus the raw arrays."""
    t0 = time.time()
    image = load_scene(data, filename)
    truth = load_truth(truth_data) if truth_data else None
    if truth is not None and truth.shape != image.shape[:2]:
        raise InputError(f"Ground truth {truth.shape} does not match image {image.shape[:2]}.")

    prob = predict_scene(get_model(), image)
    mask = prob > threshold
    base = mndwi(image) > 0
    rgb = rgb_preview(image)

    metrics = {
        'height': int(image.shape[0]), 'width': int(image.shape[1]),
        'water_percentage': round(float(mask.mean() * 100), 3),
        'water_area_km2': round(float(mask.sum() * PIXEL_AREA_KM2), 3),
        'mean_confidence': round(float(np.mean(np.where(mask, prob, 1 - prob))), 4),
        'mndwi_water_percentage': round(float(base.mean() * 100), 3),
        'agreement_with_mndwi': round(float(np.mean(mask == base)), 4),
        'processing_seconds': round(time.time() - t0, 2),
    }
    if truth is not None:
        metrics['water_iou'] = round(iou(mask, truth), 4)
        metrics['mndwi_water_iou'] = round(iou(base, truth), 4)

    result = {
        'status': 'success',
        'filename': filename,
        'metrics': metrics,
        'rgb': _png_b64(rgb),
        'mask': _png_b64((mask * 255).astype(np.uint8)),
        'overlay': _png_b64(overlay(rgb, mask)),
        'mndwi_mask': _png_b64((base * 255).astype(np.uint8)),
    }
    return result, {'rgb': rgb, 'mask': mask, 'overlay': overlay(rgb, mask)}


def save_outputs(arrays, folder, stem):
    """Write PNGs for the history view; returns their paths."""
    os.makedirs(folder, exist_ok=True)
    paths = {}
    for key in ('rgb', 'mask', 'overlay'):
        arr = arrays[key] if key != 'mask' else (arrays['mask'] * 255).astype(np.uint8)
        p = os.path.join(folder, f'{stem}_{key}.png')
        Image.fromarray(arr).save(p)
        paths[key] = p
    return paths


def record_prediction(db, filename, size, paths, metrics):
    from models.database import Prediction
    rec = Prediction(
        filename=filename, file_type=os.path.splitext(filename)[1].lower() or '.tif', file_size=size,
        input_image_path=paths['rgb'], prediction_path=paths['mask'], overlay_path=paths['overlay'],
        input_height=metrics['height'], input_width=metrics['width'], input_channels=NUM_BANDS,
        water_percentage=metrics['water_percentage'], water_area_km2=metrics['water_area_km2'],
        mean_confidence=metrics['mean_confidence'], water_iou=metrics.get('water_iou'),
        processing_time=metrics['processing_seconds'])
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec
