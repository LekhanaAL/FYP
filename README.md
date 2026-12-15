# DeepWaterNet

Surface-water segmentation for Sentinel-2 imagery: a MobileNetV2-style encoder with an ASPP decoder, trained on six spectral bands. It includes training and evaluation scripts, a Flask web app, a FastAPI backend, a Streamlit dashboard and a React frontend.

![Web app](docs/web_app.png)

## Results

These scores come from a single evaluation on the 31 scenes in `val_scene`. Those scenes were not used for training or for choosing the checkpoint. Scenes are processed whole, at their native 10 m resolution, with a 0.5 threshold.

| Method | Water IoU (pooled) | Water IoU (per-scene mean) | Mean IoU | F1 | Accuracy |
|---|---|---|---|---|---|
| **DeepWaterNet** (6.8M params) | **0.956** | **0.916** | **0.972** | **0.977** | **0.991** |
| MNDWI > 0 baseline | 0.832 | 0.748 | 0.894 | 0.909 | 0.964 |

- **Water IoU** = TP / (TP + FP + FN) for the water class. **Pooled** counts every test pixel together; **per-scene mean** averages each scene's score.
- **Mean IoU** is the average of the water IoU and the non-water IoU (the Keras `BinaryIoU` default).
- DeepWaterNet beats MNDWI on 28 of the 31 test scenes. The weakest scene scores 0.71.
- **Split:** the 64 training scenes are divided into 56 for training and 8 for checkpoint selection. The 31 test scenes are never touched until the final evaluation, and no satellite acquisition appears in both the training and test sets.
- These results come from a single training run (seed 42) on CPU.
- Per-scene scores are in `evaluation_results/test_metrics.json`. The training log and curves are in `checkpoints/run/`.

![Training curves](docs/training_history.png)

## Dataset

This project uses the **Earth Surface Water Dataset** (`dset-s2`): 95 Sentinel-2 L2A scenes from around the world, split into 64 training and 31 validation scenes. Each scene has six bands, B2, B3, B4, B8, B11 and B12, at 10 m. The dataset is available on [Zenodo](https://zenodo.org/records/5205674) under CC BY 4.0. If you use it, cite:

> Xin Luo, Xiaohua Tong, Zhongwen Hu. *An applicable and automatic method for earth surface water mapping based on multispectral images.* International Journal of Applied Earth Observation and Geoinformation, 103, 102472 (2021). https://doi.org/10.1016/j.jag.2021.102472

The same paper introduces WatNet, a DeepLabv3+ / MobileNetV2 model for this task, which is a useful reference point for this architecture.

Expected layout:

```
data/dset-s2/
├── tra_scene/  tra_truth/   # 64 training scenes and masks
└── val_scene/  val_truth/   # 31 scenes, used here as the held-out test set
```

## Installation

```bash
git clone https://github.com/LekhanaAL/FYP.git
cd FYP
git lfs pull                       # downloads checkpoints/run/best.weights.h5
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+ and TensorFlow 2.16+ (Keras 3). GDAL is optional: without it, GeoTIFFs are read with `tifffile`.

## Train and evaluate

```bash
python train.py --dataset_path data/dset-s2 --epochs 25        # ~95 min on a 2-core CPU; resumable with --resume
python evaluate.py --weights checkpoints/run/best.weights.h5 --dataset_path data/dset-s2
python predict.py --input_path scene.tif --output_path out/water_prob.tif
```

Training uses random 256×256 crops with flips, rotations and noise, a BCE + Dice loss, and Adam with a cosine learning-rate decay. Evaluation and prediction run on the whole scene using overlapping 512×512 tiles.

## Web app

All the web apps share one inference module (`utils/inference.py`) and expose the same API.

| Component | Command | URL |
|---|---|---|
| Flask app (HTML UI + API) | `python app.py` | http://localhost:5001 |
| FastAPI backend | `uvicorn backend_fastapi:app --port 8000` | http://localhost:8000/docs |
| Streamlit dashboard | `API_URL=http://localhost:8000 streamlit run streamlit_dashboard.py` | http://localhost:8501 |
| React frontend | `cd frontend && npm install && npm start` (set `REACT_APP_API_URL`) | http://localhost:3000 |

**Input:** a 6-band Sentinel-2 L2A GeoTIFF with bands B2, B3, B4, B8, B11 and B12, either as raw L2A values (scaled by 10,000) or as reflectance. RGB images such as PNG or JPG are rejected with a clear error, because they don't have the near-infrared and short-wave infrared bands the model needs. You can also upload a ground-truth mask to get an IoU score.

**API**

| Method | Path | Description |
|---|---|---|
| `POST` | `/predict` | multipart `image` (scene) and optional `truth` (mask). Returns metrics plus base64 PNGs: `rgb`, `mask`, `overlay`, `mndwi_mask` |
| `GET` | `/predictions` | the 100 most recent predictions (stored in SQLite, or any `DATABASE_URL`) |
| `GET` | `/predictions/<id>` | a single prediction |
| `GET` | `/health` | checks that the model weights load |

The returned metrics are: water cover (%), water area (km², based on 10 m pixels), mean confidence, MNDWI water cover and pixel agreement with MNDWI, and, when a truth mask is uploaded, water IoU for the model and for MNDWI.

Configuration is through environment variables: `MODEL_WEIGHTS`, `DATABASE_URL`, `MAX_UPLOAD_MB` (default 200), `MAX_PIXELS` and `CORS_ORIGINS`. For deployment, the `Procfile` runs gunicorn with a single worker, so only one copy of the model is loaded.

## Project structure

```
├── config/config.py          # hyperparameters, band positions, paths
├── data/
│   ├── preprocessing.py      # GeoTIFF reading (bands-last, reflectance scaling)
│   ├── scene_dataset.py      # scene loading, patch sampling, tiled inference, MNDWI
│   └── tfrecord_utils.py     # legacy TFRecord path
├── models/
│   ├── encoder.py            # MobileNetV2-style inverted residual encoder
│   ├── decoder.py            # ASPP + upsampling with resolution-matched skips
│   ├── deepwaternet.py       # model, BCE + Dice loss, metrics
│   └── database.py           # prediction history (SQLAlchemy)
├── utils/inference.py        # shared inference service for the web apps
├── train.py  evaluate.py  predict.py
├── app.py  backend_fastapi.py  streamlit_dashboard.py
├── templates/index.html      # Flask UI
├── frontend/                 # React UI
├── checkpoints/run/          # best weights (LFS), training history and split
└── evaluation_results/       # test metrics
```

## Changelog: fixes in this version

**Model and training**
1. **Band axis:** GDAL returns arrays as `(bands, H, W)`, and the code never transposed them. As a result, `image[..., :6]` kept the first 6 pixel columns rather than the 6 bands.
2. **Masks** were divided by 10000 as if they were reflectance values.
3. **BatchNorm:** blocks stored in plain Python lists never updated their moving statistics, so the model failed at inference (`training=False`). BatchNorm momentum was also lowered to 0.9.
4. **Decoder skips** now combine encoder features at the matching resolution. Before, only the deepest 1/16-resolution maps were used.
5. **No whole-scene resizing:** scenes were previously squashed to 512×512 for both training and evaluation.
6. **Held-out evaluation:** the test scenes are no longer used to choose the checkpoint.
7. **Logging:** the validation and training metrics were written into the same curve, and `train.py` had an IndentationError.
8. **Loss:** switched to BCE + Dice, because water is only about 20% of the pixels.
9. **`RGB_INDICES`** used Sentinel-2 band numbers as array positions.

**Web apps**
10. `app.py` had a syntax error and imported a module that doesn't exist (`utils.preprocessing`).
11. RGB uploads were turned into 6 fake bands by repeating the RGB channels and resized to 512×512, so the predicted masks were meaningless. The apps now take only real 6-band GeoTIFFs and run on the full scene.
12. The React app posted the field `file` to a hard-coded URL, while the backend expected `image`. The HTML page also read response fields the API never returned.
13. The apps loaded a weights file that didn't exist. The model is now loaded once and checked through `/health`.
14. Prediction history now stores useful metrics and image paths. It uses a new table, `predictions_v2`.
15. Requirements were updated for TensorFlow 2.16+ and Python 3.11. Stray `node_modules/`, the SQLite database and log files were removed from the repository.

## License

The dataset is released under CC BY 4.0 (Luo et al., 2021). This repository does not have a license for the code yet.
