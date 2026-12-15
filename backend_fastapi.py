"""
FastAPI backend for DeepWaterNet (same API contract as app.py).

  uvicorn backend_fastapi:app --port 8000      # docs at http://localhost:8000/docs
"""

import os
import uuid
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from models.database import Prediction, SessionLocal
from utils import inference

app = FastAPI(title="DeepWaterNet API",
              description="Surface-water segmentation for 6-band Sentinel-2 GeoTIFFs")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
                   allow_methods=["*"], allow_headers=["*"])

PREDICTION_FOLDER = os.path.join('static', 'predictions')
os.makedirs(PREDICTION_FOLDER, exist_ok=True)


@app.get("/health")
def health():
    try:
        inference.get_model()
        return {'status': 'ok', 'weights': inference.WEIGHTS_PATH}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/predict")
async def predict(image: UploadFile = File(...), truth: Optional[UploadFile] = File(None)):
    data = await image.read()
    truth_data = await truth.read() if truth is not None and truth.filename else None
    filename = os.path.basename(image.filename or 'upload.tif')
    try:
        # model inference is CPU-bound: keep it off the event loop
        result, arrays = await run_in_threadpool(inference.run, data, filename, truth_data)
    except inference.InputError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Prediction failed: {e}')

    try:
        paths = inference.save_outputs(arrays, PREDICTION_FOLDER, uuid.uuid4().hex[:12])
        db = SessionLocal()
        try:
            result['id'] = inference.record_prediction(db, filename, len(data), paths, result['metrics']).id
        finally:
            db.close()
    except Exception:
        pass  # history is best-effort; the prediction is still returned
    return result


@app.get("/predictions")
def get_predictions():
    db = SessionLocal()
    try:
        rows = db.query(Prediction).order_by(Prediction.upload_time.desc()).limit(100).all()
        return {'status': 'success', 'predictions': [r.to_dict() for r in rows]}
    finally:
        db.close()


@app.get("/predictions/{prediction_id}")
def get_prediction(prediction_id: int):
    db = SessionLocal()
    try:
        rec = db.get(Prediction, prediction_id)
        if rec is None:
            raise HTTPException(status_code=404, detail='Prediction not found')
        return {'status': 'success', 'prediction': rec.to_dict()}
    finally:
        db.close()


app.mount("/static", StaticFiles(directory="static"), name="static")
