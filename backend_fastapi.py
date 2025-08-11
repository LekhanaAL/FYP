from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from io import BytesIO
import base64
import os

from models.deepwaternet import DeepWaterNet
from data.preprocessing import preprocess_image
from utils.postprocessing import postprocess_mask
from models.database import get_db, Prediction
from utils.prediction import preprocess_for_inference

app = FastAPI(title="DeepWaterNet API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = 'static/uploads'
PREDICTION_FOLDER = 'static/predictions'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PREDICTION_FOLDER, exist_ok=True)

model = DeepWaterNet()
model.load_weights('checkpoints/final_model.weights.h5')

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        contents = await image.read()
        img = Image.open(BytesIO(contents))
        preprocessed_img = preprocess_for_inference(img)
        pred_mask = model.predict(preprocessed_img)
        postprocessed_mask = postprocess_mask(pred_mask[0])
        mask_img = Image.fromarray((postprocessed_mask * 255).astype(np.uint8))
        buffered = BytesIO()
        mask_img.save(buffered, format="PNG")
        mask_b64 = base64.b64encode(buffered.getvalue()).decode()
        metrics = {
            'water_percentage': float(np.mean(postprocessed_mask) * 100),
            'confidence': float(np.max(pred_mask[0]))
        }
        return JSONResponse({
            'mask': mask_b64,
            'metrics': metrics
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/predictions")
def get_predictions(db=Depends(get_db)):
    predictions = db.query(Prediction).order_by(Prediction.upload_time.desc()).all()
    return {
        'status': 'success',
        'predictions': [pred.to_dict() for pred in predictions]
    }

app.mount("/static", StaticFiles(directory="static"), name="static")