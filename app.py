"""
Flask application for DeepWaterNet frontend
"""

import os
import time
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from utils.prediction import get_prediction_api
from models.database import get_db, Prediction
from config.config import *
from flask_cors import CORS
import tensorflow as tf
from models.deepwaternet import DeepWaterNet
from utils.preprocessing import preprocess_image
from utils.postprocessing import postprocess_mask
import numpy as np
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
PREDICTION_FOLDER = 'static/predictions'
ALLOWED_EXTENSIONS = {'.tif', '.jpg', '.jpeg', '.png'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PREDICTION_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PREDICTION_FOLDER'] = PREDICTION_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Load model
model = DeepWaterNet()
model.load_weights('checkpoints/final_model.weights.h5')

def allowed_file(filename):
    """Check if file extension is allowed"""
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    try:
        # Read and preprocess image
        img = Image.open(file.stream)
        img_array = np.array(img)
        preprocessed_img = preprocess_image(img_array)
        
        # Predict
        pred_mask = model.predict(preprocessed_img)
        postprocessed_mask = postprocess_mask(pred_mask[0])
        
        # Convert mask to base64
        mask_img = Image.fromarray((postprocessed_mask * 255).astype(np.uint8))
        buffered = BytesIO()
        mask_img.save(buffered, format="PNG")
        mask_b64 = base64.b64encode(buffered.getvalue()).decode()
        
        # Calculate metrics
        metrics = {
            'water_percentage': float(np.mean(postprocessed_mask) * 100),
            'confidence': float(np.max(pred_mask[0]))
        }
        
            return jsonify({
            'mask': mask_b64,
            'metrics': metrics
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predictions', methods=['GET'])
def get_predictions():
    """Get list of predictions"""
    try:
        db = next(get_db())
        predictions = db.query(Prediction).order_by(Prediction.upload_time.desc()).all()
        
        return jsonify({
            'status': 'success',
            'predictions': [pred.to_dict() for pred in predictions]
        })
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)})

@app.route('/predictions/<int:prediction_id>', methods=['GET'])
def get_prediction(prediction_id):
    """Get specific prediction details"""
    try:
        db = next(get_db())
        prediction = db.query(Prediction).filter(Prediction.id == prediction_id).first()
        
        if prediction is None:
            return jsonify({'status': 'error', 'error': 'Prediction not found'})
        
        return jsonify({
            'status': 'success',
            'prediction': prediction.to_dict()
        })
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)})

@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('static', filename)

if __name__ == '__main__':
    # Use environment variable for port in production
    port = int(os.environ.get('PORT', 5001))
    # Only use debug mode in development
    debug = os.environ.get('FLASK_ENV') == 'development'
    app.run(host='0.0.0.0', port=port, debug=debug) 