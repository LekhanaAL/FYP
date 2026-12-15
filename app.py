"""
Flask web app for DeepWaterNet (serves the HTML UI and the JSON API).

  python app.py            # http://localhost:5001

POST /predict   multipart: image=<6-band Sentinel-2 GeoTIFF>, optional truth=<mask GeoTIFF>
GET  /predictions, /predictions/<id>, /health
"""

import os
import uuid

from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from models.database import Prediction, SessionLocal
from utils import inference

app = Flask(__name__)
CORS(app)

PREDICTION_FOLDER = os.path.join('static', 'predictions')
os.makedirs(PREDICTION_FOLDER, exist_ok=True)
app.config['MAX_CONTENT_LENGTH'] = int(os.environ.get('MAX_UPLOAD_MB', 200)) * 1024 * 1024


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    try:
        inference.get_model()
        return jsonify({'status': 'ok', 'weights': inference.WEIGHTS_PATH})
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)}), 503


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('image') or request.files.get('file')
    if file is None or file.filename == '':
        return jsonify({'status': 'error', 'error': 'No image provided (form field "image").'}), 400
    truth = request.files.get('truth')
    filename = secure_filename(file.filename) or 'upload.tif'
    data = file.read()
    try:
        result, arrays = inference.run(data, filename, truth.read() if truth and truth.filename else None)
    except inference.InputError as e:
        return jsonify({'status': 'error', 'error': str(e)}), 400
    except Exception as e:
        app.logger.exception('prediction failed')
        return jsonify({'status': 'error', 'error': f'Prediction failed: {e}'}), 500

    try:
        paths = inference.save_outputs(arrays, PREDICTION_FOLDER, uuid.uuid4().hex[:12])
        db = SessionLocal()
        try:
            rec = inference.record_prediction(db, filename, len(data), paths, result['metrics'])
            result['id'] = rec.id
        finally:
            db.close()
    except Exception:
        app.logger.exception('could not save prediction history')  # prediction itself still returned
    return jsonify(result)


@app.route('/predictions')
def get_predictions():
    db = SessionLocal()
    try:
        rows = db.query(Prediction).order_by(Prediction.upload_time.desc()).limit(100).all()
        return jsonify({'status': 'success', 'predictions': [r.to_dict() for r in rows]})
    finally:
        db.close()


@app.route('/predictions/<int:prediction_id>')
def get_prediction(prediction_id):
    db = SessionLocal()
    try:
        rec = db.get(Prediction, prediction_id)
        if rec is None:
            return jsonify({'status': 'error', 'error': 'Prediction not found'}), 404
        return jsonify({'status': 'success', 'prediction': rec.to_dict()})
    finally:
        db.close()


@app.errorhandler(413)
def too_large(_):
    return jsonify({'status': 'error', 'error': 'File is too large.'}), 413


@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port, debug=os.environ.get('FLASK_ENV') == 'development')
