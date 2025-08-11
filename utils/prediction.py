"""
Prediction utilities for DeepWaterNet frontend integration
"""

import os
import numpy as np
import tensorflow as tf
from osgeo import gdal
from PIL import Image
from models.deepwaternet import DeepWaterNet
from config.config import *

def load_model(model_path):
    """
    Load the trained model
    
    Args:
        model_path (str): Path to the saved model (.h5 file)
        
    Returns:
        DeepWaterNet: Loaded model
    """
    model = DeepWaterNet()
    model.load_weights(model_path)
    return model

def load_tif_image(tif_path):
    """
    Load and preprocess a .tif image
    
    Args:
        tif_path (str): Path to the .tif file
        
    Returns:
        np.ndarray: Preprocessed image array
    """
    # Open the .tif file
    dataset = gdal.Open(tif_path)
    if dataset is None:
        raise ValueError(f"Could not open .tif file: {tif_path}")
    
    # Read all bands
    image = dataset.ReadAsArray()
    dataset = None  # Close the dataset
    
    # Transpose to (height, width, channels)
    image = np.transpose(image, (1, 2, 0))
    
    # Normalize to [0, 1]
    image = image.astype(np.float32) / 10000.0  # Sentinel-2 scaling factor
    
    # Ensure correct number of bands
    if image.shape[-1] != NUM_BANDS:
        raise ValueError(f"Expected {NUM_BANDS} bands, got {image.shape[-1]}")
    
    return image

def load_regular_image(image_path):
    """
    Load and preprocess a regular image (jpg, png, etc.)
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        np.ndarray: Preprocessed image array
    """
    # Open image
    image = Image.open(image_path)
    image = np.array(image)
    
    # Convert to float and normalize
    image = image.astype(np.float32) / 255.0
    
    # If grayscale, convert to RGB
    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 4:  # RGBA
        image = image[..., :3]
    
    # Resize to model input size
    image = tf.image.resize(image, (PATCH_SIZE, PATCH_SIZE))
    
    # Convert to 6 channels by repeating RGB bands
    image = np.repeat(image, 2, axis=-1)
    
    return image

def preprocess_for_inference(image, patch_size=PATCH_SIZE):
    """
    Preprocess an in-memory image (numpy array or PIL Image) for model inference.
    - Normalizes to [0, 1]
    - Resizes to model input size
    - Converts to 6 channels if needed
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    image = image.astype(np.float32) / 255.0
    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 4:
        image = image[..., :3]
    image = tf.image.resize(image, (patch_size, patch_size)).numpy()
    if image.shape[-1] == 3:
        image = np.repeat(image, 2, axis=-1)
    image = np.expand_dims(image, axis=0)
    return image

def predict_image(model, image_path, output_path=None):
    """
    Make prediction on an image
    
    Args:
        model (DeepWaterNet): Loaded model
        image_path (str): Path to input image (.tif or regular image)
        output_path (str, optional): Path to save prediction mask
        
    Returns:
        tuple: (input_image, prediction_mask)
    """
    # Load and preprocess image
    if image_path.lower().endswith('.tif'):
        image = load_tif_image(image_path)
    else:
        image = load_regular_image(image_path)
    
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    
    # Make prediction
    prediction = model(image, training=False)
    prediction = prediction[0, ..., 0].numpy()  # Remove batch dimension and channel
    
    # Save prediction if output path is provided
    if output_path:
        # Convert to uint8
        prediction_mask = (prediction > 0.5).astype(np.uint8) * 255
        
        # Save as PNG
        Image.fromarray(prediction_mask).save(output_path)
    
    return image[0], prediction

def get_prediction_api(model_path, image_path, output_path=None):
    """
    API function for frontend integration
    
    Args:
        model_path (str): Path to the saved model (.h5 file)
        image_path (str): Path to input image (.tif or regular image)
        output_path (str, optional): Path to save prediction mask
        
    Returns:
        dict: Dictionary containing prediction results and metadata
    """
    try:
        # Load model
        model = load_model(model_path)
        
        # Make prediction
        input_image, prediction = predict_image(model, image_path, output_path)
        
        # Prepare response
        response = {
            'status': 'success',
            'input_shape': input_image.shape,
            'prediction_shape': prediction.shape,
            'prediction_min': float(prediction.min()),
            'prediction_max': float(prediction.max()),
            'prediction_mean': float(prediction.mean()),
            'output_path': output_path if output_path else None
        }
        
        return response
        
    except Exception as e:
        return {
            'status': 'error',
            'error': str(e)
        } 