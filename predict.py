"""
Prediction script for DeepWaterNet
"""

import os
import argparse
import numpy as np
import tensorflow as tf
try:
    from osgeo import gdal
except ImportError:
    gdal = None
from data.preprocessing import read_tiff
from data.scene_dataset import predict_scene
from models.deepwaternet import DeepWaterNet
from utils.visualization import visualize_prediction
from config.config import *

def load_model(checkpoint_path):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path (str): Path to model checkpoint
        
    Returns:
        DeepWaterNet: Loaded model
    """
    model = DeepWaterNet()
    model(tf.zeros((1, EVAL_TILE, EVAL_TILE, NUM_BANDS)))  # build before loading weights
    model.load_weights(checkpoint_path)
    return model

def predict_image(model, image_path, output_path=None, visualize=True):
    """
    Predict water mask for a single image
    
    Args:
        model: Trained model
        image_path (str): Path to input image
        output_path (str, optional): Path to save prediction
        visualize (bool): Whether to visualize prediction
        
    Returns:
        np.ndarray: Predicted water mask
    """
    # Read image as (H, W, 6) reflectance and predict the full scene at native resolution
    image, _ = read_tiff(image_path)
    prediction = predict_scene(model, image)
    image = image[None]

    # Save prediction if output path is provided
    if output_path and gdal is None:
        import tifffile
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        tifffile.imwrite(output_path, prediction.astype(np.float32))
    elif output_path:
        dataset = gdal.Open(image_path)
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        # Create output dataset
        driver = gdal.GetDriverByName('GTiff')
        out_dataset = driver.Create(
            output_path,
            dataset.RasterXSize,
            dataset.RasterYSize,
            1,
            gdal.GDT_Float32
        )
        
        # Set geotransform and projection
        out_dataset.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset.SetProjection(dataset.GetProjection())
        
        # Write prediction
        out_dataset.GetRasterBand(1).WriteArray(prediction)
        out_dataset = None
    
    # Visualize prediction
    if visualize:
        visualize_prediction(
            image[0],
            None,  # No ground truth available
            prediction,
            save_path=output_path.replace('.tif', '.png') if output_path else None
        )
    
    return prediction

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Predict water masks using DeepWaterNet')
    parser.add_argument('--input_path', required=True, help='Path to input image')
    parser.add_argument('--output_path', help='Path to save prediction')
    parser.add_argument('--checkpoint_path', default=os.path.join(CHECKPOINT_DIR, 'run', 'best.weights.h5'),
                      help='Path to model checkpoint')
    parser.add_argument('--no_visualize', action='store_true', help='Disable visualization')
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.checkpoint_path)
    
    # Predict
    predict_image(
        model,
        args.input_path,
        args.output_path,
        visualize=not args.no_visualize
    )

if __name__ == '__main__':
    main() 