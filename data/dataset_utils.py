"""
Dataset utilities for DeepWaterNet
"""

import os
import numpy as np
import tensorflow as tf
from osgeo import gdal
from config.config import *
from data.preprocessing import read_tiff

def connect_dset_s2(dataset_path):
    """
    Connect to dset-s2 dataset and prepare it for training
    
    Args:
        dataset_path (str): Path to dset-s2 dataset
        
    Returns:
        tuple: (train_image_paths, train_mask_paths, val_image_paths, val_mask_paths)
    """
    # Create train and validation directories if they don't exist
    os.makedirs(TRAIN_SCENE_DIR, exist_ok=True)
    os.makedirs(TRAIN_TRUTH_DIR, exist_ok=True)
    os.makedirs(VAL_SCENE_DIR, exist_ok=True)
    os.makedirs(VAL_TRUTH_DIR, exist_ok=True)
    
    # Get image and mask paths
    train_scene_dir = os.path.join(dataset_path, 'tra_scene')
    train_truth_dir = os.path.join(dataset_path, 'tra_truth')
    val_scene_dir = os.path.join(dataset_path, 'val_scene')
    val_truth_dir = os.path.join(dataset_path, 'val_truth')
    
    # Process training data
    train_image_paths = []
    train_mask_paths = []
    
    for image_file in os.listdir(train_scene_dir):
        if image_file.endswith('.tif'):
            # Get corresponding mask file
            # Convert from: S2A_L2A_20190125_N0211_R034_6Bands_S1.tif
            # To: S2A_L2A_20190125_N0211_R034_S1_Truth.tif
            mask_file = image_file.replace('_6Bands_', '_').replace('.tif', '_Truth.tif')
            
            image_path = os.path.join(train_scene_dir, image_file)
            mask_path = os.path.join(train_truth_dir, mask_file)
            
            if os.path.exists(mask_path):
                # Copy files to train directories
                train_image_path = os.path.join(TRAIN_SCENE_DIR, image_file)
                train_mask_path = os.path.join(TRAIN_TRUTH_DIR, mask_file)
                
                # Use GDAL to copy files with geospatial information
                src_image = gdal.Open(image_path)
                src_mask = gdal.Open(mask_path)
                
                if src_image and src_mask:
                    # Copy image
                    driver = gdal.GetDriverByName('GTiff')
                    dst_image = driver.CreateCopy(train_image_path, src_image)
                    dst_image = None
                    
                    # Copy mask
                    dst_mask = driver.CreateCopy(train_mask_path, src_mask)
                    dst_mask = None
                    
                    train_image_paths.append(train_image_path)
                    train_mask_paths.append(train_mask_path)
    
    # Process validation data
    val_image_paths = []
    val_mask_paths = []
    
    for image_file in os.listdir(val_scene_dir):
        if image_file.endswith('.tif'):
            # Get corresponding mask file
            mask_file = image_file.replace('_6Bands_', '_').replace('.tif', '_Truth.tif')
            
            image_path = os.path.join(val_scene_dir, image_file)
            mask_path = os.path.join(val_truth_dir, mask_file)
            
            if os.path.exists(mask_path):
                # Copy files to validation directories
                val_image_path = os.path.join(VAL_SCENE_DIR, image_file)
                val_mask_path = os.path.join(VAL_TRUTH_DIR, mask_file)
                
                # Use GDAL to copy files with geospatial information
                src_image = gdal.Open(image_path)
                src_mask = gdal.Open(mask_path)
                
                if src_image and src_mask:
                    # Copy image
                    driver = gdal.GetDriverByName('GTiff')
                    dst_image = driver.CreateCopy(val_image_path, src_image)
                    dst_image = None
                    
                    # Copy mask
                    dst_mask = driver.CreateCopy(val_mask_path, src_mask)
                    dst_mask = None
                    
                    val_image_paths.append(val_image_path)
                    val_mask_paths.append(val_mask_path)
    
    print(f"Processed {len(train_image_paths)} training scenes and {len(val_image_paths)} validation scenes")
    
    return train_image_paths, train_mask_paths, val_image_paths, val_mask_paths

def verify_dataset():
    """
    Verify the dataset structure and data integrity
    
    Returns:
        bool: True if dataset is valid, False otherwise
    """
    # Check if directories exist
    if not all(os.path.exists(d) for d in [TRAIN_SCENE_DIR, TRAIN_TRUTH_DIR, VAL_SCENE_DIR, VAL_TRUTH_DIR]):
        print("Error: Dataset directories not found")
        return False
    
    # Check if files exist
    train_images = os.listdir(TRAIN_SCENE_DIR)
    train_masks = os.listdir(TRAIN_TRUTH_DIR)
    val_images = os.listdir(VAL_SCENE_DIR)
    val_masks = os.listdir(VAL_TRUTH_DIR)
    
    if not train_images or not train_masks or not val_images or not val_masks:
        print("Error: No files found in dataset directories")
        return False
    
    # Verify file pairs
    for img in train_images:
        mask = img.replace('_6Bands_', '_').replace('.tif', '_Truth.tif')
        if mask not in train_masks:
            print(f"Error: Missing mask for {img}")
            return False
    
    for img in val_images:
        mask = img.replace('_6Bands_', '_').replace('.tif', '_Truth.tif')
        if mask not in val_masks:
            print(f"Error: Missing mask for {img}")
            return False
    
    print("Dataset verification successful")
    return True 

def image_example(image, mask):
    feature = {
        'image': _bytes_feature(image.tobytes()),
        'mask': _bytes_feature(mask.tobytes()),
        'image_shape': _bytes_feature(tf.io.serialize_tensor(tf.shape(image))),
        'mask_shape': _bytes_feature(tf.io.serialize_tensor(tf.shape(mask)))
    }
    return tf.train.Example(features=tf.train.Features(feature=feature)) 