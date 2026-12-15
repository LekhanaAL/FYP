"""
Data preprocessing utilities for DeepWaterNet
"""

import os
import numpy as np
import tensorflow as tf
try:
    from osgeo import gdal
except ImportError:  # GDAL is hard to install on some machines; tifffile reads these GeoTIFFs too
    gdal = None
    import tifffile
from config.config import *

def read_tiff(file_path, is_mask=False):
    """
    Read a GeoTIFF and return (array, metadata).

    Returns images as (H, W, C) float32 reflectance in [0, 1] and masks as (H, W) uint8 {0, 1}.

    FIX: GDAL's ReadAsArray() returns (bands, H, W). The old code never transposed it,
    so every downstream `image[..., :6]` kept the first 6 *pixel columns* instead of
    the 6 bands, and masks were divided by 10000 like reflectance.
    """
    metadata = {}
    if gdal is not None:
        dataset = gdal.Open(file_path)
        if dataset is None:
            raise ValueError(f"Could not open file: {file_path}")
        array = dataset.ReadAsArray()
        srs = dataset.GetSpatialRef()
        metadata = {
            'geoextent': dataset.GetGeoTransform(),
            'projection': dataset.GetProjection(),
            'epsg': srs.GetAttrValue('AUTHORITY', 1) if srs is not None else None,
        }
    else:
        array = tifffile.imread(file_path)

    if is_mask:
        return (array > 0).astype(np.uint8), metadata

    if array.ndim == 3 and array.shape[0] == NUM_BANDS:   # (C, H, W) -> (H, W, C)
        array = np.transpose(array, (1, 2, 0))
    image = np.clip(array.astype(np.float32) / 10000.0, 0, 1)
    return image, metadata

def crop_patch(image, mask, patch_size=PATCH_SIZE):
    """
    Randomly crop a patch from the image and mask
    
    Args:
        image (np.ndarray): Input image array
        mask (np.ndarray): Ground truth mask
        patch_size (int): Size of the patch to crop
        
    Returns:
        tuple: (image_patch, mask_patch)
    """
    height, width = image.shape[:2]
    
    # Calculate random starting point
    start_x = np.random.randint(0, width - patch_size)
    start_y = np.random.randint(0, height - patch_size)
    
    # Extract patches
    image_patch = image[start_y:start_y + patch_size, start_x:start_x + patch_size]
    mask_patch = mask[start_y:start_y + patch_size, start_x:start_x + patch_size]
    
    return image_patch, mask_patch

def crop_patches(image, mask, num_patches, patch_size=PATCH_SIZE):
    """
    Generate multiple random patches from the image and mask
    
    Args:
        image (np.ndarray): Input image array
        mask (np.ndarray): Ground truth mask
        num_patches (int): Number of patches to generate
        patch_size (int): Size of the patch to crop
        
    Returns:
        tuple: (image_patches, mask_patches)
    """
    image_patches = []
    mask_patches = []
    
    for _ in range(num_patches):
        img_patch, msk_patch = crop_patch(image, mask, patch_size)
        image_patches.append(img_patch)
        mask_patches.append(msk_patch)
    
    return np.array(image_patches), np.array(mask_patches)

@tf.function
def augment_image(image, mask):
    """
    Apply data augmentation to image and mask
    
    Args:
        image (tf.Tensor): Input image tensor
        mask (tf.Tensor): Ground truth mask tensor
        
    Returns:
        tuple: (augmented_image, augmented_mask)
    """
    # Random horizontal flip
    if tf.random.uniform([]) < AUGMENTATION_PROBABILITY:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)
    
    # Random vertical flip
    if tf.random.uniform([]) < AUGMENTATION_PROBABILITY:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)
    
    # Random rotation
    if tf.random.uniform([]) < AUGMENTATION_PROBABILITY:
        k = tf.random.uniform([], 0, 4, dtype=tf.int32)
        image = tf.image.rot90(image, k=k)
        mask = tf.image.rot90(mask, k=k)
    
    # Add Gaussian noise
    if tf.random.uniform([]) < AUGMENTATION_PROBABILITY:
        noise_std = tf.random.uniform([], NOISE_STD_RANGE[0], NOISE_STD_RANGE[1])
        noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=noise_std)
        image = tf.clip_by_value(image + noise, 0.0, 1.0)
    
    return image, mask

def prepare_dataset(image_paths, mask_paths, batch_size=BATCH_SIZE, is_training=True):
    """
    Prepare a TensorFlow dataset from image and mask paths
    
    Args:
        image_paths (list): List of image file paths
        mask_paths (list): List of mask file paths
        batch_size (int): Batch size for the dataset
        is_training (bool): Whether this is for training
        
    Returns:
        tf.data.Dataset: Prepared dataset
    """
    def load_and_preprocess(image_path, mask_path):
        # Read and preprocess image
        image, _ = read_tiff(image_path)
        mask, _ = read_tiff(mask_path)
        
        # Convert to tensors
        image = tf.convert_to_tensor(image, dtype=tf.float32)
        mask = tf.convert_to_tensor(mask, dtype=tf.float32)
        
        # Apply augmentation if training
        if is_training:
            image, mask = augment_image(image, mask)
        
        return image, mask
    
    # Create dataset
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    dataset = dataset.map(
        lambda x, y: tf.py_function(
            load_and_preprocess,
            [x, y],
            [tf.float32, tf.float32]
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Shuffle and batch
    if is_training:
        dataset = dataset.shuffle(BUFFER_SIZE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset 