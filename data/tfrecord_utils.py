"""
TFRecord utilities for DeepWaterNet
"""

import os
import tensorflow as tf
import numpy as np
from config.config import *
from data.preprocessing import read_tiff
from data.augmentation import img_aug  # Assuming augmentation is defined here

def _bytes_feature(value):
    """Convert value to bytes feature"""
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _int64_feature(value):
    """Returns an int64_list from a bool / enum / int / uint or list thereof."""
    if isinstance(value, np.ndarray):
        value = value.flatten().tolist()
    elif not isinstance(value, (list, tuple)):
        value = [value]
    return tf.train.Feature(int64_list=tf.train.Int64List(value=value))

def image_example(image, mask):
    """
    Create a TFRecord example from image and mask
    
    Args:
        image (np.ndarray): Input image array
        mask (np.ndarray): Ground truth mask
        
    Returns:
        tf.train.Example: TFRecord example
    """
    feature = {
        'image': _bytes_feature(image.tobytes()),
        'mask': _bytes_feature(mask.tobytes()),
        'image_shape': _bytes_feature(tf.io.serialize_tensor(tf.shape(image))),
        'mask_shape': _bytes_feature(tf.io.serialize_tensor(tf.shape(mask)))
    }
    
    return tf.train.Example(features=tf.train.Features(feature=feature))

def write_tfrecord(image_paths, mask_paths, tfrecord_path, augment=False):
    """Write TFRecord file from image and mask paths."""
    with tf.io.TFRecordWriter(tfrecord_path) as writer:
        for img_path, mask_path in zip(image_paths, mask_paths):
            # Read image and mask
            image, _ = read_tiff(img_path)
            mask, _ = read_tiff(mask_path)

            # Binarize mask: all values > 0 become 1.0, else 0.0
            mask = (mask > 0).astype(np.float32)

            # Ensure mask has channel dimension
            if len(mask.shape) == 2:
                mask = np.expand_dims(mask, axis=-1)

            # Ensure image has exactly 6 channels
            if image.shape[-1] > 6:
                image = image[..., :6]
            elif image.shape[-1] < 6:
                padding = np.zeros((*image.shape[:-1], 6 - image.shape[-1]), dtype=image.dtype)
                image = np.concatenate([image, padding], axis=-1)

            # Augmentation (if enabled)
            if augment:
                image, mask = img_aug(image, mask)

            # Resize to fixed size
            TARGET_HEIGHT = 512
            TARGET_WIDTH = 512
            image = tf.image.resize(image, [TARGET_HEIGHT, TARGET_WIDTH], method='bilinear')
            mask = tf.image.resize(mask, [TARGET_HEIGHT, TARGET_WIDTH], method='nearest')

            # Create feature dictionary
            feature = {
                'image': _bytes_feature(image.numpy().tobytes()),
                'mask': _bytes_feature(mask.numpy().tobytes()),
                'image_shape': _int64_feature(list(image.shape)),
                'mask_shape': _int64_feature(list(mask.shape))
            }

            # Create example and write to TFRecord
            example = tf.train.Example(features=tf.train.Features(feature=feature))
            writer.write(example.SerializeToString())

def get_sorted_file_paths(directory):
    return sorted([os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.tif')])

def generate_tfrecords(dataset_root):
    os.makedirs(TF_RECORD_DIR, exist_ok=True)
    train_scene_dir = os.path.join(dataset_root, 'tra_scene')
    train_truth_dir = os.path.join(dataset_root, 'tra_truth')
    val_scene_dir = os.path.join(dataset_root, 'val_scene')
    val_truth_dir = os.path.join(dataset_root, 'val_truth')
    train_image_paths = get_sorted_file_paths(train_scene_dir)
    train_mask_paths = get_sorted_file_paths(train_truth_dir)
    val_image_paths = get_sorted_file_paths(val_scene_dir)
    val_mask_paths = get_sorted_file_paths(val_truth_dir)
    write_tfrecord(train_image_paths, train_mask_paths, os.path.join(TF_RECORD_DIR, TRAIN_SCENE_RECORD), augment=True)
    write_tfrecord(val_image_paths, val_mask_paths, os.path.join(TF_RECORD_DIR, VAL_SCENE_RECORD), augment=False)

def parse_tfrecord(example_proto):
    """
    Parse TFRecord example
    
    Args:
        example_proto (tf.train.Example): TFRecord example
        
    Returns:
        tuple: (image, mask)
    """
    feature_description = {
        'image': tf.io.FixedLenFeature([], tf.string),
        'mask': tf.io.FixedLenFeature([], tf.string),
        'image_shape': tf.io.FixedLenFeature([3], tf.int64),
        'mask_shape': tf.io.FixedLenFeature([3], tf.int64)
    }
    
    features = tf.io.parse_single_example(example_proto, feature_description)
    
    image_shape = features['image_shape']
    mask_shape = features['mask_shape']
    
    # Decode image and mask
    image = tf.io.decode_raw(features['image'], tf.float32)
    mask = tf.io.decode_raw(features['mask'], tf.float32)
    
    # Reshape to original dimensions
    image = tf.reshape(image, image_shape)
    mask = tf.reshape(mask, mask_shape)
    
    return image, mask

def create_tfrecord_dataset(tfrecord_path, batch_size=BATCH_SIZE, is_training=True):
    """
    Create a TensorFlow dataset from TFRecord file
    
    Args:
        tfrecord_path (str): Path to TFRecord file
        batch_size (int): Batch size for the dataset
        is_training (bool): Whether this is for training
        
    Returns:
        tf.data.Dataset: Prepared dataset
    """
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_tfrecord, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_training:
        dataset = dataset.shuffle(BUFFER_SIZE)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset 