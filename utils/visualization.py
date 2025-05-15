"""
Visualization utilities for DeepWaterNet
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from config.config import *

def create_rgb_composite(image):
    """
    Create RGB composite from multispectral image
    
    Args:
        image (np.ndarray): Multispectral image array
        
    Returns:
        np.ndarray: RGB composite
    """
    # Extract RGB bands
    r = image[BAND_INDICES['RED']]
    g = image[BAND_INDICES['GREEN']]
    b = image[BAND_INDICES['BLUE']]
    
    # Stack bands
    rgb = np.stack([r, g, b], axis=-1)
    
    # Normalize to [0, 1]
    rgb = np.clip(rgb, 0, 1)
    
    return rgb

def visualize_prediction(image, true_mask, pred_mask, save_path=None):
    """
    Visualize model prediction alongside input and ground truth
    
    Args:
        image (np.ndarray): Input image
        true_mask (np.ndarray): Ground truth mask
        pred_mask (np.ndarray): Predicted mask
        save_path (str, optional): Path to save visualization
    """
    # Create RGB composite
    rgb = create_rgb_composite(image)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot RGB image
    axes[0].imshow(rgb)
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    # Plot ground truth
    axes[1].imshow(true_mask, cmap='gray')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    # Plot prediction
    axes[2].imshow(pred_mask, cmap='gray')
    axes[2].set_title('Prediction')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_training_history(history, save_path=None):
    """
    Plot training history
    
    Args:
        history (dict): Training history dictionary
        save_path (str, optional): Path to save plot
    """
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    ax1.plot(history['loss'], label='Training Loss')
    ax1.plot(history['val_loss'], label='Validation Loss')
    ax1.set_title('Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Plot metrics
    ax2.plot(history['binary_accuracy'], label='Training Accuracy')
    ax2.plot(history['val_binary_accuracy'], label='Validation Accuracy')
    ax2.plot(history['mean_iou'], label='Training IoU')
    ax2.plot(history['val_mean_iou'], label='Validation IoU')
    ax2.set_title('Metrics')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Value')
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def visualize_batch(model, dataset, num_samples=4, save_path=None):
    """
    Visualize model predictions on a batch of images
    
    Args:
        model: Trained model
        dataset: TensorFlow dataset
        num_samples (int): Number of samples to visualize
        save_path (str, optional): Path to save visualization
    """
    # Get batch of images
    for images, masks in dataset.take(1):
        # Get predictions
        predictions = model(images, training=False)
        
        # Create figure
        fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
        
        for i in range(num_samples):
            # Create RGB composite
            rgb = create_rgb_composite(images[i].numpy())
            
            # Plot RGB image
            axes[i, 0].imshow(rgb)
            axes[i, 0].set_title('Input Image')
            axes[i, 0].axis('off')
            
            # Plot ground truth
            axes[i, 1].imshow(masks[i, ..., 0], cmap='gray')
            axes[i, 1].set_title('Ground Truth')
            axes[i, 1].axis('off')
            
            # Plot prediction
            axes[i, 2].imshow(predictions[i, ..., 0], cmap='gray')
            axes[i, 2].set_title('Prediction')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
        
        break 