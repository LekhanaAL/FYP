"""
Visualization utilities for DeepWaterNet
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config.config import RGB_INDICES, RGB_BANDS

def create_rgb_composite(image):
    """
    Create RGB composite from multi-band image
    
    Args:
        image (np.ndarray): Multi-band image
        
    Returns:
        np.ndarray: RGB composite
    """
    rgb_image = image[..., RGB_BANDS]
    return rgb_image

def plot_confusion_matrix(confusion_matrix, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        confusion_matrix (np.ndarray): 2x2 confusion matrix
        save_path (str, optional): Path to save plot
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Non-water', 'Water'],
        yticklabels=['Non-water', 'Water']
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()

def plot_roc_curve(fpr, tpr, roc_auc, save_path=None):
    """
    Plot ROC curve
    
    Args:
        fpr (np.ndarray): False positive rates
        tpr (np.ndarray): True positive rates
        roc_auc (float): Area under ROC curve
        save_path (str, optional): Path to save plot
    """
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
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
    plt.figure(figsize=(15, 5))
    
    # Plot loss
    plt.subplot(1, 3, 1)
    plt.plot(history['loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracy
    plt.subplot(1, 3, 2)
    plt.plot(history['binary_accuracy'], label='Training Accuracy')
    plt.plot(history['val_binary_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot IoU
    plt.subplot(1, 3, 3)
    plt.plot(history['mean_iou'], label='Training IoU')
    plt.plot(history['val_mean_iou'], label='Validation IoU')
    plt.title('Model IoU')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()

def visualize_batch(model, dataset, num_samples=4, save_path=None):
    """
    Visualize model predictions on a batch of images
    
    Args:
        model: Trained model
        dataset: TF dataset
        num_samples (int): Number of samples to visualize
        save_path (str, optional): Path to save visualization
    """
    # Get a batch of images
    for images, masks in dataset:
        break
    
    # Get predictions
    predictions = model(images[:num_samples], training=False)
    
    # Create figure
    plt.figure(figsize=(15, 5 * num_samples))
    
    for i in range(num_samples):
        # Plot input image (RGB composite)
        plt.subplot(num_samples, 3, i * 3 + 1)
        # Use numeric indices instead of string indices
        rgb_image = tf.gather(images[i], RGB_INDICES, axis=-1).numpy()
        plt.imshow(rgb_image)
        plt.title('Input Image')
        plt.axis('off')
        
        # Plot ground truth mask
        plt.subplot(num_samples, 3, i * 3 + 2)
        plt.imshow(masks[i, ..., 0], cmap='gray')
        plt.title('Ground Truth')
        plt.axis('off')
        
        # Plot prediction
        plt.subplot(num_samples, 3, i * 3 + 3)
        plt.imshow(predictions[i, ..., 0], cmap='gray')
        plt.title('Prediction')
        plt.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()

def visualize_prediction(image, ground_truth, prediction, save_path=None):
    """
    Visualize a single prediction
    
    Args:
        image (np.ndarray): Input image
        ground_truth (np.ndarray, optional): Ground truth mask
        prediction (np.ndarray): Predicted mask
        save_path (str, optional): Path to save visualization
    """
    plt.figure(figsize=(15, 5))
    
    # Plot input image (RGB composite)
    plt.subplot(1, 3, 1)
    rgb_image = image[..., RGB_BANDS]
    plt.imshow(rgb_image)
    plt.title('Input Image')
    plt.axis('off')
    
    # Plot ground truth if available
    plt.subplot(1, 3, 2)
    if ground_truth is not None:
        plt.imshow(ground_truth, cmap='gray')
        plt.title('Ground Truth')
    else:
        plt.text(0.5, 0.5, 'No Ground Truth Available',
                horizontalalignment='center',
                verticalalignment='center')
        plt.title('Ground Truth (N/A)')
    plt.axis('off')
    
    # Plot prediction
    plt.subplot(1, 3, 3)
    plt.imshow(prediction, cmap='gray')
    plt.title('Prediction')
    plt.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show() 