"""
Evaluation script for DeepWaterNet
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from models.deepwaternet import DeepWaterNet
from data.tfrecord_utils import create_tfrecord_dataset
from utils.visualization import plot_confusion_matrix, plot_roc_curve
from config.config import *

def evaluate_model(model, dataset, threshold=0.5):
    """
    Evaluate model performance on a dataset
    
    Args:
        model: Trained model
        dataset: TF dataset for evaluation
        threshold: Classification threshold
        
    Returns:
        dict: Dictionary of evaluation metrics
    """
    # Initialize metrics
    total_samples = 0
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    # Evaluate on dataset
    for images, masks in dataset:
        # Get predictions
        predictions = model(images, training=False)
        
        # Compute loss
        loss = tf.keras.losses.binary_crossentropy(masks, predictions)
        total_loss += tf.reduce_sum(loss)
        
        # Store predictions and targets
        all_predictions.extend(predictions.numpy().flatten())
        all_targets.extend(masks.numpy().flatten())
        total_samples += tf.shape(images)[0]
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    # Ensure targets are binary (0 or 1)
    all_targets = (all_targets > 0.5).astype(np.float32)
    
    # Compute binary predictions using threshold
    predictions_binary = (all_predictions > threshold).astype(np.float32)
    
    # Print min/max values for debugging
    print(f"Targets range: [{all_targets.min()}, {all_targets.max()}]")
    print(f"Predictions range: [{all_predictions.min()}, {all_predictions.max()}]")
    print(f"Binary predictions range: [{predictions_binary.min()}, {predictions_binary.max()}]")
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(all_targets, predictions_binary).ravel()
    
    # Compute metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
    
    # Compute ROC curve
    fpr, tpr, _ = roc_curve(all_targets, all_predictions)
    roc_auc = auc(fpr, tpr)
    
    # Average loss
    avg_loss = total_loss / total_samples
    
    return {
        'loss': float(avg_loss),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1_score),
        'iou': float(iou),
        'roc_auc': float(roc_auc),
        'confusion_matrix': np.array([[tn, fp], [fn, tp]]),
        'roc_curve': (fpr, tpr)
    }

def generate_evaluation_report(metrics, save_dir):
    """
    Generate comprehensive evaluation report
    
    Args:
        metrics (dict): Dictionary of evaluation metrics
        save_dir (str): Directory to save report
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(save_dir, f'evaluation_report_{timestamp}.txt')
    
    # Write metrics to file
    with open(report_path, 'w') as f:
        f.write("DeepWaterNet Evaluation Report\n")
        f.write("===========================\n\n")
        
        f.write("Performance Metrics:\n")
        f.write("------------------\n")
        f.write(f"Loss: {metrics['loss']:.4f}\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall: {metrics['recall']:.4f}\n")
        f.write(f"F1 Score: {metrics['f1_score']:.4f}\n")
        f.write(f"IoU: {metrics['iou']:.4f}\n")
        f.write(f"ROC AUC: {metrics['roc_auc']:.4f}\n\n")
        
        f.write("Confusion Matrix:\n")
        f.write("----------------\n")
        f.write(f"TN: {metrics['confusion_matrix'][0,0]}\n")
        f.write(f"FP: {metrics['confusion_matrix'][0,1]}\n")
        f.write(f"FN: {metrics['confusion_matrix'][1,0]}\n")
        f.write(f"TP: {metrics['confusion_matrix'][1,1]}\n")
    
    # Plot confusion matrix
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        save_path=os.path.join(save_dir, f'confusion_matrix_{timestamp}.png')
    )
    
    # Plot ROC curve
    plot_roc_curve(
        metrics['roc_curve'][0],
        metrics['roc_curve'][1],
        metrics['roc_auc'],
        save_path=os.path.join(save_dir, f'roc_curve_{timestamp}.png')
    )
    
    print(f"Evaluation report saved to: {report_path}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Evaluate DeepWaterNet model')
    parser.add_argument('--checkpoint_path', required=True, help='Path to model checkpoint')
    parser.add_argument('--dataset_path', required=True, help='Path to evaluation dataset')
    parser.add_argument('--output_dir', default='evaluation_results', help='Directory to save evaluation results')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold')
    args = parser.parse_args()
    
    # Create evaluation dataset
    eval_dataset = create_tfrecord_dataset(
        args.dataset_path,
        batch_size=BATCH_SIZE,
        is_training=False
    )
    
    # Get a sample batch to build the model
    for images, _ in eval_dataset:
        sample_batch = images
        break
    
    # Load and build model
    model = DeepWaterNet()
    # Build model by calling it on sample input
    _ = model(sample_batch, training=False)
    model.load_weights(args.checkpoint_path)
    
    # Evaluate model
    print("Evaluating model...")
    metrics = evaluate_model(model, eval_dataset, threshold=args.threshold)
    
    # Generate report
    print("Generating evaluation report...")
    generate_evaluation_report(metrics, args.output_dir)
    
    print("Evaluation complete!")

if __name__ == '__main__':
    main() 