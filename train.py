"""
Training script for DeepWaterNet
"""

import os
import argparse
import tensorflow as tf
from models.deepwaternet import DeepWaterNet
from data.tfrecord_utils import create_tfrecord_dataset, write_tfrecord, generate_tfrecords
from data.dataset_utils import connect_dset_s2, verify_dataset
from utils.visualization import plot_training_history, visualize_batch
from config.config import *
import random
import numpy as np

# Set random seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

os.environ['CPL_LOG'] = 'ERROR'

def create_optimizer():
    """
    Create optimizer with learning rate schedule
    
    Returns:
        tf.keras.optimizers.Optimizer: Optimizer instance
    """
    # Learning rate schedule
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=INITIAL_LEARNING_RATE,
        decay_steps=1000,
        decay_rate=0.9
    )
    
    # Create optimizer with gradient clipping
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=lr_schedule,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-07,
        clipnorm=1.0  # Add gradient clipping
    )
    
    return optimizer

def train(dataset_path):
    """Main training function"""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(TF_RECORD_DIR, exist_ok=True)
    
    # Connect to dataset
    print("Connecting to dset-s2 dataset...")
    train_image_paths, train_mask_paths, val_image_paths, val_mask_paths = connect_dset_s2(dataset_path)
    
    # Verify dataset
    if not verify_dataset():
        raise ValueError("Dataset verification failed")
    
    # Generate TFRecords using the dataset root
    generate_tfrecords(dataset_path)
    
    train_tfrecord_path = os.path.join(TF_RECORD_DIR, TRAIN_SCENE_RECORD)
    val_tfrecord_path = os.path.join(TF_RECORD_DIR, VAL_SCENE_RECORD)
    
    # Create datasets
    train_dataset = create_tfrecord_dataset(
        train_tfrecord_path,
        batch_size=BATCH_SIZE,
        is_training=True
    )
    val_dataset = create_tfrecord_dataset(
        val_tfrecord_path,
        batch_size=BATCH_SIZE,
        is_training=False
    )
    
    # Create model
    model = DeepWaterNet()
    optimizer = create_optimizer()
    model.compile(optimizer=optimizer)
    
    # Create checkpoint manager
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    checkpoint_manager = tf.train.CheckpointManager(
        checkpoint,
        CHECKPOINT_DIR,
        max_to_keep=5
    )
    
    # Early stopping setup
    best_val_iou = 0.0
    patience = 20  # Increased patience for early stopping
    patience_counter = 0
    min_epochs = 50  # Ensure at least 50 epochs are run
    
    # Training loop
    history = {
        'loss': [],
        'val_loss': [],
        'binary_accuracy': [],
        'val_binary_accuracy': [],
        'mean_iou': [],
        'val_mean_iou': []
    }
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        
        # Training
        model.reset_metrics()
        train_loss = 0
        train_steps = 0
        
        for step, (images, masks) in enumerate(train_dataset):
            metrics = model.train_step((images, masks))
            train_loss += metrics['loss']
            train_steps += 1
            
            if step % 10 == 0:
                print(f"Step {step}: loss = {metrics['loss']:.4f}, "
                      f"accuracy = {metrics['binary_accuracy']:.4f}, "
                      f"iou = {metrics['mean_iou']:.4f}")
        
        avg_train_loss = train_loss / train_steps
        
        # Validation
        model.reset_metrics()
        val_loss = 0
        val_steps = 0
        
        for images, masks in val_dataset:
            metrics = model.test_step((images, masks))
            val_loss += metrics['loss']
            val_steps += 1
        
        avg_val_loss = val_loss / val_steps
        
        # Log metrics
        history['loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['binary_accuracy'].append(metrics['binary_accuracy'])
        history['val_binary_accuracy'].append(metrics['binary_accuracy'])
        history['mean_iou'].append(metrics['mean_iou'])
        history['val_mean_iou'].append(metrics['mean_iou'])
        
        print(f"Training: loss = {avg_train_loss:.4f}, "
              f"accuracy = {metrics['binary_accuracy']:.4f}, "
              f"iou = {metrics['mean_iou']:.4f}")
        print(f"Validation: loss = {avg_val_loss:.4f}, "
              f"accuracy = {metrics['binary_accuracy']:.4f}, "
              f"iou = {metrics['mean_iou']:.4f}")
        
        # Early stopping check (ensure at least min_epochs)
        if epoch + 1 >= min_epochs:
            if metrics['mean_iou'] > best_val_iou:
                best_val_iou = metrics['mean_iou']
                patience_counter = 0
                # Save best model
                checkpoint_manager.save()
                print(f"New best model saved with IoU: {best_val_iou:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                    break
        else:
            if metrics['mean_iou'] > best_val_iou:
                best_val_iou = metrics['mean_iou']
        checkpoint_manager.save()
                print(f"New best model saved with IoU: {best_val_iou:.4f}")
        
        # Visualize predictions every 10 epochs
        if (epoch + 1) % 10 == 0:
            visualize_batch(
                model,
                val_dataset,
                num_samples=4,
                save_path=os.path.join(CHECKPOINT_DIR, f'predictions_epoch_{epoch + 1}.png')
            )
    
    # Plot and save training history
    plot_training_history(
        history,
        save_path=os.path.join(CHECKPOINT_DIR, 'training_history.png')
    )
    
    # Save final model weights
    model.save_weights(os.path.join(CHECKPOINT_DIR, 'final_model.weights.h5'))
    print("\nTraining completed!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DeepWaterNet model')
    parser.add_argument('--dataset_path', required=True, help='Path to dset-s2 dataset')
    args = parser.parse_args()
    
    train(args.dataset_path) 