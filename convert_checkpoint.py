"""
Convert latest checkpoint to model weights format
"""

import os
import tensorflow as tf
from models.deepwaternet import DeepWaterNet
from config.config import *

def convert_checkpoint_to_weights():
    """Convert latest checkpoint to model weights format"""
    model = DeepWaterNet()
    # Build model by calling it on dummy data (required for subclassed models)
    dummy_input = tf.zeros([1, 512, 512, 3])  # Use your actual input shape
    model(dummy_input, training=False)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer)
    
    # Get latest checkpoint
    checkpoint_dir = CHECKPOINT_DIR
    latest_checkpoint = tf.train.latest_checkpoint(checkpoint_dir)
    
    if latest_checkpoint is None:
        raise ValueError("No checkpoint found in directory: " + checkpoint_dir)
    
    print(f"Restoring from checkpoint: {latest_checkpoint}")
    
    # Create checkpoint with model and optimizer
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    
    # Restore checkpoint and ignore missing variables
    status = checkpoint.restore(latest_checkpoint)
    status.expect_partial()  # Ignore missing variables
    
    # Save model weights
    weights_path = os.path.join(checkpoint_dir, 'final_model.h5')
    model.save_weights(weights_path)
    print(f"Model weights saved to: {weights_path}")

if __name__ == '__main__':
    convert_checkpoint_to_weights() 