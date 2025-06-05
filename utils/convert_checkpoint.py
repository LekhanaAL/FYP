"""
Convert checkpoint to .h5 model file
"""

import os
import sys
import tensorflow as tf

# Add the project root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.deepwaternet import DeepWaterNet
from config.config import *

def convert_checkpoint_to_h5():
    """Convert latest checkpoint to .h5 model file"""
    # Create model
    model = DeepWaterNet()
    
    # Create optimizer (needed for checkpoint restoration)
    optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LEARNING_RATE)
    model.compile(optimizer=optimizer)
    
    # Get latest checkpoint
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    checkpoint_manager = tf.train.CheckpointManager(
        checkpoint,
        CHECKPOINT_DIR,
        max_to_keep=5
    )
    
    # Restore latest checkpoint
    latest_checkpoint = checkpoint_manager.latest_checkpoint
    if latest_checkpoint is None:
        raise ValueError("No checkpoint found!")
    
    print(f"Restoring from checkpoint: {latest_checkpoint}")
    checkpoint.restore(latest_checkpoint)
    
    # Save as .h5 file
    output_path = os.path.join(CHECKPOINT_DIR, 'final_model.h5')
    model.save_weights(output_path)
    print(f"Model saved to: {output_path}")

if __name__ == '__main__':
    convert_checkpoint_to_h5() 