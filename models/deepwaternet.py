"""
DeepWaterNet model implementation
"""

import tensorflow as tf
from models.encoder import Encoder
from models.decoder import Decoder
from config.config import *

class DeepWaterNet(tf.keras.Model):
    def __init__(self, name="deepwaternet"):
        super(DeepWaterNet, self).__init__(name=name)
        
        # Initialize encoder and decoder
        self.encoder = Encoder()
        self.decoder = Decoder()
        
        # Initialize metrics
        self.binary_accuracy = tf.keras.metrics.BinaryAccuracy(name='binary_accuracy')
        self.mean_iou = tf.keras.metrics.BinaryIoU(name='mean_iou', threshold=0.5)
        
        # Initialize loss
        self.loss_fn = tf.keras.losses.BinaryCrossentropy()
    
    def call(self, inputs, training=False):
        """
        Forward pass through the model
        
        Args:
            inputs (tf.Tensor): Input tensor
            training (bool): Whether in training mode
            
        Returns:
            tf.Tensor: Model output
        """
        # Encode input
        encoded = self.encoder(inputs, training=training)
        
        # Get skip connections
        skip_connections = self.encoder.get_skip_connections()
        print("[DEBUG] Encoder skip connection shapes:")
        for i, s in enumerate(skip_connections):
            print(f"  skip_connections[{i}]: {s.shape}")
        
        # Decode features
        decoded = self.decoder(encoded, skip_connections, training=training)
        
        return decoded
    
    def train_step(self, data):
        """
        Training step
        
        Args:
            data (tuple): (inputs, targets)
            
        Returns:
            dict: Metrics dictionary
        """
        inputs, targets = data
        
        with tf.GradientTape() as tape:
            # Forward pass
            predictions = self(inputs, training=True)
            
            # Compute loss
            loss = self.loss_fn(targets, predictions)
            
            # Add regularization losses
            loss += tf.reduce_sum(self.losses)
        
        # Compute gradients and update weights
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        # Update metrics
        self.binary_accuracy.update_state(targets, predictions)
        self.mean_iou.update_state(targets, predictions)
        
        return {
            'loss': loss,
            'binary_accuracy': self.binary_accuracy.result(),
            'mean_iou': self.mean_iou.result()
        }
    
    def test_step(self, data):
        """
        Test step
        
        Args:
            data (tuple): (inputs, targets)
            
        Returns:
            dict: Metrics dictionary
        """
        inputs, targets = data
        
        # Forward pass
        predictions = self(inputs, training=False)
        
        # Compute loss
        loss = self.loss_fn(targets, predictions)
        
        # Update metrics
        self.binary_accuracy.update_state(targets, predictions)
        self.mean_iou.update_state(targets, predictions)
        
        return {
            'loss': loss,
            'binary_accuracy': self.binary_accuracy.result(),
            'mean_iou': self.mean_iou.result()
        }
    
    def reset_metrics(self):
        """Reset all metrics"""
        self.binary_accuracy.reset_state()
        self.mean_iou.reset_state()
    
    def compile(self, optimizer, **kwargs):
        """
        Compile the model
        
        Args:
            optimizer: Optimizer instance
            **kwargs: Additional arguments
        """
        super(DeepWaterNet, self).compile(**kwargs)
        self.optimizer = optimizer 