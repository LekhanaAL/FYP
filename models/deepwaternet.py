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
        # mean_iou = average of water and non-water IoU (Keras default)
        # water_iou = IoU of the water class only (the number usually reported for water mapping)
        self.mean_iou = tf.keras.metrics.BinaryIoU(name='mean_iou', threshold=0.5)
        self.water_iou = tf.keras.metrics.BinaryIoU(target_class_ids=[1], name='water_iou', threshold=0.5)
        
        # Initialize loss
        self.bce = tf.keras.losses.BinaryCrossentropy()

    def loss_fn(self, targets, predictions):
        """BCE + soft Dice. Water is ~20% of pixels, so plain BCE favours 'no water'."""
        bce = self.bce(targets, predictions)
        inter = tf.reduce_sum(targets * predictions)
        dice = 1.0 - (2.0 * inter + 1.0) / (tf.reduce_sum(targets) + tf.reduce_sum(predictions) + 1.0)
        return bce + dice
    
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
        # Decode features back to input resolution
        decoded = self.decoder(encoded, skip_connections, training=training,
                               output_size=inputs.shape[1:3])
        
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
        self.water_iou.update_state(targets, predictions)
        
        return {
            'loss': loss,
            'binary_accuracy': self.binary_accuracy.result(),
            'mean_iou': self.mean_iou.result(),
            'water_iou': self.water_iou.result()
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
        self.water_iou.update_state(targets, predictions)
        
        return {
            'loss': loss,
            'binary_accuracy': self.binary_accuracy.result(),
            'mean_iou': self.mean_iou.result(),
            'water_iou': self.water_iou.result()
        }
    
    def reset_metrics(self):
        """Reset all metrics"""
        self.binary_accuracy.reset_state()
        self.mean_iou.reset_state()
        self.water_iou.reset_state()
    
    def compile(self, optimizer, **kwargs):
        """
        Compile the model
        
        Args:
            optimizer: Optimizer instance
            **kwargs: Additional arguments
        """
        super(DeepWaterNet, self).compile(**kwargs)
        self.optimizer = optimizer 