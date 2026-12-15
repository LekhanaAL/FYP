"""
Encoder module for DeepWaterNet
"""

import tensorflow as tf
from config.config import *

class _Residual(tf.keras.layers.Layer):
    def __init__(self, block, **kwargs):
        super().__init__(**kwargs)
        self.block = block

    def call(self, x, training=False):
        return x + self.block(x, training=training)


class Encoder(tf.keras.Model):
    def __init__(self, name="encoder"):
        super(Encoder, self).__init__(name=name)
        
        # Initial convolution block
        self.initial_conv = tf.keras.Sequential([
            tf.keras.layers.Conv2D(
                ENCODER_FILTERS[0],
                kernel_size=3,
                strides=2,
                padding='same',
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM),
            tf.keras.layers.ReLU(6.0)
        ])
        
        # Inverted residual blocks
        self.blocks = []
        for i in range(len(ENCODER_FILTERS) - 1):
            block = self._inverted_residual_block(
                ENCODER_FILTERS[i],
                ENCODER_FILTERS[i + 1],
                stride=2 if i < len(ENCODER_FILTERS) - 2 else 1
            )
            # Register each block as a named attribute. Layers held only in a plain
            # Python list never had their BatchNorm moving statistics updated, so the
            # model behaved completely differently at inference (training=False).
            setattr(self, f'block_{i}', block)
            self.blocks.append(block)
        
        # Final layers
        self.final_conv = tf.keras.Sequential([
            tf.keras.layers.Conv2D(
                ENCODER_FILTERS[-1],
                kernel_size=1,
                padding='same',
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM),
            tf.keras.layers.ReLU(6.0)
        ])
        
        # Store intermediate outputs for skip connections
        self.skip_connections = []
    
    def _inverted_residual_block(self, in_channels, out_channels, stride=1, expansion=6):
        """
        Create an inverted residual block
        
        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            stride (int): Stride for depthwise convolution
            expansion (int): Expansion factor
            
        Returns:
            tf.keras.Sequential: Inverted residual block
        """
        expanded_channels = in_channels * expansion
        
        block = tf.keras.Sequential([
            # Pointwise expansion
            tf.keras.layers.Conv2D(
                expanded_channels,
                kernel_size=1,
                padding='same',
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM),
            tf.keras.layers.ReLU(6.0),
            
            # Depthwise convolution
            tf.keras.layers.DepthwiseConv2D(
                kernel_size=3,
                strides=stride,
                padding='same',
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM),
            tf.keras.layers.ReLU(6.0),
            
            # Pointwise projection
            tf.keras.layers.Conv2D(
                out_channels,
                kernel_size=1,
                padding='same',
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM)
        ])
        
        # Residual connection when shapes match (the previous Sequential([block, Add()])
        # could not work: Add() needs two inputs)
        if stride == 1 and in_channels == out_channels:
            return _Residual(block)
        return block
    
    def call(self, inputs, training=False):
        """
        Forward pass through the encoder
        
        Args:
            inputs (tf.Tensor): Input tensor
            training (bool): Whether in training mode
            
        Returns:
            tf.Tensor: Encoded features
        """
        x = self.initial_conv(inputs, training=training)
        self.skip_connections = [x]
        
        for block in self.blocks:
            x = block(x, training=training)
            self.skip_connections.append(x)
        
        x = self.final_conv(x, training=training)
        self.skip_connections.append(x)
        
        return x
    
    def get_skip_connections(self):
        """
        Get intermediate feature maps for skip connections
        
        Returns:
            list: List of feature maps
        """
        return self.skip_connections 