"""
Decoder module for DeepWaterNet
"""

import tensorflow as tf
from config.config import *

class ASPP(tf.keras.layers.Layer):
    def __init__(self, filters=ASPP_OUTPUT_FILTERS, name="aspp"):
        super(ASPP, self).__init__(name=name)
        
        # Global average pooling branch
        self.global_avg_pool = tf.keras.Sequential([
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Lambda(lambda x: tf.expand_dims(tf.expand_dims(x, 1), 1)),
            tf.keras.layers.Conv2D(filters, 1, padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(6.0)
        ])
        
        # Parallel dilated convolutions
        self.conv_blocks = []
        for rate in ASPP_DILATION_RATES:
            self.conv_blocks.append(tf.keras.Sequential([
                tf.keras.layers.Conv2D(
                    filters,
                    kernel_size=3,
                    dilation_rate=rate,
                    padding='same',
                    use_bias=False
                ),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.ReLU(6.0)
            ]))
        
        # 1x1 convolution branch
        self.conv_1x1 = tf.keras.Sequential([
            tf.keras.layers.Conv2D(filters, 1, padding='same', use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(6.0)
        ])
        
        # Final projection
        self.final_conv = tf.keras.Sequential([
            tf.keras.layers.Conv2D(filters, 1, padding='same', use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(6.0),
            tf.keras.layers.Dropout(DROPOUT_RATE)
        ])
    
    def call(self, inputs, training=False):
        """
        Forward pass through ASPP
        
        Args:
            inputs (tf.Tensor): Input tensor
            training (bool): Whether in training mode
            
        Returns:
            tf.Tensor: ASPP output
        """
        # Process parallel branches
        conv_outputs = [self.conv_1x1(inputs, training=training)]
        conv_outputs.extend([block(inputs, training=training) for block in self.conv_blocks])
        
        # Process global average pooling branch
        global_features = self.global_avg_pool(inputs, training=training)
        global_features = tf.image.resize(
            global_features,
            tf.shape(inputs)[1:3],
            method=tf.image.ResizeMethod.BILINEAR
        )
        conv_outputs.append(global_features)
        
        # Concatenate and project
        x = tf.concat(conv_outputs, axis=-1)
        x = self.final_conv(x, training=training)
        
        return x

class Decoder(tf.keras.Model):
    def __init__(self, name="decoder"):
        super(Decoder, self).__init__(name=name)
        
        # ASPP module
        self.aspp = ASPP()
        
        # Upsampling blocks with skip connection handling
        self.upsampling_blocks = []
        for i, filters in enumerate(DECODER_FILTERS):
            self.upsampling_blocks.append(self._upsampling_block(filters, i))
        
        # Final convolution
        self.final_conv = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(1, 1, padding='same', activation='sigmoid')
        ])
    
    def _upsampling_block(self, filters, block_idx):
        """
        Create an upsampling block with optimized skip connection handling
        
        Args:
            filters (int): Number of filters
            block_idx (int): Index of the block for skip connection matching
            
        Returns:
            tf.keras.Sequential: Upsampling block
        """
        return tf.keras.Sequential([
            # First convolution
            tf.keras.layers.Conv2D(filters, 3, padding='same', use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(6.0),
            
            # Upsampling
            tf.keras.layers.Conv2DTranspose(
                filters,
                kernel_size=4,
                strides=2,
                padding='same',
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(6.0),
            
            # Skip connection projection if needed
            tf.keras.layers.Conv2D(filters, 1, padding='same', use_bias=False) if block_idx < len(DECODER_FILTERS) - 1 else tf.keras.layers.Lambda(lambda x: x)
        ])
    
    def call(self, inputs, skip_connections, training=False):
        """
        Forward pass through the decoder with optimized skip connection handling
        
        Args:
            inputs (tf.Tensor): Input tensor from encoder
            skip_connections (list): List of skip connection tensors
            training (bool): Whether in training mode
            
        Returns:
            tf.Tensor: Decoded features
        """
        # Process through ASPP
        x = self.aspp(inputs, training=training)
        
        # Process through upsampling blocks with optimized skip connection handling
        for i, block in enumerate(self.upsampling_blocks):
            # Get corresponding skip connection
            skip = skip_connections[-(i + 2)]
            
            # Upsample and process
            x = block(x, training=training)
            
            # Resize skip connection if needed (more efficient than resizing x)
            if x.shape[1:3] != skip.shape[1:3]:
                skip = tf.image.resize(skip, x.shape[1:3], method='bilinear')
            
            # Concatenate with skip connection
            x = tf.concat([x, skip], axis=-1)
        
        # Final convolution
        x = self.final_conv(x, training=training)
        
        # Upsample to match the original input/mask size (512x512)
        if x.shape[1:3] != (512, 512):
            x = tf.image.resize(x, (512, 512), method='bilinear')
        
        return x 