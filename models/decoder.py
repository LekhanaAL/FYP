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
        
        # Upsampling blocks
        self.upsampling_blocks = []
        for filters in DECODER_FILTERS:
            self.upsampling_blocks.append(self._upsampling_block(filters))
        
        # Final convolution
        self.final_conv = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(1, 1, padding='same', activation='sigmoid')
        ])
    
    def _upsampling_block(self, filters):
        """
        Create an upsampling block
        
        Args:
            filters (int): Number of filters
            
        Returns:
            tf.keras.Sequential: Upsampling block
        """
        return tf.keras.Sequential([
            tf.keras.layers.Conv2D(filters, 3, padding='same', use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(6.0),
            tf.keras.layers.Conv2DTranspose(
                filters,
                kernel_size=4,
                strides=2,
                padding='same',
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(6.0)
        ])
    
    def call(self, inputs, skip_connections, training=False):
        """
        Forward pass through the decoder
        
        Args:
            inputs (tf.Tensor): Input tensor from encoder
            skip_connections (list): List of skip connection tensors
            training (bool): Whether in training mode
            
        Returns:
            tf.Tensor: Decoded features
        """
        # Process through ASPP
        x = self.aspp(inputs, training=training)
        
        # Process through upsampling blocks with skip connections
        for i, block in enumerate(self.upsampling_blocks):
            # Get corresponding skip connection
            skip = skip_connections[-(i + 2)]
            
            # Upsample and concatenate with skip connection
            x = block(x, training=training)
            print(f"[DEBUG] Decoder upsampled x shape after block {i}: {x.shape}")
            print(f"[DEBUG] Decoder skip connection shape at index {-(i+2)}: {skip.shape}")
            x = tf.concat([x, skip], axis=-1)
        
        # Final convolution
        x = self.final_conv(x, training=training)
        
        return x 