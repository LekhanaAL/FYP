import tensorflow as tf
import numpy as np

def inspect_tfrecord(tfrecord_path):
    try:
        dataset = tf.data.TFRecordDataset(tfrecord_path)
        
        # Get the first example
        for raw_record in dataset.take(1):
            try:
                example = tf.train.Example()
                example.ParseFromString(raw_record.numpy())
                
                # Print all available features
                print("Available features:", list(example.features.feature.keys()))
                
                # Try to get shapes using int64_list instead of bytes_list
                try:
                    image_shape = example.features.feature['image_shape'].int64_list.value
                    mask_shape = example.features.feature['mask_shape'].int64_list.value
                except:
                    print("Could not get shapes from int64_list, trying bytes_list...")
                    try:
                        image_shape = tf.io.parse_tensor(
                            example.features.feature['image_shape'].bytes_list.value[0],
                            tf.int64
                        ).numpy()
                        mask_shape = tf.io.parse_tensor(
                            example.features.feature['mask_shape'].bytes_list.value[0],
                            tf.int64
                        ).numpy()
                    except Exception as e:
                        print("Error parsing shapes:", e)
                        return
                
                print("Image shape:", image_shape)
                print("Mask shape:", mask_shape)
                
                # Get image and mask data
                try:
                    image = tf.io.decode_raw(
                        example.features.feature['image'].bytes_list.value[0],
                        tf.float32
                    ).numpy()
                    mask = tf.io.decode_raw(
                        example.features.feature['mask'].bytes_list.value[0],
                        tf.float32
                    ).numpy()
                    
                    # Reshape arrays
                    image = image.reshape(image_shape)
                    mask = mask.reshape(mask_shape)
                    
                    print("\nImage stats:")
                    print("Min:", image.min())
                    print("Max:", image.max())
                    print("Mean:", image.mean())
                    print("\nMask stats:")
                    print("Min:", mask.min())
                    print("Max:", mask.max())
                    print("Mean:", mask.mean())
                    print("Unique values:", np.unique(mask))
                    
                except Exception as e:
                    print("Error processing image/mask data:", e)
                    return
                
            except Exception as e:
                print("Error parsing example:", e)
                return
                
    except Exception as e:
        print("Error reading TFRecord file:", e)
        return

if __name__ == "__main__":
    inspect_tfrecord("data/tfrecords/val_scene.tfrecords") 