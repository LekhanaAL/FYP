"""
Configuration parameters for DeepWaterNet
"""

# Data parameters
PATCH_SIZE = 512
NUM_BANDS = 6
BATCH_SIZE = 8
BUFFER_SIZE = 1000

# Patch training / evaluation (native resolution, no whole-scene resizing)
TRAIN_PATCH_SIZE = 256
STEPS_PER_EPOCH = 60
VAL_SCENES_FROM_TRAIN = 8   # carved from tra_scene for checkpoint selection
SPLIT_SEED = 42
EVAL_TILE = 512             # must be a multiple of 16
EVAL_OVERLAP = 64

# Training parameters
EPOCHS = 50
INITIAL_LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5

# Model parameters
ENCODER_FILTERS = [32, 64, 128, 256, 320]
DECODER_FILTERS = [256, 128, 64, 32]
DROPOUT_RATE = 0.2
# 0.99 (Keras default) lags far behind the weights in a short run, so inference-mode
# outputs collapse; 0.9 tracks the batch statistics closely enough.
BN_MOMENTUM = 0.9

# ASPP parameters
ASPP_DILATION_RATES = [6, 12, 18]
ASPP_OUTPUT_FILTERS = 256

# Data augmentation parameters
AUGMENTATION_PROBABILITY = 0.5
NOISE_STD_RANGE = (0.001, 0.05)

# Paths
TRAIN_SCENE_DIR = "data/dset-s2/tra_scene"
TRAIN_TRUTH_DIR = "data/dset-s2/tra_truth"
VAL_SCENE_DIR = "data/dset-s2/val_scene"
VAL_TRUTH_DIR = "data/dset-s2/val_truth"
TF_RECORD_DIR = "data/tfrecords"
CHECKPOINT_DIR = "checkpoints"

# TFRecord filenames
TRAIN_SCENE_RECORD = "tra_scene.tfrecords"
TRAIN_PATCH_RECORD = "tra_patch.tfrecords"
VAL_SCENE_RECORD = "val_scene.tfrecords"
VAL_PATCH_RECORD = "val_patch.tfrecords"

# Sentinel-2 band indices
BAND_INDICES = {
    'BLUE': 2,
    'GREEN': 3,
    'RED': 4,
    'NIR': 8,
    'SWIR1': 11,
    'SWIR2': 12
}

# Position of each band in the 6-band dset-s2 arrays.
# BAND_INDICES above are Sentinel-2 band *numbers* (B2, B3, ...), not array positions;
# using them as indices (as RGB_INDICES did) picks the wrong or out-of-range channels.
BAND_POS = {'BLUE': 0, 'GREEN': 1, 'RED': 2, 'NIR': 3, 'SWIR1': 4, 'SWIR2': 5}

# Visualization parameters
RGB_BANDS = ['RED', 'GREEN', 'BLUE']
RGB_INDICES = [BAND_POS[band] for band in RGB_BANDS]
VISUALIZATION_BATCH_SIZE = 8 