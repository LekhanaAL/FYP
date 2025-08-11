import numpy as np

def postprocess_mask(mask, threshold=0.5):
    """Convert predicted mask to binary mask using threshold."""
    return (mask > threshold).astype(np.uint8)