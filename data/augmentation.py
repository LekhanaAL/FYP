import numpy as np

# Augmentation for both image and mask

def img_aug(image, mask):
    """
    Apply random flipping, rotation, and Gaussian noise to image and mask.
    Args:
        image (np.ndarray): Input image (H, W, C)
        mask (np.ndarray): Ground truth mask (H, W, 1)
    Returns:
        tuple: (augmented_image, augmented_mask)
    """
    # Random horizontal flip
    if np.random.rand() < 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    # Random vertical flip
    if np.random.rand() < 0.5:
        image = np.flip(image, axis=0)
        mask = np.flip(mask, axis=0)
    # Random rotation (0, 90, 180, 270 degrees)
    k = np.random.choice([0, 1, 2, 3])
    if k > 0:
        image = np.rot90(image, k, axes=(0, 1))
        mask = np.rot90(mask, k, axes=(0, 1))
    # Gaussian noise
    if np.random.rand() < 0.5:
        stddev = np.random.uniform(0.001, 0.05)
        noise = np.random.normal(0, stddev, image.shape)
        image = image + noise
        image = np.clip(image, 0, 1)
    return image, mask 