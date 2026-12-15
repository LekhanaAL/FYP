"""
In-memory scene loading and random-patch sampling for dset-s2.

Replaces the TFRecord path for training: the old path squashed every whole scene
(roughly 700-1000 px a side) to 512x512, distorting shapes and throwing away detail.
Here scenes stay at native 10 m resolution and training uses random crops.
"""

import glob
import os

import numpy as np
import tensorflow as tf

from config.config import *
from data.preprocessing import read_tiff


def list_pairs(scene_dir, truth_dir):
    scenes = sorted(glob.glob(os.path.join(scene_dir, '*.tif')))
    truths = sorted(glob.glob(os.path.join(truth_dir, '*.tif')))
    assert len(scenes) == len(truths), f"{len(scenes)} scenes vs {len(truths)} truths"
    for s, t in zip(scenes, truths):
        # S2A_L2A_20190318_N0211_R061_6Bands_S1.tif  <->  S2A_L2A_20190318_N0211_R061_S1_Truth.tif
        assert os.path.basename(t).replace('_Truth', '') == os.path.basename(s).replace('_6Bands', ''), (s, t)
    return list(zip(scenes, truths))


def load_scenes(pairs):
    images, masks = [], []
    for s, t in pairs:
        img, _ = read_tiff(s)
        msk, _ = read_tiff(t, is_mask=True)
        assert img.shape[:2] == msk.shape, (s, img.shape, msk.shape)
        images.append(img)
        masks.append(msk)
    return images, masks


def split_train_val(pairs, n_val=VAL_SCENES_FROM_TRAIN, seed=SPLIT_SEED):
    """Carve a validation set out of the training scenes for checkpoint selection,
    so the official 31 val scenes stay untouched as the test set."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(pairs))
    val = [pairs[i] for i in sorted(idx[:n_val])]
    train = [pairs[i] for i in sorted(idx[n_val:])]
    return train, val


def _augment(img, msk, rng):
    if rng.rand() < 0.5:
        img, msk = img[:, ::-1], msk[:, ::-1]
    if rng.rand() < 0.5:
        img, msk = img[::-1], msk[::-1]
    k = rng.randint(4)
    if k:
        img, msk = np.rot90(img, k), np.rot90(msk, k)
    if rng.rand() < 0.5:
        img = np.clip(img + rng.normal(0, rng.uniform(*NOISE_STD_RANGE), img.shape), 0, 1)
    return img, msk


def patch_dataset(images, masks, patch=TRAIN_PATCH_SIZE, batch=BATCH_SIZE,
                  steps=STEPS_PER_EPOCH, seed=SPLIT_SEED):
    """Infinite-ish random patch stream, `steps` batches per epoch."""
    rng = np.random.RandomState(seed)

    def gen():
        for _ in range(steps * batch):
            i = rng.randint(len(images))
            img, msk = images[i], masks[i]
            y = rng.randint(img.shape[0] - patch + 1)
            x = rng.randint(img.shape[1] - patch + 1)
            pi, pm = _augment(img[y:y + patch, x:x + patch], msk[y:y + patch, x:x + patch], rng)
            yield np.ascontiguousarray(pi, np.float32), np.ascontiguousarray(pm[..., None], np.float32)

    sig = (tf.TensorSpec((patch, patch, NUM_BANDS), tf.float32),
           tf.TensorSpec((patch, patch, 1), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=sig).batch(batch).prefetch(2)


def predict_scene(model, image, tile=EVAL_TILE, overlap=EVAL_OVERLAP):
    """Full-scene prediction at native resolution with overlapping tiles.
    Returns a (H, W) water probability map."""
    h, w, _ = image.shape
    stride = tile - overlap
    ph = max(tile, int(np.ceil((h - tile) / stride)) * stride + tile) if h > tile else tile
    pw = max(tile, int(np.ceil((w - tile) / stride)) * stride + tile) if w > tile else tile
    padded = np.pad(image, ((0, ph - h), (0, pw - w), (0, 0)), mode='reflect')
    prob = np.zeros((ph, pw), np.float32)
    weight = np.zeros((ph, pw), np.float32)
    for y in range(0, ph - tile + 1, stride):
        for x in range(0, pw - tile + 1, stride):
            p = model(padded[None, y:y + tile, x:x + tile], training=False)[0, ..., 0].numpy()
            prob[y:y + tile, x:x + tile] += p
            weight[y:y + tile, x:x + tile] += 1
    return (prob / np.maximum(weight, 1))[:h, :w]


def mndwi(image):
    """MNDWI = (Green - SWIR1) / (Green + SWIR1). dset-s2 band order: B2, B3, B4, B8, B11, B12."""
    g, swir1 = image[..., BAND_POS['GREEN']], image[..., BAND_POS['SWIR1']]
    return (g - swir1) / (g + swir1 + 1e-6)
