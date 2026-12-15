"""
Training script for DeepWaterNet.

  python train.py --dataset_path data/dset-s2 --epochs 40

Split (fixed, see config):
  tra_scene (64)  -> 56 train + 8 validation (checkpoint selection only)
  val_scene (31)  -> untouched TEST set, used only by evaluate.py

Training is resumable (--resume), so long CPU runs can be done in chunks.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import tensorflow as tf

from config.config import *
from data.scene_dataset import list_pairs, load_scenes, split_train_val, patch_dataset, predict_scene
from models.deepwaternet import DeepWaterNet

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def scene_metrics(model, images, masks):
    """Pooled water IoU and mean IoU over whole scenes at native resolution."""
    tp = fp = fn = tn = 0
    for img, msk in zip(images, masks):
        pred = predict_scene(model, img) > 0.5
        m = msk.astype(bool)
        tp += np.sum(pred & m); fp += np.sum(pred & ~m)
        fn += np.sum(~pred & m); tn += np.sum(~pred & ~m)
    water = tp / max(tp + fp + fn, 1)
    land = tn / max(tn + fp + fn, 1)
    return {'water_iou': float(water), 'mean_iou': float((water + land) / 2)}


def train(dataset_path, epochs, run_dir, resume):
    os.makedirs(run_dir, exist_ok=True)
    pairs = list_pairs(os.path.join(dataset_path, 'tra_scene'), os.path.join(dataset_path, 'tra_truth'))
    train_pairs, val_pairs = split_train_val(pairs)
    with open(os.path.join(run_dir, 'split.json'), 'w') as f:
        json.dump({'train': [os.path.basename(s) for s, _ in train_pairs],
                   'val': [os.path.basename(s) for s, _ in val_pairs]}, f, indent=1)

    tr_img, tr_msk = load_scenes(train_pairs)
    va_img, va_msk = load_scenes(val_pairs)
    print(f"train scenes {len(tr_img)}, val scenes {len(va_img)}")

    model = DeepWaterNet()
    model(tf.zeros((1, TRAIN_PATCH_SIZE, TRAIN_PATCH_SIZE, NUM_BANDS)))
    print(f"parameters: {model.count_params():,}")

    total_steps = epochs * STEPS_PER_EPOCH
    lr = tf.keras.optimizers.schedules.CosineDecay(INITIAL_LEARNING_RATE, total_steps, alpha=0.05)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    model.compile(optimizer=optimizer)

    ckpt = tf.train.Checkpoint(model=model, optimizer=optimizer, epoch=tf.Variable(0))
    manager = tf.train.CheckpointManager(ckpt, os.path.join(run_dir, 'ckpt'), max_to_keep=2)
    hist_path = os.path.join(run_dir, 'history.json')
    history, best = [], -1.0
    if resume and manager.latest_checkpoint:
        ckpt.restore(manager.latest_checkpoint)
        history = json.load(open(hist_path))
        best = max(h['val_water_iou'] for h in history)
        print(f"resumed at epoch {int(ckpt.epoch)}, best val water IoU {best:.4f}")

    train_step = tf.function(model.train_step)
    deadline = time.time() + float(os.environ.get('TRAIN_SECONDS', 1e12))

    while int(ckpt.epoch) < epochs and time.time() < deadline:
        ep = int(ckpt.epoch) + 1
        t0 = time.time()
        model.reset_metrics()
        losses = []
        for x, y in patch_dataset(tr_img, tr_msk, seed=SEED + ep):
            out = train_step((x, y))
            losses.append(float(out['loss']))
        train_iou = float(model.water_iou.result())

        # Validation metrics are computed separately from training metrics
        # (the old loop logged the same numbers into both curves).
        val = scene_metrics(model, va_img, va_msk)
        rec = {'epoch': ep, 'loss': float(np.mean(losses)), 'train_water_iou': train_iou,
               'val_water_iou': val['water_iou'], 'val_mean_iou': val['mean_iou'],
               'seconds': round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec), flush=True)

        if val['water_iou'] > best:
            best = val['water_iou']
            model.save_weights(os.path.join(run_dir, 'best.weights.h5'))
        ckpt.epoch.assign(ep)
        manager.save()
        json.dump(history, open(hist_path, 'w'), indent=1)

    print(f"stopped at epoch {int(ckpt.epoch)}/{epochs}; best val water IoU {best:.4f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Train DeepWaterNet')
    ap.add_argument('--dataset_path', required=True)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--run_dir', default=os.path.join(CHECKPOINT_DIR, 'run'))
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    train(a.dataset_path, a.epochs, a.run_dir, a.resume)
