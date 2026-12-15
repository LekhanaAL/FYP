"""
Evaluate DeepWaterNet on the untouched test scenes (dset-s2/val_scene, 31 scenes)
at native resolution, against an MNDWI > 0 baseline scored the same way.

  python evaluate.py --weights checkpoints/run/best.weights.h5 --dataset_path data/dset-s2

Reports both metrics explicitly so they are never mixed up:
  water IoU = TP / (TP + FP + FN) for the water class
  mean IoU  = average of water IoU and non-water IoU (Keras BinaryIoU default)
Pooled = all test pixels together; per-scene = average of each scene's score.
"""

import argparse
import json
import os

import numpy as np
import tensorflow as tf

from config.config import *
from data.scene_dataset import list_pairs, load_scenes, predict_scene, mndwi
from models.deepwaternet import DeepWaterNet


def confusion(pred, mask):
    m = mask.astype(bool)
    return np.array([np.sum(pred & m), np.sum(pred & ~m), np.sum(~pred & m), np.sum(~pred & ~m)], np.int64)


def scores(c):
    tp, fp, fn, tn = c
    water = tp / max(tp + fp + fn, 1)
    land = tn / max(tn + fp + fn, 1)
    return {'water_iou': water, 'mean_iou': (water + land) / 2,
            'accuracy': (tp + tn) / c.sum(),
            'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
            'f1': 2 * tp / max(2 * tp + fp + fn, 1)}


def summarise(per_scene_conf):
    pooled = scores(sum(per_scene_conf))
    per = [scores(c) for c in per_scene_conf]
    mean_per = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    return {'pooled': {k: float(v) for k, v in pooled.items()}, 'per_scene_mean': mean_per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--dataset_path', required=True)
    ap.add_argument('--output', default='evaluation_results/test_metrics.json')
    ap.add_argument('--threshold', type=float, default=0.5)
    a = ap.parse_args()

    pairs = list_pairs(os.path.join(a.dataset_path, 'val_scene'), os.path.join(a.dataset_path, 'val_truth'))
    images, masks = load_scenes(pairs)

    model = DeepWaterNet()
    model(tf.zeros((1, EVAL_TILE, EVAL_TILE, NUM_BANDS)))
    model.load_weights(a.weights)

    model_conf, base_conf, rows = [], [], []
    for (s, _), img, msk in zip(pairs, images, masks):
        mc = confusion(predict_scene(model, img) > a.threshold, msk)
        bc = confusion(mndwi(img) > 0, msk)
        model_conf.append(mc); base_conf.append(bc)
        rows.append({'scene': os.path.basename(s),
                     'model_water_iou': float(scores(mc)['water_iou']),
                     'mndwi_water_iou': float(scores(bc)['water_iou'])})

    result = {'test_scenes': len(pairs), 'parameters': int(model.count_params()),
              'threshold': a.threshold,
              'deepwaternet': summarise(model_conf), 'mndwi_baseline': summarise(base_conf),
              'per_scene': rows}
    os.makedirs(os.path.dirname(a.output) or '.', exist_ok=True)
    json.dump(result, open(a.output, 'w'), indent=1)

    for name in ('deepwaternet', 'mndwi_baseline'):
        p, q = result[name]['pooled'], result[name]['per_scene_mean']
        print(f"{name:15s} water IoU {p['water_iou']:.4f} (per-scene {q['water_iou']:.4f}) | "
              f"mean IoU {p['mean_iou']:.4f} | F1 {p['f1']:.4f} | acc {p['accuracy']:.4f}")
    print(f"saved {a.output}")


if __name__ == '__main__':
    main()
