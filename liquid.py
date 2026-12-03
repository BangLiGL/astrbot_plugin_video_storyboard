# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SAOS-3624
# Copyright 2026 BangLiGL
"""NumPy port of dsh-video-storyboard v0.8.1 features.js, cfc.js and shadow.js.

The bundled lnn-model.json is unchanged. Reuse the bounded OpenCV scan's HSV
distances and motion scores. Only the cut head drives the AstrBot storyboard.
See NOTICE and LICENSES/Apache-2.0.txt.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bilibili import VideoError

MODEL = Path(__file__).with_name("lnn-model.json")
FEATURES = (
    "s_adj",
    "s_long",
    "s_mc",
    "v_mean",
    "fp_dist",
    "blk_mean",
    "blk_std",
    "blk_max",
    "blk_frac",
    "hist_h",
    "hist_sv",
    "bar",
    "dt",
    "age",
)

# Same floor(x*6/64), floor(y*4/36) partition as upstream, including uneven widths.
BLOCKS = ((np.arange(36)[:, None] // 9) * 6 + np.arange(64) * 6 // 64).ravel()
COUNTS = np.bincount(BLOCKS)


@lru_cache(maxsize=1)
def load_model():
    """Validate the bundled feature contract once. Recurrent state is per video."""
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    if (
        model["format"] != "cfc-json-v2"
        or model["featureVersion"] != 4
        or tuple(model["features"]) != FEATURES
        or model["dim"] != len(FEATURES)
        or model["units"] != 64
        or "cut" not in model["heads"]
        or set(model["dropped"]) != {"dt", "age"}
    ):
        raise ValueError("Unsupported scene model")
    params = model["params"]
    dim, units = len(FEATURES), model["units"]

    def array(values, *shape):
        result = np.asarray(values, dtype=np.float64).reshape(shape)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite scene model parameter")
        return result

    mean, std = array(model["mean"], dim), array(model["std"], dim)
    if np.any(std <= 0):
        raise ValueError("Invalid scene model scale")
    return (
        mean,
        std,
        array(params["Wf"], units, dim + units),
        array(params["bf"], units),
        array(params["Wu"], units, dim + units),
        array(params["bu"], units),
        array(params["w_cut"], units),
        array(params["b_cut"], 1)[0],
    )


def features(hsv, previous, adjacent, distant, motion):
    """Consume one 64×36 OpenCV HSV frame. Retain only block means and histograms."""
    value = hsv[..., 2]
    blocks = (np.bincount(BLOCKS, weights=value.ravel()) / COUNTS).astype(np.float32)
    # OpenCV H spans 0..179. S and V use independent four-bin distributions.
    hue = np.bincount((hsv[..., 0].ravel() / 15).astype(int), minlength=12)
    sv = np.minimum((hsv[..., 1:] * (4 / 255)).astype(int), 3)
    sat = np.bincount(sv[..., 0].ravel(), minlength=4)
    val = np.bincount(sv[..., 1].ravel(), minlength=4)
    hist = np.concatenate((hue, sat, val)).astype(np.float32) / value.size
    bar = np.mean(value[[0, 1, 2, -3, -2, -1]].mean(axis=1) < 16)
    result = np.zeros(len(FEATURES), dtype=np.float32)
    result[:4] = adjacent * 255, distant * 255, motion * 255, value.mean()
    result[11] = bar
    if previous is not None:
        last_blocks, last_hist = previous
        diff = np.abs(blocks.astype(float) - last_blocks)
        avg = diff.mean()
        distances = np.abs(hist.astype(float) - last_hist) / 2
        result[4:11] = (
            avg,
            avg,
            diff.std(),
            diff.max(),
            np.mean(diff > 12),
            distances[:12].sum(),
            distances[12:].sum(),
        )
    return result, (blocks, hist)


def probabilities(rows, rate, cancel):
    """Run the exponential CfC recurrence at the actual scan interval."""
    mean, std, wf, bf, wu, bu, w, bias = load_model()
    x = ((np.asarray(rows) - mean) / std).astype(np.float32)
    x[:, -2:] = 0  # Training masks dt and age AFTER normalization. dt still drives decay.
    dt = min(20, max(1e-4, 1 / rate))
    z = np.zeros(wf.shape[1])
    state = z[len(FEATURES) :]
    logits = np.empty(len(rows))
    for i, row in enumerate(x):
        if i % 64 == 0 and cancel.is_set():
            raise VideoError("视频处理已取消")
        z[: len(FEATURES)] = row
        speed = np.maximum(1e-6, np.logaddexp(0, wf @ z + bf))
        retain = np.exp(-np.minimum(20, speed * dt))
        candidate = np.tanh(wu @ z + bu)
        state[:] = retain * state + (1 - retain) * candidate
        logits[i] = w @ state + bias
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite cut prediction")
    return np.exp(-np.logaddexp(0, -logits))


def adaptive_threshold(probs, rate):
    """Largest 256-bin p95 over 30 s windows, ignoring a short trailing fragment."""
    width = max(1, math.floor(30 * rate + 0.5))
    noisy = 0.0
    for start in range(0, len(probs), width):
        window = probs[start : start + width]
        if start and len(window) <= 0.3 * width:
            break
        bins = np.minimum(255, (window * 256).astype(int))
        rank = math.ceil(len(window) * 0.95) - 1
        noisy = max(noisy, (int(np.partition(bins, rank)[rank]) + 1) / 256)
    return min(0.95, max(0.5, math.floor(noisy * 1000 + 0.5) / 1000))


def predict(rows, rate, duration, cancel):
    probs = probabilities(rows, rate, cancel)
    threshold = adaptive_threshold(probs, rate)
    cuts = []
    last = -math.inf
    for i in np.flatnonzero(probs >= threshold):
        at = int(i) / rate
        if not 0 < at < duration or at - last < 0.35:
            continue
        if probs[i] >= probs[max(0, i - 3) : i + 4].max():
            cuts.append(at)
            last = at
    return cuts, threshold
