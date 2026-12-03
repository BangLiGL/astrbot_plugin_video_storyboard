"""Regression tests for the v0.8.1 CfC detector and the classic fallback."""

import importlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import test_chat as base
from test_decode import ffmpeg

decode = importlib.import_module(base.PACKAGE + ".decode")
liquid = importlib.import_module(base.PACKAGE + ".liquid")
sampling = importlib.import_module(base.PACKAGE + ".sampling")


def clip():
    frames = np.zeros((96, 36, 64, 3), np.uint8)
    frames[:48, 3:33, :23, 2] = 120
    frames[48:, 3:33, :, 0] = 192
    return frames


class LiquidTests(unittest.TestCase):
    def test_probabilities_match_upstream_on_a_known_transition(self):
        # Reference values from v0.8.1 features.js + cfc.js on these same RGB frames.
        hsv = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32) for f in clip()]
        rows, state = [], None
        for i, frame in enumerate(hsv):
            row, state = liquid.features(
                frame,
                state,
                sampling.hsv_distance(hsv[i - 1], frame) if i else 0,
                sampling.hsv_distance(hsv[i - 10], frame) if i >= 10 else 0,
                sampling.motion_score(hsv[i - 1], frame) if i else 0,
            )
            rows.append(row)
        cancel = threading.Event()
        probabilities = liquid.probabilities(rows, 24, cancel)
        np.testing.assert_allclose(
            probabilities[[0, 1, 47, 48, 49, 59, 95]],
            [0.28312714, 0.22662380, 0.02704770, 0.99005299, 0.96588717, 0.00499731, 0.04924060],
            atol=1e-6,
        )
        self.assertEqual(liquid.predict(rows, 24, 4, cancel), ([2.0], 0.5))

    def test_threshold_windows_tail_and_peak_suppression(self):
        self.assertEqual(liquid.adaptive_threshold(np.full(30, 0.7), 1), 0.703)
        self.assertEqual(liquid.adaptive_threshold(np.r_[np.zeros(30), np.ones(9)], 1), 0.5)
        self.assertEqual(liquid.adaptive_threshold(np.r_[np.zeros(30), np.ones(10)], 1), 0.95)
        probs = np.zeros(120)
        probs[[20, 22, 27, 48]] = [0.8, 0.99, 0.9, 0.9]
        with patch.object(liquid, "probabilities", return_value=probs):
            cuts, _ = liquid.predict([], 24, 5, threading.Event())
        self.assertEqual(cuts, [22 / 24, 2])

    def test_empty_or_sparse_prediction_falls_back_but_exact_ratio_is_accepted(self):
        classic = [1, 2, 3, 4, 5]
        for predicted, expected, reason in (
            ([], classic, "no_cuts"),
            ([1.5], classic, "too_few_cuts"),
            ([1.5, 3.5], [1.5, 3.5], None),
        ):
            scoring = {"detector": "classic"}
            with patch.object(liquid, "predict", return_value=(predicted, 0.6)):
                cuts = decode.select_cuts(classic, [], 24, 6, threading.Event(), scoring)
            self.assertEqual(cuts, expected)
            self.assertEqual(scoring.get("fallback"), reason)
            self.assertEqual(scoring["detector"], "classic" if reason else "lnn")

    def test_cancellation_during_inference_is_not_a_fallback(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(base.bili.VideoError):
            decode.select_cuts([], np.zeros((128, 14)), 24, 6, cancel, {})

    def test_broken_model_feature_contract_is_rejected(self):
        data = json.loads(liquid.MODEL.read_text(encoding="utf-8"))
        data["features"].reverse()
        liquid.load_model.cache_clear()
        self.addCleanup(liquid.load_model.cache_clear)
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "invalid.json"
            bad.write_text(json.dumps(data), encoding="utf-8")
            with patch.object(liquid, "MODEL", bad), self.assertRaises(ValueError):
                liquid.load_model()

    def test_real_scan_default_classic_and_unavailable_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cut.mkv"
            ffmpeg(
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "64x36",
                "-r",
                24,
                "-i",
                "-",
                "-c:v",
                "ffv1",
                path,
                data=clip().tobytes(),
            )
            result = base.engine.storyboard(path, folder, 4)
            self.assertEqual(result["scoring"]["detector"], "lnn")
            self.assertEqual(result["cuts"], [2.0])
            self.assertEqual(result["scan_frames"], 96)
            self.assertTrue(all(cell["timing"] == "decoded_pts" for cell in result["cells"]))
            with patch.object(liquid, "features") as extract:
                classic = base.engine.storyboard(
                    path, folder, 4, options={"storyboard_detector": "classic"}
                )
                extract.assert_not_called()
            self.assertEqual(classic["scoring"]["detector"], "classic")
            for target, error, reason in (
                ("load_model", FileNotFoundError, "model_error:FileNotFoundError"),
                ("features", ValueError, "feature_error:ValueError"),
            ):
                with patch.object(liquid, target, side_effect=error):
                    fallback = decode.scan_video(path, 24, 4, threading.Event(), detector="lnn")
                self.assertEqual(fallback["cuts"], classic["cuts"])
                self.assertEqual(fallback["scoring"]["detector"], "classic")
                self.assertEqual(fallback["scoring"]["fallback"], reason)
