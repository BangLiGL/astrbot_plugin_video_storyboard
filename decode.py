# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SAOS-3624
# Copyright 2026 BangLiGL
"""Bounded decoding adapted from dsh-video-storyboard through v0.8.1.

Python subprocess lifecycle, PTS matching and AstrBot resource limits are local
adaptations. See NOTICE and LICENSES/Apache-2.0.txt.
"""

import contextlib
import math
import re
import subprocess
import threading
import time

import cv2
import imageio_ffmpeg
import numpy as np

from . import liquid
from .bilibili import VideoError
from .sampling import hsv_distance, motion_floor, motion_score, normalize_changes, scene_cuts


@contextlib.contextmanager
def process(arguments, cancel, timeout=90, timestamps=None):
    kwargs = (
        {"creationflags": subprocess.CREATE_NO_WINDOW}
        if hasattr(subprocess, "CREATE_NO_WINDOW")
        else {}
    )
    child = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", *arguments],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if timestamps is not None else subprocess.DEVNULL,
        **kwargs,
    )
    done = threading.Event()
    deadline = time.monotonic() + timeout
    expired = threading.Event()

    def watch():
        while not done.wait(0.05):
            if cancel.is_set() or time.monotonic() >= deadline:
                expired.set()
                with contextlib.suppress(OSError):
                    child.kill()
                return

    def read_times():
        # Drain diagnostics, retaining only selected-frame timestamps, never paths/metadata.
        for line in iter(child.stderr.readline, b""):
            match = re.search(rb"\bpts_time:([\d.eE+-]+)", line[:8192])
            if match and len(timestamps) < 32:
                timestamps.append(float(match[1]))

    watcher = threading.Thread(target=watch, daemon=True)
    reader = threading.Thread(target=read_times, daemon=True) if timestamps is not None else None
    watcher.start()
    if reader:
        reader.start()
    try:
        yield child
        code = child.wait(timeout=2)
        if reader:
            reader.join(timeout=2)
        if cancel.is_set():
            raise VideoError("视频处理已取消")
        if expired.is_set():
            raise VideoError("视频解码超时")
        if code:
            raise VideoError("视频解码失败")
    finally:
        done.set()
        if child.poll() is None:
            with contextlib.suppress(OSError):
                child.kill()
        child.wait()
        watcher.join(timeout=1)
        child.stdout.close()
        if reader:
            reader.join(timeout=2)
            child.stderr.close()


def frame_bytes(stream, size):
    chunks, length = [], 0
    while length < size:
        block = stream.read(size - length)
        if not block:
            break
        chunks.append(block)
        length += len(block)
    if not length:
        return None
    if length != size:
        raise VideoError("视频解码返回了不完整的画面")
    return b"".join(chunks)


def content_bounds(row_peaks, column_peaks):
    """Find a conservative content rectangle in normalized scan coordinates."""
    bounds = []
    for peaks in (column_peaks, row_peaks):
        visible = np.flatnonzero(peaks > 12)
        if len(visible) == 0:
            return None
        # Keep one scan pixel of padding at both edges before mapping to source pixels.
        start = max(0, int(visible[0]) - 1) / len(peaks)
        end = min(len(peaks), int(visible[-1]) + 2) / len(peaks)
        bounds.append((start, end))
    (left, right), (top, bottom) = bounds
    width, height = right - left, bottom - top
    if width < 0.2 or height < 0.2 or not 0.2 <= width * height <= 0.95:
        return None
    return left, top, right, bottom


def select_cuts(classic, rows, rate, duration, cancel, scoring):
    """Apply the upstream minimum count ratio to final classic cuts, allowing ties."""
    try:
        predicted, threshold = liquid.predict(rows, rate, duration, cancel)
    except VideoError:
        raise
    except Exception as exc:
        scoring["fallback"] = f"model_error:{type(exc).__name__}"
        return classic
    scoring.update(lnn_cuts=len(predicted), threshold=threshold)
    if not predicted:
        scoring["fallback"] = "no_cuts"
    elif len(predicted) < 0.4 * len(classic):
        scoring["fallback"] = "too_few_cuts"
    else:
        scoring["detector"] = "lnn"
        return predicted
    return classic


def scan_video(path, fps, duration, cancel, *, detector="classic"):
    # At most 14,400 tiny frames; long/high-FPS sources cannot grow memory unboundedly.
    rate = min(fps, 24.0, 14400 / duration)
    means, rows, peaks = [], np.zeros(36), np.zeros(36)
    column_peaks = np.zeros(64)
    scores, absolute, long_scores, ring = [], [], [], []
    lag = max(1, round(0.4 * rate))
    previous = None
    scoring = {"requested": detector, "detector": "classic", "mode": "mc"}
    features, previous_features = [], None
    use_model = detector == "lnn"
    with process(
        [
            "-v",
            "error",
            "-threads",
            "2",
            "-skip_loop_filter",
            "all",
            "-i",
            str(path),
            "-t",
            str(duration),
            "-an",
            "-sn",
            "-filter_threads",
            "1",
            "-vf",
            f"fps={rate:.9f}:start_time=0,scale=64:36:flags=area,format=bgr24",
            "-frames:v",
            "14400",
            "-f",
            "rawvideo",
            "-",
        ],
        cancel,
    ) as child:
        for index in range(14400):
            raw = frame_bytes(child.stdout, 64 * 36 * 3)
            if raw is None:
                break
            if cancel.is_set():
                raise VideoError("视频处理已取消")
            frame = np.frombuffer(raw, np.uint8).reshape(36, 64, 3)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
            value = hsv[..., 2]
            means.append(float(value.mean()))
            rows += value.mean(axis=1)
            peaks = np.maximum(peaks, value.max(axis=1))
            column_peaks = np.maximum(column_peaks, value.max(axis=0))
            at = index / rate
            adjacent = distant = motion = 0.0
            if previous is not None:
                motion = motion_score(previous, hsv)
                adjacent = hsv_distance(previous, hsv)
                scores.append((at, motion))
                absolute.append((at, adjacent))
            if len(ring) == lag:
                distant = hsv_distance(ring[index % lag], hsv)
                long_scores.append((at, distant))
                ring[index % lag] = hsv
            else:
                ring.append(hsv)
            if use_model:
                try:
                    row, previous_features = liquid.features(
                        hsv, previous_features, adjacent, distant, motion
                    )
                    features.append(row)
                except Exception as exc:
                    # A partial sequence must never be interpreted on a shifted timeline.
                    use_model = False
                    scoring["fallback"] = f"feature_error:{type(exc).__name__}"
            previous = hsv
    if not means:
        raise VideoError("无法解码视频画面")
    dark = (rows / len(means) < 8) & (peaks < 24)
    top = next((i for i, v in enumerate(dark) if not v), 36)
    bottom = next((i for i, v in enumerate(dark[::-1]) if not v), 36)
    bars = (top + bottom) / 36
    bars = bars if 0 < bars < 0.5 else 0
    normalized = normalize_changes(scores, means, bars, offset=1)
    normalized_long = normalize_changes(long_scores, means, bars, offset=lag)
    cuts = scene_cuts(
        scores,
        duration,
        normalized=normalized,
        long_scores=normalized_long,
        mode="mc",
        absolute_scores=normalize_changes(absolute, means, bars),
    )
    scoring.update(classic_cuts=len(cuts), cut_floor=round(motion_floor(normalized) * 255, 2))
    if use_model:
        cuts = select_cuts(cuts, features, rate, duration, cancel, scoring)
    if cancel.is_set():
        raise VideoError("视频处理已取消")
    return {
        "scores": normalized,
        "cuts": cuts,
        "interval": 1 / rate,
        "frames": len(means),
        "bars": round(bars, 3),
        "content_bounds": content_bounds(peaks, column_peaks),
        "rate": rate,
        "scoring": scoring,
    }


def extract_frames(path, targets, size, aspect, cancel, *, crop=None):
    """Decode sparse time windows in bounded batches, matching actual decoded PTS."""
    width, height = size
    width = max(1, min(width, int(height * aspect)))
    height = max(1, min(height, int(width / aspect)))
    crop_filter = ""
    if crop is not None:
        x, y, w, h = crop
        crop_filter = f"crop={w}:{h}:{x}:{y}:exact=1,"
    # At most 32 MiB of decoded pixels per batch, and no more than 8 targets.
    capacity = max(1, min(8, (32 * 1048576) // (width * height * 3)))
    batches = []
    for target in sorted(set(targets)):
        if not batches or len(batches[-1]) >= capacity or target - batches[-1][0] > 12:
            batches.append([])
        batches[-1].append(target)
    found = {}
    for batch in batches:
        start = max(0, batch[0] - 0.1)
        selectors = [
            f"gte(t,{at - start:.9f})*(isnan(prev_t)+lt(prev_t,{at - start:.9f}))" for at in batch
        ]
        stamps, decoded = [], []
        with process(
            [
                "-v",
                "info",
                "-threads",
                "2",
                "-ss",
                f"{start:.9f}",
                "-i",
                str(path),
                "-t",
                f"{batch[-1] - start + 1:.9f}",
                "-an",
                "-sn",
                "-filter_threads",
                "1",
                "-vf",
                f"select='{'+'.join(selectors)}',{crop_filter}scale={width}:{height}:flags=area,showinfo",
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "-",
            ],
            cancel,
            timestamps=stamps,
        ) as child:
            for _ in range(capacity + 1):
                raw = frame_bytes(child.stdout, width * height * 3)
                if raw is None:
                    break
                decoded.append(np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy())
            else:
                raise VideoError("视频取帧超过批量上限")
        if len(stamps) != len(decoded):
            raise VideoError("视频帧时间与画面未能对应，不能错配时间线")
        for target in batch:
            selected = next(
                (
                    (start + t, frame)
                    for t, frame in zip(stamps, decoded)
                    if math.isfinite(t) and start + t >= target - 0.0001
                ),
                None,
            )
            if selected:
                found[target] = selected
    return found
