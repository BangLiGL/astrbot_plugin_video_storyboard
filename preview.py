# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SAOS-3624
# Copyright 2026 BangLiGL
"""Adapted from dsh-video-storyboard v0.8.1 src/storyboard/sprite-index.js.

Retain positional index validation and retries. Select and render bounded
preview tiles for AstrBot in Python. See NOTICE and LICENSES/Apache-2.0.txt.
"""

import asyncio
import errno
import json
import math
from bisect import bisect_left
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from statistics import median
from urllib.parse import urlencode, urlsplit

from PIL import Image, ImageDraw

from .bilibili import DiskSpaceError, VideoError, ensure_space
from .engine import frame_coverage
from .sampling import NEEDS, plan_images, readability

_MIB = 1024 * 1024
_MAX_TOTAL_BYTES = 24 * _MIB
_MAX_SHEET_PIXELS = 16_000_000
_MAX_TOTAL_PIXELS = 160_000_000


def _sprite_url(raw):
    url = "https:" + raw if raw.startswith("//") else raw
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (
        parts.scheme not in {"http", "https"}
        or not (host == "hdslb.com" or host.endswith(".hdslb.com"))
        or parts.username is not None
        or parts.port not in {None, 443}
    ):
        raise ValueError("invalid sprite host")
    return parts._replace(scheme="https").geturl()


def _parse_index(raw, duration):
    response = json.loads(raw)
    if response.get("code") != 0:
        raise ValueError("videoshot rejected")
    data = response["data"]
    cols, rows, width, height = (
        int(str(data[key])) for key in ("img_x_len", "img_y_len", "img_x_size", "img_y_size")
    )
    if min(cols, rows, width, height) <= 0 or cols * rows * width * height > _MAX_SHEET_PIXELS:
        raise ValueError("invalid sprite dimensions")
    index, urls = data["index"], data["image"]
    per_sheet = cols * rows
    # Only the last sheet may contain padding. Repeated timestamps are distinct tiles.
    if not (
        isinstance(index, list)
        and isinstance(urls, list)
        and 0 < len(urls) == math.ceil(len(index) / per_sheet)
    ):
        raise ValueError("incomplete sprite index")
    times = [float(str(value)) for value in index]
    if not all(0 <= t <= duration for t in times) or any(b < a for a, b in zip(times, times[1:])):
        raise ValueError("invalid sprite times")
    return times, [_sprite_url(url) for url in urls], (cols, rows, width, height)


async def _index(client, bvid, cid, duration):
    query = urlencode({"bvid": bvid, "cid": cid, "index": 1})
    for attempt in range(3):
        if attempt:
            await asyncio.sleep(0.3 * attempt)
        raw = await client._get("https://api.bilibili.com/x/player/videoshot?" + query, 512 * 1024)
        try:
            return _parse_index(raw, duration)
        except (ValueError, KeyError, TypeError, AttributeError):
            if attempt == 2:
                raise VideoError("B站预览时间索引缺失或与图格不匹配") from None


def _select(times, count):
    """Sample in time order while retaining the original positional tile numbers."""
    if count == len(times):
        return list(range(count))
    selected = []
    for i in range(count):
        target = times[0] + (times[-1] - times[0]) * (i / (count - 1) if count > 1 else 0.5)
        lo = selected[-1] + 1 if selected else 0
        hi = len(times) - count + i
        at = bisect_left(times, target, lo, hi)
        if at > lo and target - times[at - 1] <= times[at] - target:
            at -= 1
        selected.append(at)
    return selected


def _crop(raw, geometry, wanted, valid_cells):
    cols, rows, width, height = geometry
    tiles = {}
    with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as sprite:
        # The final sprite may omit whole unused rows. Its column stride is fixed.
        if (
            sprite.width != cols * width
            or sprite.height % height
            or not math.ceil(valid_cells / cols) <= sprite.height // height <= rows
        ):
            raise VideoError("B站预览图尺寸与索引不匹配")
        for index, size in wanted:
            pos = index % (cols * rows)
            x, y = pos % cols * width, pos // cols * height
            tile = sprite.crop((x, y, x + width, y + height)).convert("RGB")
            tile.thumbnail(size)
            tiles[index] = tile
    return tiles


def _render(plan, tiles, times):
    cells, sheets, encoded = [], [], []
    selected = sorted(tiles)
    for page, (count, layout) in enumerate(zip(plan["counts"], plan["layouts"]), 1):
        batch = selected[len(cells) : len(cells) + count]
        width = min(layout["cell_width"], max(tiles[i].width for i in batch)) + 6
        height = min(layout["cell_height"], max(tiles[i].height for i in batch)) + 34
        sheet = Image.new(
            "RGB", (width * layout["columns"], height * layout["rows"] + 24), "#121720"
        )
        draw = ImageDraw.Draw(sheet)
        draw.text((6, 5), f"Preview {page}/{len(plan['counts'])}", fill="#ffd465")
        for offset, index in enumerate(batch):
            tile = tiles[index]
            at = times[index]
            number = len(cells) + 1
            x = offset % layout["columns"] * width
            y = 24 + offset // layout["columns"] * height
            sheet.paste(tile, (x + (width - tile.width) // 2, y + 3))
            draw.text((x + 5, y + height - 24), f"#{number}  ~{at:g}s", fill="#ffd465")
            dark = sum(tile.convert("L").histogram()[:12]) > tile.width * tile.height * 0.995
            cells.append(
                {
                    "cell": number,
                    "image": page,
                    "from": at,
                    "to": at,
                    "frame_at": at,
                    "timing": "videoshot_index",
                    "readability": readability(*tile.size),
                    "pixels": list(tile.size),
                    "dark": dark,
                }
            )
        sheets.append(
            {
                "image": page,
                "width": sheet.width,
                "height": sheet.height,
                "cells": count,
                "from": times[batch[0]],
                "to": times[batch[-1]],
            }
        )
        output = BytesIO()
        sheet.save(output, "JPEG", quality=88)
        encoded.append(output.getvalue())
    return cells, sheets, encoded


async def preview_storyboard(client, bvid, cid, duration, directory, options):
    """Fetch only sampled sheets. The caller sets the deadline and handles decode fallback."""
    try:
        duration = float(duration)
        if not math.isfinite(duration) or duration <= 0:
            raise VideoError("缺少有效的预览时长")
        times, urls, geometry = await _index(client, bvid, cid, duration)
        cols, rows, width, height = geometry
        plan = plan_images(
            min(len(times), int(options.get("storyboard_cells", 12))),
            width / height,
            options.get("storyboard_pixel_budget", 1200000),
            options.get("storyboard_readability", "scene"),
            options.get("storyboard_max_per_sheet", 0),
            options.get("storyboard_max_images", 4),
        )
        selected = _select(times, plan["actual_cells"])
        sizes = [
            (layout["cell_width"], layout["cell_height"])
            for count, layout in zip(plan["counts"], plan["layouts"])
            for _ in range(count)
        ]
        wanted = defaultdict(list)
        for index, size in zip(selected, sizes):
            wanted[index // (cols * rows)].append((index, size))
        if len(wanted) * cols * rows * width * height > _MAX_TOTAL_PIXELS:
            raise VideoError("预览图超出解码预算")
        limit = min(8, max(1, int(getattr(client, "config", {}).get("max_file_mb", 150)))) * _MIB
        remaining = _MAX_TOTAL_BYTES
        tiles = {}
        for page, requests in wanted.items():
            if remaining <= 0:
                raise VideoError("预览图超出下载预算")
            raw = await client._get(urls[page], min(limit, remaining))
            remaining -= len(raw)
            valid_cells = min(cols * rows, len(times) - page * cols * rows)
            tiles.update(await asyncio.to_thread(_crop, raw, geometry, requests, valid_cells))
        cells, sheets, encoded = await asyncio.to_thread(_render, plan, tiles, times)
        # A cancelled worker must never recreate files after the caller cleans the temp dir.
        ensure_space(directory, sum(map(len, encoded)))
        images = []
        for page, content in enumerate(encoded, 1):
            path = Path(directory) / f"preview-{page}.jpg"
            try:
                path.write_bytes(content)
            except OSError as exc:
                if exc.errno == errno.ENOSPC:
                    raise DiskSpaceError("保存预览图时磁盘空间不足") from None
                raise
            images.append(str(path))
    except VideoError:
        raise
    except Exception:
        raise VideoError("无法获取或读取B站预览图") from None

    coverage = frame_coverage([times[i] for i in selected], duration)
    gap = frame_coverage(times, duration)["largest_gap"]
    diffs = [b - a for a, b in zip(times, times[1:])]
    # plan_images' full-video sampling description applies only to decoded video.
    warnings = ["进度条预览只供定位，时间近似，可能遗漏动作，不能据此抄录小字或数字"]
    if len(selected) < len(times):
        warnings.append(f"仅选用{len(selected)}/{len(times)}个预览格，未送入的画面无法确认")
    if gap["seconds"] > 10:
        warnings.append(f"预览索引稀疏，最长空档{gap['seconds']:g}秒，可能漏掉整段内容")
    levels = ["composition", *NEEDS]
    if any(levels.index(c["readability"]) < levels.index(plan["need"]) for c in cells):
        warnings.append("预览图实际清晰度低于目标可读性")
    if any(c["dark"] for c in cells):
        warnings.append("存在近黑预览格，不代表对应时段没有内容")
    return {
        "source": "videoshot",
        "image": images[0],
        "images": images,
        "cells": cells,
        "sheets": sheets,
        "duration": duration,
        "cuts": [],
        "scan_interval": None,
        "scan_frames": 0,
        "letterbox_fraction": None,
        "trimmed_borders": None,
        "scoring": {"detector": "videoshot"},
        "coverage": coverage,
        "preview": {
            "index_count": len(times),
            "median_gap": median(diffs) if diffs else None,
            "largest_gap": gap,
            "cell_pixels": [width, height],
            "sheets_fetched": len(wanted),
        },
        "plan": {
            **{k: v for k, v in plan.items() if k not in {"layouts", "counts"}},
            "warnings": warnings,
        },
    }
