"""Offline timeline previews, including real sprite crops and cancellation."""

import asyncio
import importlib
import json
import tempfile
import threading
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

import test_chat as base
from PIL import Image

preview = importlib.import_module(base.PACKAGE + ".preview")


def metadata(**changes):
    data = {
        "index": [0, 0, 2, 6, 11],
        "img_x_len": 2,
        "img_y_len": 2,
        "img_x_size": 160,
        "img_y_size": 90,
        "image": ["//bimp.hdslb.com/a.jpg", "https://i0.hdslb.com/b.jpg"],
        **changes,
    }
    return json.dumps({"code": 0, "data": data}).encode()


def sprite(colors):
    image = Image.new("RGB", (320, 180))
    for i, color in enumerate(colors):
        x, y = i % 2 * 160, i // 2 * 90
        image.paste(color, (x, y, x + 160, y + 90))
    output = BytesIO()
    image.save(output, "JPEG")
    return output.getvalue()


class PreviewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.client = SimpleNamespace(config={"max_file_mb": 2}, _get=AsyncMock())
        self.first = sprite(["red", "green", "blue", "black"])
        self.second = sprite(["yellow"])

    async def run_preview(self, replies, duration=30, **options):
        self.client._get.side_effect = replies
        return await preview.preview_storyboard(
            self.client, "BV1ris26hEa2", 9876, duration, self.root, options
        )

    async def test_repeated_zero_and_partial_last_page_preserve_position(self):
        result = await self.run_preview(
            [metadata(), self.first, self.second],
            storyboard_max_per_sheet=1,
            storyboard_max_images=5,
        )
        calls = self.client._get.await_args_list
        query = parse_qs(urlsplit(calls[0].args[0]).query)
        self.assertEqual(query, {"bvid": ["BV1ris26hEa2"], "cid": ["9876"], "index": ["1"]})
        self.assertEqual(calls[1].args, ("https://bimp.hdslb.com/a.jpg", 2 * 1024**2))
        self.assertEqual(len(calls), 3)
        self.assertEqual(result["scoring"]["detector"], "videoshot")
        self.assertEqual([c["frame_at"] for c in result["cells"]], [0, 0, 2, 6, 11])
        self.assertEqual(result["coverage"]["unique_frames"], 4)
        self.assertEqual(result["preview"]["median_gap"], 3)
        self.assertEqual(result["preview"]["largest_gap"], {"from": 11, "to": 30, "seconds": 19})
        self.assertIn("稀疏", "".join(result["plan"]["warnings"]))
        self.assertTrue(result["cells"][3]["dark"])
        for cell, path, color in zip(
            result["cells"], result["images"], ["red", "green", "blue", "black", "yellow"]
        ):
            self.assertEqual(cell["pixels"], [160, 90])
            self.assertEqual(cell["readability"], "shot")
            self.assertEqual(cell["timing"], "videoshot_index")
            with Image.open(path) as image:
                actual = image.getpixel((80, 60))
                expected = Image.new("RGB", (1, 1), color).getpixel((0, 0))
                self.assertTrue(
                    all(abs(a - b) < 6 for a, b in zip(actual, expected)), (actual, expected)
                )

    async def test_uses_time_not_uniform_tile_numbers_and_skips_unneeded_sheets(self):
        meta = metadata(
            index=[0, 1, 2, 3, 4, 5, 6, 7, 52, 99],
            image=[f"//i0.hdslb.com/{i}.jpg" for i in range(3)],
        )
        result = await self.run_preview(
            [meta, self.first, self.second],
            duration=100,
            storyboard_cells=32,
            storyboard_max_per_sheet=3,
            storyboard_max_images=1,
            storyboard_pixel_budget=200000,
        )
        self.assertEqual([c["frame_at"] for c in result["cells"]], [0, 52, 99])
        self.assertEqual(result["coverage"]["largest_gap"]["seconds"], 52)
        self.assertEqual(result["preview"]["largest_gap"]["seconds"], 47)
        self.assertEqual(result["preview"]["sheets_fetched"], 2)
        self.assertTrue(self.client._get.await_args_list[-1].args[0].endswith("/2.jpg"))
        self.assertEqual(len(result["images"]), 1)
        with Image.open(result["image"]) as image:
            self.assertLessEqual(image.width * image.height, 200000)

    async def test_empty_index_then_valid_response_and_single_tile(self):
        valid = metadata(index=[0], image=["//i0.hdslb.com/one.jpg"])
        with patch.object(preview.asyncio, "sleep", new_callable=AsyncMock) as sleep:
            result = await self.run_preview([metadata(index=[]), valid, self.first])
        sleep.assert_awaited_once()
        self.assertIsNone(result["preview"]["median_gap"])
        self.assertEqual(len(result["cells"]), 1)

    async def test_last_sheet_may_omit_padding_rows_but_not_indexed_rows(self):
        output = BytesIO()
        Image.new("RGB", (320, 90), "yellow").save(output, "JPEG")
        cropped = output.getvalue()
        result = await self.run_preview([metadata(), self.first, cropped])
        self.assertEqual(len(result["cells"]), 5)
        with self.assertRaises(base.bili.VideoError):
            await self.run_preview([metadata(), cropped])
        with self.assertRaises(base.bili.VideoError):
            await self.run_preview([metadata(index=list(range(7))), self.first, cropped])

    async def test_remaining_download_budget_is_passed_to_client(self):
        with patch.object(preview, "_MAX_TOTAL_BYTES", len(self.first) + len(self.second)):
            await self.run_preview([metadata(), self.first, self.second])
        self.assertEqual(self.client._get.await_args_list[-1].args[1], len(self.second))

    async def test_bad_index_retries_bounded_without_fetching_images(self):
        invalid = [
            metadata(index=[]),
            metadata(index=[0] * 9),
            metadata(index=[0] * 4),
            metadata(index=[0, 1, 2, 1, 5]),
            metadata(index=[0, 1, 2, 3, 31]),
            metadata(img_x_size=100000),
            metadata(img_y_len=0),
            metadata(image=["//bimp.hdslb.com/a", "https://hdslb.com.example.org/b"]),
        ]
        with patch.object(preview.asyncio, "sleep", new_callable=AsyncMock):
            for meta in invalid:
                with self.subTest(meta=meta), self.assertRaises(base.bili.VideoError):
                    self.client._get.reset_mock()
                    await self.run_preview([meta] * 3)
                self.assertEqual(self.client._get.await_count, 3)
                self.assertTrue(
                    all("videoshot?" in c.args[0] for c in self.client._get.await_args_list)
                )
        self.assertFalse(list(self.root.iterdir()))

    async def test_malformed_image_and_mismatched_dimensions_fall_back(self):
        for meta, raw in [(metadata(), b"bad"), (metadata(img_y_size=89), self.first)]:
            with self.assertRaises(base.bili.VideoError):
                await self.run_preview([meta, raw])
        self.assertFalse(list(self.root.iterdir()))

    async def test_total_pixel_budget_stops_before_downloading_sheets(self):
        with (
            patch.object(preview, "_MAX_TOTAL_PIXELS", 100000),
            self.assertRaises(base.bili.VideoError),
        ):
            await self.run_preview([metadata()])
        self.assertEqual(self.client._get.await_count, 1)

    async def test_cancellation_during_render_never_writes_files(self):
        started, release, done = threading.Event(), threading.Event(), threading.Event()
        render = preview._render

        def blocked(*args):
            started.set()
            release.wait(5)
            try:
                return render(*args)
            finally:
                done.set()

        with patch.object(preview, "_render", blocked):
            task = asyncio.create_task(self.run_preview([metadata(), self.first, self.second]))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 3))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
            self.assertTrue(await asyncio.to_thread(done.wait, 3))
        self.assertFalse(list(self.root.iterdir()))
