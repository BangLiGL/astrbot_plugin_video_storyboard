"""Bilibili optional sources through the real fetch, cache and evidence pipeline."""

import asyncio
import json
import types
import unittest
from unittest.mock import AsyncMock, patch

import test_chat as base


class SiteModes(unittest.IsolatedAsyncioTestCase):
    setUpClass = classmethod(base.MediaTests.setUpClass.__func__)
    tearDownClass = classmethod(base.MediaTests.tearDownClass.__func__)
    asyncTearDown = base.MediaTests.asyncTearDown

    async def asyncSetUp(self):
        await base.MediaTests.asyncSetUp(self)
        self.ref = {"bvid": "BV1GJ411x7h7", "page": 2}
        self.client = self.analyzer.client = base.bili.BiliClient(self.config)
        self.client.resolve = AsyncMock(side_effect=lambda ref: ref)
        self.client._stream = AsyncMock(return_value=str(self.clip))
        self.client._get = AsyncMock(return_value=b'{"body":[{"from":0,"to":3,"content":"CC"}]}')
        self.sdk = types.SimpleNamespace(
            get_info=AsyncMock(
                return_value={
                    "duration": 1000,
                    "pages": [{"cid": 10, "duration": 992}, {"cid": 20, "duration": 8}],
                    "stat": {"danmaku": 900},
                }
            ),
            get_subtitle=AsyncMock(
                return_value={
                    "subtitles": [{"lan": "ai-zh", "subtitle_url": "https://example.com/cc"}]
                }
            ),
            get_download_url=AsyncMock(return_value={"durl": [{"url": "https://example.com/v"}]}),
        )
        self.preview = AsyncMock(
            return_value={
                "images": ["preview.jpg"],
                "cells": [],
                "sheets": [],
                "scan_interval": None,
                "cuts": [],
                "plan": {"warnings": []},
                "scoring": {"detector": "videoshot"},
                "coverage": {"unique_frames": 1},
                "trimmed_borders": False,
                "preview": {"index_count": 10},
            }
        )
        self.comments = AsyncMock(return_value={"examples": [{"text": "viewer-only"}]})
        for target in (
            patch.object(base.bili.video, "Video", return_value=self.sdk),
            patch(base.PACKAGE + ".preview.preview_storyboard", self.preview),
            patch.object(base.bili, "fetch_danmaku", self.comments),
        ):
            target.start()
            self.addCleanup(target.stop)

    async def read(self):
        return await self.analyzer.understand(self.ref, "group", "scope")

    async def test_preview_and_comments_are_opt_in_scoped_and_cached(self):
        self.config.update(prefer_preview=True, include_danmaku=True)
        record = await self.read()
        self.comments.assert_awaited_once_with(self.client, 20, None)
        self.assertEqual(self.preview.await_args.args[1:4], (self.ref["bvid"], 20, 8))
        self.sdk.get_download_url.assert_not_called()
        self.context.stt.get_text.assert_not_called()
        self.assertEqual(record["visual_source"], "preview")
        self.assertNotIn("viewer-only", str(record))
        args = self.context.llm_generate.call_args.kwargs
        self.assertEqual(args["image_urls"], ["preview.jpg"])
        evidence = json.loads(args["prompt"])
        self.assertEqual(evidence["danmaku"]["examples"][0]["text"], "viewer-only")
        self.assertEqual(evidence["storyboard"]["index"]["index_count"], 10)
        self.assertEqual(evidence["transcript"][0]["text"], "CC")
        await self.read()
        self.config["include_danmaku"] = False
        await self.read()
        self.assertNotIn(
            "danmaku", json.loads(self.context.llm_generate.call_args.kwargs["prompt"])
        )
        self.assertEqual(self.preview.await_count, 2)
        self.config["prefer_preview"] = False
        self.assertEqual((await self.read())["visual_source"], "storyboard")
        self.config["storyboard_detector"] = "classic"
        self.assertEqual((await self.read())["detector"], "classic")
        self.assertEqual(self.sdk.get_download_url.await_count, 2)
        self.comments.assert_awaited_once()

    async def test_mismatched_part_recovers_audio_instead_of_using_preview(self):
        self.config["prefer_preview"] = True
        self.client._get.return_value = b'{"body":[{"from":0,"to":42,"content":"wrong-part"}]}'
        record = await self.read()
        self.preview.assert_not_called()
        self.comments.assert_not_called()
        self.assertEqual(record["site_subtitle"]["status"], "mismatch")
        self.assertEqual(record["transcript_source"], "astrbot_stt_chunks")
        self.assertNotIn("wrong-part", self.context.llm_generate.call_args.kwargs["prompt"])
        self.assertNotIn("wrong-part", str(record))

    async def test_missing_subtitles_keep_configured_stt(self):
        self.config["prefer_preview"] = True
        self.sdk.get_subtitle.return_value = {"subtitles": []}
        record = await self.read()
        self.preview.assert_not_called()
        self.assertEqual(record["transcript_source"], "astrbot_stt_chunks")

    async def test_optional_failures_fall_back_and_cancellation_propagates(self):
        self.config.update(prefer_preview=True, include_danmaku=True)
        self.comments.side_effect = TimeoutError("private")
        self.preview.side_effect = ValueError("private")
        record = await self.read()
        self.assertEqual(record["visual_source"], "storyboard")
        self.assertNotIn("private", str(record))
        self.preview.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.client.fetch(self.ref, self.folder.name, preview_options={})
        self.sdk.get_download_url.assert_awaited_once()

    async def test_missing_part_duration_cannot_use_aggregate(self):
        self.sdk.get_info.return_value["pages"][1].pop("duration")
        with self.assertRaisesRegex(base.bili.VideoError, "时长"):
            await self.read()
        self.sdk.get_subtitle.assert_not_called()
