"""Offline tests for optional, bounded public danmaku evidence."""

import asyncio
import gzip
import json
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from xml.sax.saxutils import escape

import danmaku


def row(at, text, mode=1):
    return f'<d p="{at},{mode},25,0,0,0,SENDER_HASH,MESSAGE_ID">{escape(text)}</d>'


def xml(*entries):
    return (
        '<?xml version="1.0" encoding="UTF-8"?><i><chatid>1</chatid>' + "".join(entries) + "</i>"
    ).encode()


class SummaryTests(unittest.TestCase):
    def test_grouping_privacy_and_contact_filter(self):
        raw = xml(
            row(9, "Ａ Ｂ？"),
            row(1, "ab?"),
            row(4, "我去这居然是重返未来1999的主页背景音乐 & 歌词"),
            row(2, "加我１２３４５"),
            row(2, "微信：abcde"),
            row(2, "代练"),
            row("NaN", "invalid"),
            row(-1, "invalid"),
            row(1, "script", mode=8),
        )
        result = danmaku._summary(raw, 500)
        self.assertEqual((result["received"], result["kept"], result["groups"]), (6, 3, 2))
        self.assertEqual(result["style"], "集中")
        self.assertTrue(result["partial"])
        self.assertEqual(result["examples"][0], {"at": 1, "count": 2, "text": "Ａ Ｂ？"})
        self.assertIn("& 歌词", result["examples"][1]["text"])
        self.assertNotRegex(
            json.dumps(result, ensure_ascii=False), "SENDER_HASH|MESSAGE_ID|代练|微信"
        )

    def test_half_is_distributed_and_samples_include_end(self):
        raw = xml(*(row(i, f"这是第{i}秒出现的一条长评论") for i in reversed(range(20))))
        result = danmaku._summary(raw, 20)
        self.assertEqual(result["top10_ratio"], 0.5)
        self.assertEqual(result["style"], "分散")
        self.assertNotIn("partial", result)
        examples = result["examples"]
        self.assertEqual(len(examples), 8)
        self.assertEqual((examples[0]["at"], examples[-1]["at"]), (0, 19))

    def test_distributed_prefers_discussion_and_caps_text(self):
        raw = xml(
            row(0, "哈哈"), row(1, "哈哈"), *(row(i, "观众" * 100 + str(i)) for i in range(35))
        )
        result = danmaku._summary(raw, None)
        self.assertNotIn("reported_total", result)
        self.assertEqual(result["examples"][-1]["count"], 2)
        self.assertTrue(result["examples"][0]["text"].endswith("…"))
        self.assertLessEqual(max(len(e["text"]) for e in result["examples"]), 72)

    def test_empty_filtered_and_short_only(self):
        self.assertIsNone(danmaku._summary(xml(), None))
        self.assertIsNone(danmaku._summary(xml(row(1, "加我 123456")), None))
        result = danmaku._summary(xml(row(1, "好听！")), 1)
        self.assertEqual(result["examples"][0]["text"], "好听！")

    def test_xml_and_compression_limits(self):
        raw = xml(row(1, "测试"))
        for payload in (
            b'<!DOCTYPE i [<!ENTITY x "text">]><i><d p="1">&x;</d></i>',
            b"<html/>",
            b"<i><d><nested/></d></i>",
            gzip.compress(raw)[:-2],
            zlib.compress(raw) + b"more",
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                danmaku._summary(payload, None)
        with patch.object(danmaku, "_MAX_XML", len(raw) - 1), self.assertRaises(ValueError):
            danmaku._summary(gzip.compress(raw), None)
        with patch.object(danmaku, "_MAX_ROWS", 0), self.assertRaises(ValueError):
            danmaku._summary(raw, None)
        with patch.object(danmaku, "_MAX_DOWNLOAD", len(raw) - 1), self.assertRaises(ValueError):
            danmaku._summary(raw, None)


class FetchTests(unittest.IsolatedAsyncioTestCase):
    async def test_plain_gzip_zlib_and_raw_deflate(self):
        raw = xml(row(1, "不错"))
        for payload in (raw, gzip.compress(raw), zlib.compress(raw), zlib.compress(raw)[2:-4]):
            client = SimpleNamespace(_get=AsyncMock(return_value=payload))
            result = await danmaku.fetch_danmaku(client, 123)
            client._get.assert_awaited_once_with(
                "https://comment.bilibili.com/123.xml", 2 * 1024 * 1024, auto_decompress=False
            )
            self.assertEqual(result["examples"][0]["text"], "不错")

    async def test_no_invalid_cid_request_and_cancellation_propagates(self):
        client = SimpleNamespace(_get=AsyncMock(side_effect=asyncio.CancelledError))
        with self.assertRaises(ValueError):
            await danmaku.fetch_danmaku(client, "../invalid")
        client._get.assert_not_called()
        with self.assertRaises(asyncio.CancelledError):
            await danmaku.fetch_danmaku(client, 123)
