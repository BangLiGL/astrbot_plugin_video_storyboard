# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SAOS-3624
# Copyright 2026 BangLiGL
"""Adapt upstream v0.8.1 danmaku grouping for small, anonymous AstrBot samples.

Only the summary leaves this module. XML, sender hashes and message IDs are
never used as evidence. See NOTICE and LICENSES/Apache-2.0.txt.
"""

import asyncio
import math
import re
import unicodedata
import zlib
from xml.parsers import expat

_MAX_DOWNLOAD = 2 * 1024 * 1024
_MAX_XML = 4 * 1024 * 1024
_MAX_ROWS = 20000
_MAX_EXAMPLES = 8
_MAX_CHARS = 72
_STRONG = re.compile(
    r"1[3-9]\d{9}|(?:绿泡|微信|vx|v信|企鹅|qq):?[0-9a-z_-]{5,}|直充|代充|接单|代刷|包过|代练"
)
_WEAK = re.compile(r"私信|加我|加微|看我主页|主页有|关注我")
_CONTACT = re.compile(r"\d{5,}|[a-z]{4,}\d{4,}")


def _xml_bytes(raw):
    """Accept plain XML, gzip, zlib and Bilibili's sometimes unlabelled raw DEFLATE."""
    if len(raw) > _MAX_DOWNLOAD:
        raise ValueError("弹幕响应过大")
    # A raw DEFLATE block can also begin with a single '<' byte.
    if raw.removeprefix(b"\xef\xbb\xbf").lstrip().startswith((b"<?xml", b"<i", b"<!")):
        return raw
    for window in (32 + zlib.MAX_WBITS, -zlib.MAX_WBITS):
        decoder = zlib.decompressobj(window)
        try:
            data = decoder.decompress(raw, _MAX_XML + 1)
        except zlib.error:
            continue
        if len(data) > _MAX_XML or not decoder.eof or decoder.unused_data:
            raise ValueError("弹幕压缩数据过大或不完整")
        return data
    raise ValueError("弹幕数据格式无效")


def _rows(raw):
    # Parse only direct <i><d p="seconds,mode,...">text</d></i> entries.
    # Avoid building an unbounded element tree or expanding declared entities.
    parser = expat.ParserCreate("UTF-8")
    rows = []
    depth = seen = 0
    at = None
    content = ""

    def reject(*_):
        raise ValueError("弹幕 XML 结构无效")

    def start(name, attrs):
        nonlocal depth, at, seen
        depth += 1
        if (depth == 1 and name != "i") or depth > 2:
            reject()
        if depth != 2 or name != "d":
            return
        seen += 1
        if seen > _MAX_ROWS:
            raise ValueError("弹幕条数过多")
        fields = attrs.get("p", "").split(",", 2)
        if len(fields) > 1 and fields[1] not in {"1", "2", "3", "4", "5", "6"}:
            return  # Exclude advanced animation, script and other non-chat payloads.
        try:
            seconds = float(fields[0])
        except ValueError:
            return
        if math.isfinite(seconds) and 0 <= seconds <= 2147483647:
            at = round(seconds, 1)

    def characters(value):
        nonlocal at, content
        if at is not None:
            if len(content) + len(value) > 512:
                at, content = None, ""
            else:
                content += value

    def end(name):
        nonlocal depth, at, content
        if name == "d" and at is not None:
            text = " ".join(content.split())
            if text:
                rows.append((at, text))
            at, content = None, ""
        depth -= 1

    parser.StartDoctypeDeclHandler = reject
    parser.StartElementHandler = start
    parser.CharacterDataHandler = characters
    parser.EndElementHandler = end
    parser.Parse(_xml_bytes(raw), True)
    return rows


def _spread(items, limit):
    """Sample chronologically ordered comments, including the last when possible."""
    if len(items) <= limit:
        return items
    if limit <= 1:
        return items[:limit]
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


def _summary(raw, reported_total):
    rows = _rows(raw)
    groups = {}
    kept = 0
    for at, text in rows:
        key = "".join(unicodedata.normalize("NFKC", text).split()).lower()
        if not key or _STRONG.search(key) or (_WEAK.search(key) and _CONTACT.search(key)):
            continue
        kept += 1
        group = groups.setdefault(key, {"at": at, "count": 0, "text": text})
        group["count"] += 1
        group["at"] = min(group["at"], at)
        if len(text) > len(group["text"]):
            group["text"] = text
    if not kept:
        return None

    ranked = sorted(groups.values(), key=lambda g: (-g["count"], g["at"]))
    ratio = sum(g["count"] for g in ranked[:10]) / kept
    concentrated = ratio > 0.5
    repeated = [g for g in ranked if g["count"] > 1]
    singles = sorted(
        (g for key, g in groups.items() if g["count"] == 1 and len(key) >= 10),
        key=lambda g: g["at"],
    )
    if not repeated and not singles:
        singles = ranked  # Even a small sample may consist entirely of short reactions.
    # Reserve space for both kinds when available, then fill from the other.
    n_repeats = min(len(repeated), max(5 if concentrated else 3, _MAX_EXAMPLES - len(singles)))
    frequent = repeated[:n_repeats]
    tail = _spread(singles, _MAX_EXAMPLES - n_repeats)
    examples = frequent + tail if concentrated else tail + frequent
    for entry in examples:
        if len(entry["text"]) > _MAX_CHARS:
            entry["text"] = entry["text"][: _MAX_CHARS - 1] + "…"

    summary = {
        "source": "B站公开弹幕样本（观众观点）",
        "received": len(rows),
        "kept": kept,
        "groups": len(groups),
        "top10_ratio": round(ratio, 4),
        "style": "集中" if concentrated else "分散",
        "examples": examples,
    }
    # Site counts can lag. A multi-part video's total must not be used for one part.
    if isinstance(reported_total, int) and 0 < reported_total <= 2**63 - 1:
        summary["reported_total"] = reported_total
        if len(rows) < reported_total * 0.98:
            summary["partial"] = True
    return summary


async def fetch_danmaku(client, cid, reported_total=None):
    """Return a compact sample or None. The caller handles optional network/parse failures."""
    if not re.fullmatch(r"[1-9][0-9]{0,19}", str(cid)):
        raise ValueError("弹幕 cid 无效")
    raw = await asyncio.wait_for(
        client._get(
            f"https://comment.bilibili.com/{cid}.xml", _MAX_DOWNLOAD, auto_decompress=False
        ),
        timeout=6,
    )
    if not raw:
        return None
    return await asyncio.to_thread(_summary, raw, reported_total)
