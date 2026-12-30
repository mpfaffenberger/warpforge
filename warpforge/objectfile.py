"""Warpforge flat object format (WFO1)."""

from __future__ import annotations

import struct
from collections.abc import Iterable

from .isa import MAX_U32, OBJECT_HEADER_BYTES, OBJECT_MAGIC


class ObjectFormatError(ValueError):
    """Raised when a Warpforge object file is malformed."""


def encode_object(words: Iterable[int]) -> bytes:
    """Serialize a flat list of 32-bit instruction/data words."""
    word_list = list(words)
    for index, word in enumerate(word_list):
        if not 0 <= word <= MAX_U32:
            raise ObjectFormatError(f"word {index} out of range: {word!r}")
    body = b"".join(struct.pack("<I", word) for word in word_list)
    return OBJECT_MAGIC + struct.pack("<I", len(word_list)) + body


def decode_object(data: bytes) -> list[int]:
    """Parse a WFO1 object into its list of 32-bit words."""
    if len(data) < OBJECT_HEADER_BYTES:
        raise ObjectFormatError(
            f"object too short: {len(data)} bytes "
            f"(need {OBJECT_HEADER_BYTES}-byte header)"
        )
    if data[:4] != OBJECT_MAGIC:
        raise ObjectFormatError(
            f"bad object magic: {data[:4]!r} (expected {OBJECT_MAGIC!r})"
        )
    count = struct.unpack_from("<I", data, 4)[0]
    expected_size = OBJECT_HEADER_BYTES + count * 4
    if len(data) < expected_size:
        raise ObjectFormatError(
            f"truncated object: header says {count} words "
            f"({expected_size} bytes), got {len(data)} bytes"
        )
    if len(data) > expected_size:
        raise ObjectFormatError(
            f"trailing bytes in object: expected {expected_size} bytes, got {len(data)}"
        )
    if count == 0:
        return []
    return list(struct.unpack_from(f"<{count}I", data, OBJECT_HEADER_BYTES))
