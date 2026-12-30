"""Warpforge ISA v0 definitions and instruction encoding.

See docs/isa.md for the human-readable specification.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

WARP_WIDTH = 16
NUM_VREGS = 16
NUM_PREDS = 4
FULL_LANE_MASK = (1 << WARP_WIDTH) - 1

CONDITION_NAMES = ("eq", "ne", "lt", "le", "gt", "ge")
CONDITION_CODES = {name: code for code, name in enumerate(CONDITION_NAMES)}

WORD_BYTES = 4
MAX_U32 = 0xFFFFFFFF

OBJECT_MAGIC = b"WFO1"
OBJECT_HEADER_BYTES = 8

IMM_BITS = 12
IMM_MASK = (1 << IMM_BITS) - 1
IMM_SIGN_BIT = 1 << (IMM_BITS - 1)


class Opcode(IntEnum):
    """v0 opcode values (bits 31..24)."""

    LID = 0x01
    MOVI = 0x02
    ADDI = 0x03
    SHLI = 0x04
    ADD = 0x05
    LDG = 0x06
    STG = 0x07
    LDS = 0x08
    STS = 0x09
    BAR = 0x0A
    SETP = 0x0B
    GUARD = 0x0C
    SSY = 0x0D
    SYNC = 0x0E
    BRA = 0x0F
    MUL = 0x10
    HALT = 0xFF


@dataclass(frozen=True)
class Instruction:
    """A decoded 32-bit instruction."""

    opcode: Opcode
    rd: int = 0
    ra: int = 0
    rb: int = 0
    imm: int = 0

    @property
    def imm_signed(self) -> int:
        """The 12-bit immediate interpreted as signed two's complement."""
        if self.imm & IMM_SIGN_BIT:
            return self.imm - (IMM_MASK + 1)
        return self.imm


def encode(
    opcode: Opcode,
    *,
    rd: int = 0,
    ra: int = 0,
    rb: int = 0,
    imm: int = 0,
) -> int:
    """Pack instruction fields into a 32-bit word."""
    for field_name, value in (("rd", rd), ("ra", ra), ("rb", rb)):
        if not 0 <= value < NUM_VREGS:
            raise ValueError(f"{field_name} register out of range: {value}")
    word = (int(opcode) & 0xFF) << 24
    word |= (rd & 0xF) << 20
    word |= (ra & 0xF) << 16
    word |= (rb & 0xF) << 12
    word |= imm & IMM_MASK
    return word


def decode(word: int) -> Instruction:
    """Unpack a 32-bit word into an Instruction."""
    if not 0 <= word <= MAX_U32:
        raise ValueError(f"instruction word out of range: {word!r}")
    raw_opcode = (word >> 24) & 0xFF
    try:
        opcode = Opcode(raw_opcode)
    except ValueError as exc:
        raise ValueError(
            f"unknown opcode 0x{raw_opcode:02x} in word 0x{word:08x}"
        ) from exc
    return Instruction(
        opcode=opcode,
        rd=(word >> 20) & 0xF,
        ra=(word >> 16) & 0xF,
        rb=(word >> 12) & 0xF,
        imm=word & IMM_MASK,
    )
