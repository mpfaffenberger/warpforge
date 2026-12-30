"""Disassembler for Warpforge 32-bit instruction words."""

from __future__ import annotations

from collections.abc import Iterable

from .isa import CONDITION_NAMES, MAX_U32, NUM_PREDS, Instruction, Opcode, decode, encode


def format_instruction(inst: Instruction) -> str:
    """Format a decoded instruction using canonical assembly syntax."""
    op = inst.opcode
    if op is Opcode.HALT:
        return "halt"
    if op is Opcode.BAR:
        return "bar"
    if op is Opcode.SETP:
        return (
            f"setp p{inst.rd}, v{inst.ra}, v{inst.rb}, "
            f"{CONDITION_NAMES[inst.imm]}"
        )
    if op is Opcode.GUARD:
        return f"guard p{inst.rd}"
    if op is Opcode.SSY:
        return "ssy"
    if op is Opcode.SYNC:
        return "sync"
    if op is Opcode.BRA:
        return f"bra {inst.imm_signed:+d}"
    if op is Opcode.LID:
        return f"lid v{inst.rd}"
    if op is Opcode.MOVI:
        return f"movi v{inst.rd}, {inst.imm_signed}"
    if op is Opcode.ADDI:
        return f"addi v{inst.rd}, v{inst.ra}, {inst.imm_signed}"
    if op is Opcode.SHLI:
        return f"shli v{inst.rd}, v{inst.ra}, {inst.imm}"
    if op is Opcode.ADD:
        return f"add v{inst.rd}, v{inst.ra}, v{inst.rb}"
    if op is Opcode.MUL:
        return f"mul v{inst.rd}, v{inst.ra}, v{inst.rb}"
    if op is Opcode.LDG:
        return f"ldg v{inst.rd}, v{inst.ra}"
    if op is Opcode.STG:
        return f"stg v{inst.rd}, v{inst.ra}"
    if op is Opcode.LDS:
        return f"lds v{inst.rd}, v{inst.ra}"
    if op is Opcode.STS:
        return f"sts v{inst.rd}, v{inst.ra}"
    raise AssertionError(f"unhandled opcode {op}")


def _canonical_word(inst: Instruction) -> int:
    """Re-encode only the fields defined for this opcode."""
    op = inst.opcode
    if op is Opcode.HALT:
        return encode(op)
    if op is Opcode.BAR:
        return encode(op)
    if op is Opcode.SETP:
        return encode(
            op, rd=inst.rd, ra=inst.ra, rb=inst.rb, imm=inst.imm
        )
    if op is Opcode.GUARD:
        return encode(op, rd=inst.rd)
    if op in (Opcode.SSY, Opcode.SYNC):
        return encode(op)
    if op is Opcode.BRA:
        return encode(op, imm=inst.imm)
    if op is Opcode.LID:
        return encode(op, rd=inst.rd)
    if op is Opcode.MOVI:
        return encode(op, rd=inst.rd, imm=inst.imm)
    if op is Opcode.ADDI:
        return encode(op, rd=inst.rd, ra=inst.ra, imm=inst.imm)
    if op is Opcode.SHLI:
        return encode(op, rd=inst.rd, ra=inst.ra, imm=inst.imm)
    if op in (Opcode.ADD, Opcode.MUL):
        return encode(op, rd=inst.rd, ra=inst.ra, rb=inst.rb)
    if op in (Opcode.LDG, Opcode.STG, Opcode.LDS, Opcode.STS):
        return encode(op, rd=inst.rd, ra=inst.ra)
    raise AssertionError(f"unhandled opcode {op}")


def disassemble_word(word: int) -> str:
    """Disassemble one 32-bit word, falling back to `.word` for data."""
    if not 0 <= word <= MAX_U32:
        raise ValueError(f"instruction word out of range: {word!r}")
    try:
        inst = decode(word)
    except ValueError:
        return f".word 0x{word:08x}"
    if inst.opcode is Opcode.SHLI and inst.imm > 31:
        return f".word 0x{word:08x}"
    if inst.opcode is Opcode.SETP and (
        inst.rd >= NUM_PREDS or inst.imm >= len(CONDITION_NAMES)
    ):
        return f".word 0x{word:08x}"
    if inst.opcode is Opcode.GUARD and inst.rd >= NUM_PREDS:
        return f".word 0x{word:08x}"
    if _canonical_word(inst) != word:
        return f".word 0x{word:08x}"
    return format_instruction(inst)


def disassemble(
    words: Iterable[int],
    *,
    base_address: int = 0,
    show_addresses: bool = False,
) -> str:
    """Disassemble a word stream into assembly text."""
    lines: list[str] = []
    for index, word in enumerate(words):
        text = disassemble_word(word)
        if show_addresses:
            address = base_address + index * 4
            lines.append(f"{address:04x}: {text}")
        else:
            lines.append(text)
    if not lines:
        return ""
    return "\n".join(lines) + "\n"
