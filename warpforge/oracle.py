"""Independent spec oracle for straight-line Warpforge v0 instructions.

This module intentionally models the ISA directly from ``docs/isa.md`` rather
than calling the emulator. It currently covers the vector ALU/move instructions
and predication (``setp`` plus one-instruction ``@pN`` guards).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .isa import (
    CONDITION_NAMES,
    FULL_LANE_MASK,
    MAX_U32,
    NUM_PREDS,
    NUM_VREGS,
    WARP_WIDTH,
)


@dataclass(frozen=True)
class SpecInstruction:
    """One structured instruction for the spec oracle and random generator."""

    mnemonic: str
    rd: int = 0
    ra: int = 0
    rb: int = 0
    imm: int = 0
    condition: int = 0
    guard: int | None = None


@dataclass(frozen=True)
class OracleState:
    """Final architectural state predicted by the spec oracle."""

    regs: tuple[tuple[int, ...], ...]
    preds: tuple[int, ...]


def _check_reg(value: int, *, limit: int, kind: str) -> None:
    if not 0 <= value < limit:
        raise ValueError(f"{kind} out of range: {value}")


def _check_imm(inst: SpecInstruction) -> None:
    if not -2048 <= inst.imm <= 2047:
        raise ValueError(f"signed immediate out of range: {inst.imm}")


def _check_shift(inst: SpecInstruction) -> None:
    if not 0 <= inst.imm <= 31:
        raise ValueError(f"shift amount out of range: {inst.imm}")


def _compare(condition: int, left: int, right: int) -> bool:
    if condition == 0:
        return left == right
    if condition == 1:
        return left != right
    if condition == 2:
        return left < right
    if condition == 3:
        return left <= right
    if condition == 4:
        return left > right
    if condition == 5:
        return left >= right
    raise ValueError(f"invalid condition code: {condition}")


def _validate(inst: SpecInstruction) -> None:
    if inst.guard is not None:
        _check_reg(inst.guard, limit=NUM_PREDS, kind="guard predicate")
    if inst.mnemonic == "lid":
        _check_reg(inst.rd, limit=NUM_VREGS, kind="destination register")
    elif inst.mnemonic == "movi":
        _check_reg(inst.rd, limit=NUM_VREGS, kind="destination register")
        _check_imm(inst)
    elif inst.mnemonic == "addi":
        _check_reg(inst.rd, limit=NUM_VREGS, kind="destination register")
        _check_reg(inst.ra, limit=NUM_VREGS, kind="source register")
        _check_imm(inst)
    elif inst.mnemonic == "shli":
        _check_reg(inst.rd, limit=NUM_VREGS, kind="destination register")
        _check_reg(inst.ra, limit=NUM_VREGS, kind="source register")
        _check_shift(inst)
    elif inst.mnemonic in ("add", "mul"):
        _check_reg(inst.rd, limit=NUM_VREGS, kind="destination register")
        _check_reg(inst.ra, limit=NUM_VREGS, kind="source register")
        _check_reg(inst.rb, limit=NUM_VREGS, kind="source register")
    elif inst.mnemonic == "setp":
        _check_reg(inst.rd, limit=NUM_PREDS, kind="predicate register")
        _check_reg(inst.ra, limit=NUM_VREGS, kind="source register")
        _check_reg(inst.rb, limit=NUM_VREGS, kind="source register")
        if not 0 <= inst.condition < len(CONDITION_NAMES):
            raise ValueError(f"invalid condition code: {inst.condition}")
    else:
        raise ValueError(f"unsupported oracle instruction: {inst.mnemonic!r}")


def execute_spec(instructions: Sequence[SpecInstruction]) -> OracleState:
    """Execute straight-line instructions from reset and return final state."""
    regs = [[0] * WARP_WIDTH for _ in range(NUM_VREGS)]
    preds = [0] * NUM_PREDS

    for inst in instructions:
        _validate(inst)
        active = (
            FULL_LANE_MASK
            if inst.guard is None
            else preds[inst.guard] & FULL_LANE_MASK
        )

        if inst.mnemonic == "lid":
            old = regs[inst.rd]
            computed = list(range(WARP_WIDTH))
            regs[inst.rd] = [
                computed[lane] if (active >> lane) & 1 else old[lane]
                for lane in range(WARP_WIDTH)
            ]
        elif inst.mnemonic == "movi":
            value = inst.imm & MAX_U32
            old = regs[inst.rd]
            regs[inst.rd] = [
                value if (active >> lane) & 1 else old[lane]
                for lane in range(WARP_WIDTH)
            ]
        elif inst.mnemonic == "addi":
            old = regs[inst.rd]
            source = regs[inst.ra]
            immediate = inst.imm
            regs[inst.rd] = [
                ((source[lane] + immediate) & MAX_U32)
                if (active >> lane) & 1
                else old[lane]
                for lane in range(WARP_WIDTH)
            ]
        elif inst.mnemonic == "shli":
            old = regs[inst.rd]
            source = regs[inst.ra]
            shift = inst.imm
            regs[inst.rd] = [
                ((source[lane] << shift) & MAX_U32)
                if (active >> lane) & 1
                else old[lane]
                for lane in range(WARP_WIDTH)
            ]
        elif inst.mnemonic in ("add", "mul"):
            old = regs[inst.rd]
            left = regs[inst.ra]
            right = regs[inst.rb]
            if inst.mnemonic == "add":
                computed = [
                    (left[lane] + right[lane]) & MAX_U32
                    for lane in range(WARP_WIDTH)
                ]
            else:
                computed = [
                    (left[lane] * right[lane]) & MAX_U32
                    for lane in range(WARP_WIDTH)
                ]
            regs[inst.rd] = [
                computed[lane] if (active >> lane) & 1 else old[lane]
                for lane in range(WARP_WIDTH)
            ]
        elif inst.mnemonic == "setp":
            computed_mask = 0
            left = regs[inst.ra]
            right = regs[inst.rb]
            for lane in range(WARP_WIDTH):
                if _compare(inst.condition, left[lane], right[lane]):
                    computed_mask |= 1 << lane
            old_mask = preds[inst.rd]
            preds[inst.rd] = (old_mask & ~active) | (computed_mask & active)

    return OracleState(
        regs=tuple(tuple(row) for row in regs),
        preds=tuple(preds),
    )
