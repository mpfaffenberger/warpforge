"""Independent spec oracle for straight-line Warpforge v0 instructions.

This module intentionally models the ISA directly from ``docs/isa.md`` rather
than calling the emulator. It covers the vector ALU/move instructions,
predication (``setp`` plus one-instruction ``@pN`` guards), and global/shared
memory loads and stores. Control flow and divergence remain out of scope.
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
    WORD_BYTES,
)

DEFAULT_MEMORY_SIZE = 0x10000
DEFAULT_SHARED_SIZE = 0x1000


def _initial_words(
    initial: Sequence[int] | None,
    *,
    size: int,
    name: str,
) -> list[int]:
    word_count = size // WORD_BYTES
    if initial is None:
        return [0] * word_count
    if len(initial) != word_count:
        raise ValueError(
            f"{name} must contain {word_count} words for a {size}-byte space, "
            f"got {len(initial)}"
        )
    words = list(initial)
    for index, value in enumerate(words):
        if not 0 <= value <= MAX_U32:
            raise ValueError(
                f"{name} word {index} out of 32-bit range: {value!r}"
            )
    return words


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
    """Final architectural state predicted by the spec oracle.

    ``memory`` and ``shared`` are tuples of 32-bit words covering the full
    configured global and shared address spaces respectively.
    """

    regs: tuple[tuple[int, ...], ...]
    preds: tuple[int, ...]
    memory: tuple[int, ...] = ()
    shared: tuple[int, ...] = ()


def _check_reg(value: int, *, limit: int, kind: str) -> None:
    if not 0 <= value < limit:
        raise ValueError(f"{kind} out of range: {value}")


def _check_imm(inst: SpecInstruction) -> None:
    if not -2048 <= inst.imm <= 2047:
        raise ValueError(f"signed immediate out of range: {inst.imm}")


def _check_shift(inst: SpecInstruction) -> None:
    if not 0 <= inst.imm <= 31:
        raise ValueError(f"shift amount out of range: {inst.imm}")


def _check_address(address: int, *, size: int, kind: str) -> None:
    if address % WORD_BYTES != 0:
        raise ValueError(
            f"misaligned {kind} access address 0x{address:x}"
        )
    if address + WORD_BYTES > size:
        raise ValueError(
            f"{kind} access out of range: address 0x{address:x} "
            f"(size 0x{size:x})"
        )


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
    elif inst.mnemonic in ("ldg", "stg", "lds", "sts"):
        _check_reg(inst.rd, limit=NUM_VREGS, kind="value register")
        _check_reg(inst.ra, limit=NUM_VREGS, kind="address register")
    else:
        raise ValueError(f"unsupported oracle instruction: {inst.mnemonic!r}")


def execute_spec(
    instructions: Sequence[SpecInstruction],
    *,
    memory_size: int = DEFAULT_MEMORY_SIZE,
    shared_size: int = DEFAULT_SHARED_SIZE,
    initial_memory: Sequence[int] | None = None,
    initial_shared: Sequence[int] | None = None,
) -> OracleState:
    """Execute straight-line instructions from reset and return final state.

    ``initial_memory`` and ``initial_shared`` optionally supply the starting
    global and shared words (full address spaces, little-endian word arrays).
    """
    if memory_size <= 0 or memory_size % WORD_BYTES != 0:
        raise ValueError("memory_size must be a positive multiple of 4")
    if shared_size <= 0 or shared_size % WORD_BYTES != 0:
        raise ValueError("shared_size must be a positive multiple of 4")
    memory = _initial_words(
        initial_memory, size=memory_size, name="initial_memory"
    )
    shared = _initial_words(
        initial_shared, size=shared_size, name="initial_shared"
    )
    regs = [[0] * WARP_WIDTH for _ in range(NUM_VREGS)]
    preds = [0] * NUM_PREDS

    for inst in instructions:
        _validate(inst)
        active = (
            FULL_LANE_MASK
            if inst.guard is None
            else preds[inst.guard] & FULL_LANE_MASK
        )
        active_lanes = [
            lane for lane in range(WARP_WIDTH) if (active >> lane) & 1
        ]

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
        elif inst.mnemonic == "ldg":
            merged = list(regs[inst.rd])
            for lane in active_lanes:
                address = regs[inst.ra][lane]
                _check_address(address, size=memory_size, kind="global")
                merged[lane] = memory[address // WORD_BYTES]
            regs[inst.rd] = merged
        elif inst.mnemonic == "stg":
            addresses: list[tuple[int, int]] = []
            for lane in active_lanes:
                address = regs[inst.ra][lane]
                _check_address(address, size=memory_size, kind="global")
                addresses.append((lane, address))
            for lane, address in addresses:
                memory[address // WORD_BYTES] = regs[inst.rd][lane]
        elif inst.mnemonic == "lds":
            merged = list(regs[inst.rd])
            for lane in active_lanes:
                address = regs[inst.ra][lane]
                _check_address(address, size=shared_size, kind="shared")
                merged[lane] = shared[address // WORD_BYTES]
            regs[inst.rd] = merged
        elif inst.mnemonic == "sts":
            addresses = []
            for lane in active_lanes:
                address = regs[inst.ra][lane]
                _check_address(address, size=shared_size, kind="shared")
                addresses.append((lane, address))
            for lane, address in addresses:
                shared[address // WORD_BYTES] = regs[inst.rd][lane]

    return OracleState(
        regs=tuple(tuple(row) for row in regs),
        preds=tuple(preds),
        memory=tuple(memory),
        shared=tuple(shared),
    )
