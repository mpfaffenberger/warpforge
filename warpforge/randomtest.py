"""Seeded randomized instruction tests against the spec oracle.

The generator builds straight-line assembly programs from the supported vector
ALU, predication, and global/shared memory instructions, seeds deterministic
initial data memory, assembles and runs them in the reference emulator, and
compares the final register, predicate, and memory state with
:mod:`warpforge.oracle`.
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass

from .assembler import assemble
from .emulator import Emulator
from .isa import CONDITION_NAMES, NUM_PREDS, NUM_VREGS, WARP_WIDTH, WORD_BYTES
from .oracle import OracleState, SpecInstruction, execute_spec

SUPPORTED_MNEMONICS = (
    "lid",
    "movi",
    "addi",
    "shli",
    "add",
    "mul",
    "setp",
    "ldg",
    "stg",
    "lds",
    "sts",
)
MEMORY_MNEMONICS = ("ldg", "stg", "lds", "sts")
_EDGE_IMMEDIATES = (-2048, -2047, -1024, -16, -1, 0, 1, 2, 3, 7, 255, 2047)
_EDGE_SHIFTS = (0, 1, 2, 3, 4, 7, 8, 15, 16, 24, 31)
_EDGE_WORDS = (
    0,
    1,
    2,
    0x7FFFFFFF,
    0x80000000,
    0xFFFFFFFF,
    0xDEADBEEF,
)
_DEFAULT_MIN_INSTRUCTIONS = 20
_DEFAULT_MAX_INSTRUCTIONS = 40
_GUARD_PROBABILITY = 0.3

# Random destination writes are confined to v0-v11 so v12-v15 keep safe
# addresses for memory instructions. The prologue seeds two lane-strided
# address registers and two uniform address registers (which collide with
# lane 8's slot) for global and shared memory.
VALUE_REGISTERS = tuple(range(12))
GLOBAL_ADDRESS_REGISTERS = (12, 13)
SHARED_ADDRESS_REGISTERS = (14, 15)
GLOBAL_DATA_BASE = 0x400
SHARED_DATA_BASE = 0x40
GLOBAL_UNIFORM_ADDRESS = GLOBAL_DATA_BASE + (WARP_WIDTH // 2) * WORD_BYTES
SHARED_UNIFORM_ADDRESS = SHARED_DATA_BASE + (WARP_WIDTH // 2) * WORD_BYTES
_DATA_WORDS = WARP_WIDTH

_PROLOGUE = (
    SpecInstruction("lid", rd=12),
    SpecInstruction("shli", rd=12, ra=12, imm=2),
    SpecInstruction("addi", rd=12, ra=12, imm=GLOBAL_DATA_BASE),
    SpecInstruction("movi", rd=13, imm=GLOBAL_UNIFORM_ADDRESS),
    SpecInstruction("lid", rd=14),
    SpecInstruction("shli", rd=14, ra=14, imm=2),
    SpecInstruction("addi", rd=14, ra=14, imm=SHARED_DATA_BASE),
    SpecInstruction("movi", rd=15, imm=SHARED_UNIFORM_ADDRESS),
)


@dataclass(frozen=True)
class RandomCase:
    """One generated assembly program plus the instructions the oracle runs."""

    seed: int
    instructions: tuple[SpecInstruction, ...]
    source: str
    initial_memory: tuple[tuple[int, int], ...] = ()
    initial_shared: tuple[tuple[int, int], ...] = ()


class RandomTestFailure(RuntimeError):
    """Raised when emulator state disagrees with the spec oracle."""

    def __init__(
        self,
        message: str,
        *,
        seed: int | None = None,
        case_index: int | None = None,
    ):
        super().__init__(message)
        self.seed = seed
        self.case_index = case_index


def _random_immediate(rng: random.Random) -> int:
    if rng.random() < 0.4:
        return rng.choice(_EDGE_IMMEDIATES)
    return rng.randint(-2048, 2047)


def _random_shift(rng: random.Random) -> int:
    if rng.random() < 0.5:
        return rng.choice(_EDGE_SHIFTS)
    return rng.randrange(32)


def _random_word(rng: random.Random) -> int:
    if rng.random() < 0.35:
        return rng.choice(_EDGE_WORDS)
    return rng.getrandbits(32)


def _random_instruction(rng: random.Random) -> SpecInstruction:
    mnemonic = rng.choice(SUPPORTED_MNEMONICS)
    guard = (
        rng.randrange(NUM_PREDS)
        if rng.random() < _GUARD_PROBABILITY
        else None
    )
    rd_vector = rng.choice(VALUE_REGISTERS)
    ra = rng.randrange(NUM_VREGS)
    rb = rng.randrange(NUM_VREGS)
    if mnemonic == "lid":
        return SpecInstruction(mnemonic, rd=rd_vector, guard=guard)
    if mnemonic == "movi":
        return SpecInstruction(
            mnemonic, rd=rd_vector, imm=_random_immediate(rng), guard=guard
        )
    if mnemonic == "addi":
        return SpecInstruction(
            mnemonic,
            rd=rd_vector,
            ra=ra,
            imm=_random_immediate(rng),
            guard=guard,
        )
    if mnemonic == "shli":
        return SpecInstruction(
            mnemonic,
            rd=rd_vector,
            ra=ra,
            imm=_random_shift(rng),
            guard=guard,
        )
    if mnemonic in ("add", "mul"):
        return SpecInstruction(
            mnemonic, rd=rd_vector, ra=ra, rb=rb, guard=guard
        )
    if mnemonic in MEMORY_MNEMONICS:
        address_registers = (
            GLOBAL_ADDRESS_REGISTERS
            if mnemonic in ("ldg", "stg")
            else SHARED_ADDRESS_REGISTERS
        )
        return SpecInstruction(
            mnemonic,
            rd=rd_vector,
            ra=rng.choice(address_registers),
            guard=guard,
        )
    return SpecInstruction(
        mnemonic,
        rd=rng.randrange(NUM_PREDS),
        ra=ra,
        rb=rb,
        condition=rng.randrange(len(CONDITION_NAMES)),
        guard=guard,
    )


def format_spec_instruction(inst: SpecInstruction) -> str:
    """Render one structured instruction as canonical assembly syntax."""
    mnemonic = inst.mnemonic
    if mnemonic == "lid":
        text = f"lid v{inst.rd}"
    elif mnemonic == "movi":
        text = f"movi v{inst.rd}, {inst.imm}"
    elif mnemonic == "addi":
        text = f"addi v{inst.rd}, v{inst.ra}, {inst.imm}"
    elif mnemonic == "shli":
        text = f"shli v{inst.rd}, v{inst.ra}, {inst.imm}"
    elif mnemonic in ("add", "mul"):
        text = f"{mnemonic} v{inst.rd}, v{inst.ra}, v{inst.rb}"
    elif mnemonic == "setp":
        condition = CONDITION_NAMES[inst.condition]
        text = f"setp p{inst.rd}, v{inst.ra}, v{inst.rb}, {condition}"
    elif mnemonic in MEMORY_MNEMONICS:
        text = f"{mnemonic} v{inst.rd}, v{inst.ra}"
    else:
        raise ValueError(f"unsupported random instruction: {mnemonic!r}")
    if inst.guard is not None:
        return f"@p{inst.guard} {text}"
    return text


def render_source(
    instructions: tuple[SpecInstruction, ...] | list[SpecInstruction],
) -> str:
    """Render instructions and a final ``halt`` as assembly source."""
    lines = [format_spec_instruction(inst) for inst in instructions]
    lines.append("halt")
    return "\n".join(lines) + "\n"


def _initial_data(
    rng: random.Random, base: int
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (base + index * WORD_BYTES, _random_word(rng))
        for index in range(_DATA_WORDS)
    )


def generate_case(
    case_seed: int,
    *,
    min_instructions: int = _DEFAULT_MIN_INSTRUCTIONS,
    max_instructions: int = _DEFAULT_MAX_INSTRUCTIONS,
) -> RandomCase:
    """Generate one deterministic random case from ``case_seed``."""
    if min_instructions <= 0:
        raise ValueError("min_instructions must be positive")
    if max_instructions < min_instructions:
        raise ValueError("max_instructions must be >= min_instructions")
    rng = random.Random(case_seed)
    count = rng.randint(min_instructions, max_instructions)
    if len(_PROLOGUE) + count + 1 > GLOBAL_DATA_BASE // WORD_BYTES:
        raise ValueError("program is too large for the generated data region")
    body = tuple(_random_instruction(rng) for _ in range(count))
    instructions = _PROLOGUE + body
    initial_memory = _initial_data(rng, GLOBAL_DATA_BASE)
    initial_shared = _initial_data(rng, SHARED_DATA_BASE)
    return RandomCase(
        seed=case_seed,
        instructions=instructions,
        source=render_source(instructions),
        initial_memory=initial_memory,
        initial_shared=initial_shared,
    )


def _describe_mismatches(expected: OracleState, emulator: Emulator) -> list[str]:
    mismatches: list[str] = []
    for reg in range(NUM_VREGS):
        for lane in range(WARP_WIDTH):
            actual = emulator.regs[reg][lane]
            wanted = expected.regs[reg][lane]
            if actual != wanted:
                mismatches.append(
                    f"v{reg}[{lane}]: emulator={actual}, oracle={wanted}"
                )
    for pred in range(NUM_PREDS):
        actual = emulator.preds[pred]
        wanted = expected.preds[pred]
        if actual != wanted:
            mismatches.append(
                f"p{pred}: emulator=0x{actual:04x}, oracle=0x{wanted:04x}"
            )
    if expected.memory:
        memory_words = struct.unpack(
            f"<{len(emulator.memory) // WORD_BYTES}I", emulator.memory
        )
        if memory_words != expected.memory:
            for index, (actual, wanted) in enumerate(
                zip(memory_words, expected.memory, strict=True)
            ):
                if actual != wanted:
                    mismatches.append(
                        f"mem[0x{index * WORD_BYTES:04x}]: "
                        f"emulator={actual}, oracle={wanted}"
                    )
    if expected.shared:
        shared_words = struct.unpack(
            f"<{len(emulator.shared) // WORD_BYTES}I", emulator.shared
        )
        if shared_words != expected.shared:
            for index, (actual, wanted) in enumerate(
                zip(shared_words, expected.shared, strict=True)
            ):
                if actual != wanted:
                    mismatches.append(
                        f"smem[0x{index * WORD_BYTES:04x}]: "
                        f"emulator={actual}, oracle={wanted}"
                    )
    return mismatches


def check_case(case: RandomCase, *, case_index: int | None = None) -> None:
    """Assemble and run one case, raising if the emulator differs from the oracle."""
    words = assemble(case.source)
    emulator = Emulator()
    emulator.load_words(words)
    initial_memory = [0] * (len(emulator.memory) // WORD_BYTES)
    for index, word in enumerate(words):
        initial_memory[index] = word
    for address, value in case.initial_memory:
        emulator.write_words(address, [value])
        initial_memory[address // WORD_BYTES] = value
    initial_shared = [0] * (len(emulator.shared) // WORD_BYTES)
    for address, value in case.initial_shared:
        emulator.write_shared_words(address, [value])
        initial_shared[address // WORD_BYTES] = value
    emulator.run()
    expected = execute_spec(
        case.instructions,
        memory_size=len(emulator.memory),
        shared_size=len(emulator.shared),
        initial_memory=initial_memory,
        initial_shared=initial_shared,
    )
    mismatches = _describe_mismatches(expected, emulator)
    if not mismatches:
        return
    header = f"random case seed {case.seed}"
    if case_index is not None:
        header += f" (case {case_index})"
    shown = "; ".join(mismatches[:8])
    if len(mismatches) > 8:
        shown += f"; ... ({len(mismatches)} mismatches total)"
    message = f"{header}: {shown}\nsource:\n{case.source.rstrip()}"
    raise RandomTestFailure(message, seed=case.seed, case_index=case_index)


def run_random_tests(cases: int, seed: int = 0) -> list[RandomCase]:
    """Run ``cases`` deterministic cases starting at base ``seed``."""
    if cases <= 0:
        raise ValueError("cases must be positive")
    generated: list[RandomCase] = []
    for index in range(cases):
        case_seed = seed + index
        case = generate_case(case_seed)
        generated.append(case)
        try:
            check_case(case, case_index=index)
        except RandomTestFailure as exc:
            raise RandomTestFailure(
                f"{exc}\nreproduce with: "
                f"python3 -m warpforge fuzz --cases 1 --seed {case_seed}",
                seed=case_seed,
                case_index=index,
            ) from exc
    return generated
