"""Seeded randomized instruction tests against the spec oracle.

The generator builds straight-line assembly programs from the supported vector
ALU and predication instructions, assembles and runs them in the reference
emulator, and compares the final register and predicate state with
:mod:`warpforge.oracle`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .assembler import assemble
from .emulator import Emulator
from .isa import CONDITION_NAMES, NUM_PREDS, NUM_VREGS, WARP_WIDTH
from .oracle import OracleState, SpecInstruction, execute_spec

SUPPORTED_MNEMONICS = ("lid", "movi", "addi", "shli", "add", "mul", "setp")
_EDGE_IMMEDIATES = (-2048, -2047, -1024, -16, -1, 0, 1, 2, 3, 7, 255, 2047)
_EDGE_SHIFTS = (0, 1, 2, 3, 4, 7, 8, 15, 16, 24, 31)
_DEFAULT_MIN_INSTRUCTIONS = 20
_DEFAULT_MAX_INSTRUCTIONS = 40
_GUARD_PROBABILITY = 0.3


@dataclass(frozen=True)
class RandomCase:
    """One generated assembly program plus the instructions the oracle runs."""

    seed: int
    instructions: tuple[SpecInstruction, ...]
    source: str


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


def _random_instruction(rng: random.Random) -> SpecInstruction:
    mnemonic = rng.choice(SUPPORTED_MNEMONICS)
    guard = (
        rng.randrange(NUM_PREDS)
        if rng.random() < _GUARD_PROBABILITY
        else None
    )
    rd_vector = rng.randrange(NUM_VREGS)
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
    instructions = tuple(_random_instruction(rng) for _ in range(count))
    return RandomCase(
        seed=case_seed,
        instructions=instructions,
        source=render_source(instructions),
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
    return mismatches


def check_case(case: RandomCase, *, case_index: int | None = None) -> None:
    """Assemble and run one case, raising if the emulator differs from the oracle."""
    words = assemble(case.source)
    emulator = Emulator()
    emulator.load_words(words)
    emulator.run()
    expected = execute_spec(case.instructions)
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
