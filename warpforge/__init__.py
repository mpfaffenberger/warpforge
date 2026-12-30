"""Warpforge reference assembler and emulator."""

from .assembler import AssemblyError, assemble
from .disassembler import disassemble, disassemble_word
from .emulator import EmulationError, Emulator, TraceRecord
from .isa import CONDITION_NAMES, NUM_PREDS, NUM_VREGS, WARP_WIDTH, Opcode
from .objectfile import ObjectFormatError, decode_object, encode_object
from .oracle import OracleState, SpecInstruction, execute_spec
from .randomtest import (
    RandomCase,
    RandomTestFailure,
    check_case,
    generate_case,
    run_random_tests,
)
from .runtime import (
    DEFAULT_BUFFER_BASE,
    Buffer,
    KernelRuntime,
    KernelRuntimeError,
    LaunchResult,
)

__all__ = [
    "AssemblyError",
    "Buffer",
    "CONDITION_NAMES",
    "DEFAULT_BUFFER_BASE",
    "EmulationError",
    "Emulator",
    "KernelRuntime",
    "KernelRuntimeError",
    "LaunchResult",
    "NUM_PREDS",
    "NUM_VREGS",
    "ObjectFormatError",
    "Opcode",
    "OracleState",
    "RandomCase",
    "RandomTestFailure",
    "SpecInstruction",
    "TraceRecord",
    "WARP_WIDTH",
    "assemble",
    "check_case",
    "decode_object",
    "disassemble",
    "disassemble_word",
    "encode_object",
    "execute_spec",
    "generate_case",
    "run_random_tests",
]

__version__ = "0.1.0"
