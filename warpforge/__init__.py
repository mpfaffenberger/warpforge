"""Warpforge reference assembler and emulator."""

from .assembler import AssemblyError, assemble
from .disassembler import disassemble, disassemble_word
from .emulator import EmulationError, Emulator, TraceRecord
from .isa import CONDITION_NAMES, NUM_PREDS, NUM_VREGS, WARP_WIDTH, Opcode
from .objectfile import ObjectFormatError, decode_object, encode_object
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
    "TraceRecord",
    "WARP_WIDTH",
    "assemble",
    "decode_object",
    "disassemble",
    "disassemble_word",
    "encode_object",
]

__version__ = "0.1.0"
