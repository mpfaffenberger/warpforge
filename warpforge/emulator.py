"""Reference emulator for Warpforge ISA v0."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from .disassembler import format_instruction
from .isa import (
    MAX_U32,
    NUM_VREGS,
    WARP_WIDTH,
    WORD_BYTES,
    Opcode,
    decode,
)

DEFAULT_MEMORY_SIZE = 0x10000
DEFAULT_SHARED_SIZE = 0x1000
DEFAULT_MAX_STEPS = 10_000


class EmulationError(RuntimeError):
    """Raised when a kernel traps or cannot continue."""


@dataclass(frozen=True)
class TraceRecord:
    """One executed instruction and its visible effects."""

    pc: int
    text: str
    register: int | None = None
    values: tuple[int, ...] | None = None
    memory_writes: tuple[tuple[int, int], ...] = ()
    shared_writes: tuple[tuple[int, int], ...] = ()

    def format_line(self) -> str:
        line = f"{self.pc:04x}  {self.text:<24}"
        extras: list[str] = []
        if self.register is not None and self.values is not None:
            lanes = ", ".join(str(value) for value in self.values)
            extras.append(f"v{self.register}=[{lanes}]")
        if self.memory_writes:
            writes = " ".join(
                f"mem[0x{address:04x}]={value}" for address, value in self.memory_writes
            )
            extras.append(writes)
        if self.shared_writes:
            writes = " ".join(
                f"smem[0x{address:04x}]={value}"
                for address, value in self.shared_writes
            )
            extras.append(writes)
        if extras:
            line += " " + " ".join(extras)
        return line.rstrip()


class Emulator:
    """Single-warp, deterministic reference emulator for ISA v0."""

    def __init__(
        self,
        memory_size: int = DEFAULT_MEMORY_SIZE,
        shared_size: int = DEFAULT_SHARED_SIZE,
    ):
        if memory_size <= 0 or memory_size % WORD_BYTES != 0:
            raise ValueError("memory_size must be a positive multiple of 4")
        if shared_size <= 0 or shared_size % WORD_BYTES != 0:
            raise ValueError("shared_size must be a positive multiple of 4")
        self.memory = bytearray(memory_size)
        self.shared = bytearray(shared_size)
        self.regs = [[0] * WARP_WIDTH for _ in range(NUM_VREGS)]
        self.pc = 0
        self.halted = False
        self.steps = 0
        self.barriers = 0

    def load_words(self, words: Sequence[int], address: int = 0) -> None:
        """Load a flat image of 32-bit words into memory."""
        if address < 0 or address % WORD_BYTES != 0:
            raise EmulationError(
                f"program address must be a non-negative multiple of 4, got {address}"
            )
        end = address + len(words) * WORD_BYTES
        if end > len(self.memory):
            raise EmulationError(
                f"program does not fit in memory (needs {end} bytes, "
                f"memory size {len(self.memory)})"
            )
        for index, word in enumerate(words):
            if not 0 <= word <= MAX_U32:
                raise EmulationError(f"word {index} out of 32-bit range: {word!r}")
            struct.pack_into("<I", self.memory, address + index * WORD_BYTES, word)

    def load_object(self, data: bytes, address: int = 0) -> None:
        """Decode a WFO1 object and load it into memory."""
        from .objectfile import ObjectFormatError, decode_object

        try:
            words = decode_object(data)
        except ObjectFormatError as exc:
            raise EmulationError(str(exc)) from exc
        self.load_words(words, address)

    def _check_range(self, address: int, byte_count: int, action: str) -> None:
        if address < 0 or address % WORD_BYTES != 0:
            raise EmulationError(f"misaligned {action} address 0x{address:x}")
        if address + byte_count > len(self.memory):
            raise EmulationError(
                f"{action} out of range: address 0x{address:x} for {byte_count} bytes "
                f"(memory size 0x{len(self.memory):x})"
            )

    def _check_shared_range(
        self, address: int, byte_count: int, action: str
    ) -> None:
        if address < 0 or address % WORD_BYTES != 0:
            raise EmulationError(f"misaligned shared {action} address 0x{address:x}")
        if address + byte_count > len(self.shared):
            raise EmulationError(
                f"shared {action} out of range: address 0x{address:x} for "
                f"{byte_count} bytes (shared size 0x{len(self.shared):x})"
            )

    def write_words(self, address: int, values: Sequence[int]) -> None:
        """Write a sequence of 32-bit words into memory."""
        byte_count = len(values) * WORD_BYTES
        self._check_range(address, byte_count, "write")
        for index, value in enumerate(values):
            if not 0 <= value <= MAX_U32:
                raise EmulationError(f"word {index} out of 32-bit range: {value!r}")
        for index, value in enumerate(values):
            struct.pack_into("<I", self.memory, address + index * WORD_BYTES, value)

    def read_words(self, address: int, count: int) -> list[int]:
        """Read count 32-bit words from memory."""
        if count < 0:
            raise EmulationError("word count must be non-negative")
        self._check_range(address, count * WORD_BYTES, "read")
        return [
            struct.unpack_from("<I", self.memory, address + index * WORD_BYTES)[0]
            for index in range(count)
        ]

    def write_shared_words(self, address: int, values: Sequence[int]) -> None:
        """Write 32-bit words into the shared scratchpad."""
        byte_count = len(values) * WORD_BYTES
        self._check_shared_range(address, byte_count, "write")
        for index, value in enumerate(values):
            if not 0 <= value <= MAX_U32:
                raise EmulationError(f"word {index} out of 32-bit range: {value!r}")
        for index, value in enumerate(values):
            struct.pack_into("<I", self.shared, address + index * WORD_BYTES, value)

    def read_shared_words(self, address: int, count: int) -> list[int]:
        """Read count 32-bit words from the shared scratchpad."""
        if count < 0:
            raise EmulationError("word count must be non-negative")
        self._check_shared_range(address, count * WORD_BYTES, "read")
        return [
            struct.unpack_from("<I", self.shared, address + index * WORD_BYTES)[0]
            for index in range(count)
        ]

    def _lane_address(self, address: int, lane: int, pc: int) -> int:
        if address % WORD_BYTES != 0:
            raise EmulationError(
                f"misaligned memory access at 0x{address:x} "
                f"(lane {lane}, pc 0x{pc:04x})"
            )
        if address + WORD_BYTES > len(self.memory):
            raise EmulationError(
                f"memory access out of range at 0x{address:x} "
                f"(lane {lane}, pc 0x{pc:04x})"
            )
        return address

    def _lane_shared_address(self, address: int, lane: int, pc: int) -> int:
        if address % WORD_BYTES != 0:
            raise EmulationError(
                f"misaligned shared access at 0x{address:x} "
                f"(lane {lane}, pc 0x{pc:04x})"
            )
        if address + WORD_BYTES > len(self.shared):
            raise EmulationError(
                f"shared memory access out of range at 0x{address:x} "
                f"(lane {lane}, pc 0x{pc:04x})"
            )
        return address

    def step(self) -> TraceRecord:
        """Execute one instruction and return its trace record."""
        if self.halted:
            raise EmulationError("cannot step: warp is halted")
        pc = self.pc
        if pc < 0 or pc % WORD_BYTES != 0 or pc + WORD_BYTES > len(self.memory):
            raise EmulationError(
                f"program counter out of range or misaligned: 0x{pc:x}"
            )
        word = struct.unpack_from("<I", self.memory, pc)[0]
        try:
            inst = decode(word)
        except ValueError as exc:
            raise EmulationError(f"at pc 0x{pc:04x}: {exc}") from exc

        next_pc = pc + WORD_BYTES
        register: int | None = None
        values: tuple[int, ...] | None = None
        memory_writes: tuple[tuple[int, int], ...] = ()
        shared_writes: tuple[tuple[int, int], ...] = ()

        if inst.opcode is Opcode.HALT:
            self.halted = True
            next_pc = pc
        elif inst.opcode is Opcode.LID:
            values = tuple(range(WARP_WIDTH))
            self.regs[inst.rd] = list(values)
            register = inst.rd
        elif inst.opcode is Opcode.MOVI:
            value = inst.imm_signed & MAX_U32
            values = (value,) * WARP_WIDTH
            self.regs[inst.rd] = list(values)
            register = inst.rd
        elif inst.opcode is Opcode.ADDI:
            immediate = inst.imm_signed
            values = tuple(
                (value + immediate) & MAX_U32 for value in self.regs[inst.ra]
            )
            self.regs[inst.rd] = list(values)
            register = inst.rd
        elif inst.opcode is Opcode.SHLI:
            shift = inst.imm
            if shift > 31:
                raise EmulationError(f"invalid shift amount {shift} at pc 0x{pc:04x}")
            values = tuple((value << shift) & MAX_U32 for value in self.regs[inst.ra])
            self.regs[inst.rd] = list(values)
            register = inst.rd
        elif inst.opcode is Opcode.ADD:
            values = tuple(
                (left + right) & MAX_U32
                for left, right in zip(
                    self.regs[inst.ra], self.regs[inst.rb], strict=True
                )
            )
            self.regs[inst.rd] = list(values)
            register = inst.rd
        elif inst.opcode is Opcode.LDG:
            addresses = [
                self._lane_address(address, lane, pc)
                for lane, address in enumerate(self.regs[inst.ra])
            ]
            values = tuple(
                struct.unpack_from("<I", self.memory, address)[0]
                for address in addresses
            )
            self.regs[inst.rd] = list(values)
            register = inst.rd
        elif inst.opcode is Opcode.STG:
            addresses = [
                self._lane_address(address, lane, pc)
                for lane, address in enumerate(self.regs[inst.ra])
            ]
            writes: list[tuple[int, int]] = []
            for lane, address in enumerate(addresses):
                value = self.regs[inst.rd][lane]
                struct.pack_into("<I", self.memory, address, value)
                writes.append((address, value))
            memory_writes = tuple(writes)
        elif inst.opcode is Opcode.LDS:
            addresses = [
                self._lane_shared_address(address, lane, pc)
                for lane, address in enumerate(self.regs[inst.ra])
            ]
            values = tuple(
                struct.unpack_from("<I", self.shared, address)[0]
                for address in addresses
            )
            self.regs[inst.rd] = list(values)
            register = inst.rd
        elif inst.opcode is Opcode.STS:
            addresses = [
                self._lane_shared_address(address, lane, pc)
                for lane, address in enumerate(self.regs[inst.ra])
            ]
            shared_writes_list: list[tuple[int, int]] = []
            for lane, address in enumerate(addresses):
                value = self.regs[inst.rd][lane]
                struct.pack_into("<I", self.shared, address, value)
                shared_writes_list.append((address, value))
            shared_writes = tuple(shared_writes_list)
        elif inst.opcode is Opcode.BAR:
            self.barriers += 1
        else:
            raise AssertionError(f"unhandled opcode {inst.opcode}")

        self.pc = next_pc
        self.steps += 1
        return TraceRecord(
            pc=pc,
            text=format_instruction(inst),
            register=register,
            values=values,
            memory_writes=memory_writes,
            shared_writes=shared_writes,
        )

    def run(
        self,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        trace: bool = False,
    ) -> list[TraceRecord]:
        """Run until HALT, optionally returning per-step trace records."""
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        records: list[TraceRecord] = []
        executed = 0
        while not self.halted:
            if executed >= max_steps:
                raise EmulationError(f"warp did not halt within {max_steps} steps")
            record = self.step()
            executed += 1
            if trace:
                records.append(record)
        return records
