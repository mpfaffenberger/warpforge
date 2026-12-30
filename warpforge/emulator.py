"""Reference emulator for Warpforge ISA v0."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass, field

from .disassembler import format_instruction
from .isa import (
    CONDITION_NAMES,
    FULL_LANE_MASK,
    MAX_U32,
    NUM_PREDS,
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


def _evaluate_condition(condition: int, left: int, right: int) -> bool:
    """Evaluate an unsigned setp condition code (see docs/isa.md)."""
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
    raise AssertionError(f"invalid condition code {condition}")


@dataclass(frozen=True)
class TraceRecord:
    """One executed instruction and its visible effects."""

    pc: int
    text: str
    register: int | None = None
    values: tuple[int, ...] | None = None
    memory_writes: tuple[tuple[int, int], ...] = ()
    shared_writes: tuple[tuple[int, int], ...] = ()
    predicate_writes: tuple[tuple[int, int], ...] = ()
    active_mask: int | None = None

    def format_line(self) -> str:
        line = f"{self.pc:04x}  {self.text:<24}"
        extras: list[str] = []
        for predicate, mask in self.predicate_writes:
            extras.append(f"p{predicate}=0x{mask:04x}")
        if self.active_mask is not None:
            extras.append(f"active=0x{self.active_mask:04x}")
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


@dataclass
class _DivergenceFrame:
    '''One ssy/sync region: pre-divergence mask and deferred paths.'''

    mask: int
    pending: list[tuple[int, int]] = field(default_factory=list)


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
        self.preds = [0] * NUM_PREDS
        self.active_mask = FULL_LANE_MASK
        self._guard_mask: int | None = None
        self.divergence_stack: list[_DivergenceFrame] = []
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

    def _write_lanes(
        self, register: int, computed: Sequence[int], active_mask: int
    ) -> tuple[int, ...]:
        old = self.regs[register]
        merged = tuple(
            value if (active_mask >> lane) & 1 else old[lane]
            for lane, value in enumerate(computed)
        )
        self.regs[register] = list(merged)
        return merged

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

        if self._guard_mask is not None and inst.opcode in (
            Opcode.GUARD,
            Opcode.BAR,
            Opcode.HALT,
            Opcode.SSY,
            Opcode.SYNC,
        ):
            mnemonic = {
                Opcode.GUARD: "guard",
                Opcode.BAR: "bar",
                Opcode.HALT: "halt",
                Opcode.SSY: "ssy",
                Opcode.SYNC: "sync",
            }[inst.opcode]
            raise EmulationError(
                f"cannot guard {mnemonic} at pc 0x{pc:04x}"
            )

        guarded = self._guard_mask is not None
        active_mask = (
            self._guard_mask if self._guard_mask is not None else self.active_mask
        )
        active_lanes = [
            lane for lane in range(WARP_WIDTH) if (active_mask >> lane) & 1
        ]
        trace_active_mask = active_mask if guarded else None

        next_pc = pc + WORD_BYTES
        register: int | None = None
        values: tuple[int, ...] | None = None
        memory_writes: tuple[tuple[int, int], ...] = ()
        shared_writes: tuple[tuple[int, int], ...] = ()
        predicate_writes: tuple[tuple[int, int], ...] = ()

        if inst.opcode is Opcode.HALT:
            self.halted = True
            next_pc = pc
        elif inst.opcode is Opcode.LID:
            values = self._write_lanes(
                inst.rd, tuple(range(WARP_WIDTH)), active_mask
            )
            register = inst.rd
        elif inst.opcode is Opcode.MOVI:
            value = inst.imm_signed & MAX_U32
            values = self._write_lanes(
                inst.rd, (value,) * WARP_WIDTH, active_mask
            )
            register = inst.rd
        elif inst.opcode is Opcode.ADDI:
            immediate = inst.imm_signed
            computed = tuple(
                (value + immediate) & MAX_U32 for value in self.regs[inst.ra]
            )
            values = self._write_lanes(inst.rd, computed, active_mask)
            register = inst.rd
        elif inst.opcode is Opcode.SHLI:
            shift = inst.imm
            if shift > 31:
                raise EmulationError(f"invalid shift amount {shift} at pc 0x{pc:04x}")
            computed = tuple(
                (value << shift) & MAX_U32 for value in self.regs[inst.ra]
            )
            values = self._write_lanes(inst.rd, computed, active_mask)
            register = inst.rd
        elif inst.opcode is Opcode.ADD:
            computed = tuple(
                (left + right) & MAX_U32
                for left, right in zip(
                    self.regs[inst.ra], self.regs[inst.rb], strict=True
                )
            )
            values = self._write_lanes(inst.rd, computed, active_mask)
            register = inst.rd
        elif inst.opcode is Opcode.MUL:
            computed = tuple(
                (left * right) & MAX_U32
                for left, right in zip(
                    self.regs[inst.ra], self.regs[inst.rb], strict=True
                )
            )
            values = self._write_lanes(inst.rd, computed, active_mask)
            register = inst.rd
        elif inst.opcode is Opcode.LDG:
            merged = list(self.regs[inst.rd])
            for lane in active_lanes:
                address = self._lane_address(self.regs[inst.ra][lane], lane, pc)
                merged[lane] = struct.unpack_from("<I", self.memory, address)[0]
            self.regs[inst.rd] = merged
            values = tuple(merged)
            register = inst.rd
        elif inst.opcode is Opcode.STG:
            addresses = [
                (lane, self._lane_address(self.regs[inst.ra][lane], lane, pc))
                for lane in active_lanes
            ]
            writes: list[tuple[int, int]] = []
            for lane, address in addresses:
                value = self.regs[inst.rd][lane]
                struct.pack_into("<I", self.memory, address, value)
                writes.append((address, value))
            memory_writes = tuple(writes)
        elif inst.opcode is Opcode.LDS:
            merged = list(self.regs[inst.rd])
            for lane in active_lanes:
                address = self._lane_shared_address(
                    self.regs[inst.ra][lane], lane, pc
                )
                merged[lane] = struct.unpack_from("<I", self.shared, address)[0]
            self.regs[inst.rd] = merged
            values = tuple(merged)
            register = inst.rd
        elif inst.opcode is Opcode.STS:
            addresses = [
                (
                    lane,
                    self._lane_shared_address(self.regs[inst.ra][lane], lane, pc),
                )
                for lane in active_lanes
            ]
            shared_writes_list: list[tuple[int, int]] = []
            for lane, address in addresses:
                value = self.regs[inst.rd][lane]
                struct.pack_into("<I", self.shared, address, value)
                shared_writes_list.append((address, value))
            shared_writes = tuple(shared_writes_list)
        elif inst.opcode is Opcode.BAR:
            self.barriers += 1
        elif inst.opcode is Opcode.SETP:
            if inst.rd >= NUM_PREDS:
                raise EmulationError(
                    f"invalid predicate register p{inst.rd} at pc 0x{pc:04x}"
                )
            if inst.imm >= len(CONDITION_NAMES):
                raise EmulationError(
                    f"invalid condition code {inst.imm} at pc 0x{pc:04x}"
                )
            computed_mask = 0
            for lane in range(WARP_WIDTH):
                if _evaluate_condition(
                    inst.imm, self.regs[inst.ra][lane], self.regs[inst.rb][lane]
                ):
                    computed_mask |= 1 << lane
            old_mask = self.preds[inst.rd]
            new_mask = (old_mask & ~active_mask) | (computed_mask & active_mask)
            self.preds[inst.rd] = new_mask
            predicate_writes = ((inst.rd, new_mask),)
        elif inst.opcode is Opcode.GUARD:
            if inst.rd >= NUM_PREDS:
                raise EmulationError(
                    f"invalid predicate register p{inst.rd} at pc 0x{pc:04x}"
                )
            self._guard_mask = self.active_mask & self.preds[inst.rd]
        elif inst.opcode is Opcode.SSY:
            self.divergence_stack.append(_DivergenceFrame(mask=self.active_mask))
            trace_active_mask = self.active_mask
        elif inst.opcode is Opcode.SYNC:
            if not self.divergence_stack:
                raise EmulationError(
                    f"sync without matching ssy at pc 0x{pc:04x}"
                )
            frame = self.divergence_stack[-1]
            if frame.pending:
                deferred_pc, deferred_mask = frame.pending.pop()
                self.active_mask = deferred_mask
                next_pc = deferred_pc
            else:
                self.active_mask = frame.mask
                self.divergence_stack.pop()
            trace_active_mask = self.active_mask
        elif inst.opcode is Opcode.BRA:
            target = pc + WORD_BYTES + inst.imm_signed * WORD_BYTES
            if target < 0 or target + WORD_BYTES > len(self.memory):
                raise EmulationError(
                    f"branch target out of range: 0x{target:x} "
                    f"at pc 0x{pc:04x}"
                )
            taken_mask = active_mask
            not_taken_mask = self.active_mask & ~taken_mask
            if taken_mask == 0:
                next_pc = pc + WORD_BYTES
            elif not_taken_mask == 0:
                self.active_mask = taken_mask
                next_pc = target
            else:
                if not self.divergence_stack:
                    raise EmulationError(
                        f"divergent branch without ssy at pc 0x{pc:04x}"
                    )
                frame = self.divergence_stack[-1]
                frame.pending.append((pc + WORD_BYTES, not_taken_mask))
                self.active_mask = taken_mask
                next_pc = target
            trace_active_mask = self.active_mask
        else:
            raise AssertionError(f"unhandled opcode {inst.opcode}")

        if inst.opcode is not Opcode.GUARD:
            self._guard_mask = None

        self.pc = next_pc
        self.steps += 1
        return TraceRecord(
            pc=pc,
            text=format_instruction(inst),
            register=register,
            values=values,
            memory_writes=memory_writes,
            shared_writes=shared_writes,
            predicate_writes=predicate_writes,
            active_mask=trace_active_mask,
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
