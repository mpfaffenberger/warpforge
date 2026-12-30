"""Host-side kernel runtime: buffers, launches, copies, and results.

See docs/runtime.md for the memory layout and usage example.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from .assembler import assemble
from .emulator import (
    DEFAULT_MAX_STEPS,
    DEFAULT_MEMORY_SIZE,
    DEFAULT_SHARED_SIZE,
    Emulator,
    TraceRecord,
)
from .isa import MAX_U32, WORD_BYTES
from .objectfile import ObjectFormatError, decode_object

DEFAULT_BUFFER_BASE = 0x100

_BUFFER_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class KernelRuntimeError(RuntimeError):
    """Raised when a kernel runtime request is invalid or cannot be fulfilled."""


@dataclass(frozen=True)
class Buffer:
    """A named region of device global memory holding 32-bit words."""

    name: str
    address: int
    word_count: int

    @property
    def byte_size(self) -> int:
        """Size of the buffer in bytes."""
        return self.word_count * WORD_BYTES

    @property
    def end_address(self) -> int:
        """First byte address past the end of the buffer."""
        return self.address + self.byte_size


@dataclass(frozen=True)
class LaunchResult:
    """Outcome of one kernel launch."""

    steps: int
    barriers: int
    halted: bool
    records: tuple[TraceRecord, ...]


class KernelRuntime:
    """Single-warp host runtime for Warpforge kernels.

    Device memory is one flat global address space. The program image loads at
    address 0 and ends by ``buffer_base``; buffers are allocated upward from
    ``buffer_base`` (default 0x100) with no overlap. Global memory, including
    all buffers and kernel outputs, persists across launches. Each launch uses
    a fresh emulator, so registers, predicates, divergence state, shared
    memory, and the program counter reset every time.
    """

    def __init__(
        self,
        *,
        memory_size: int = DEFAULT_MEMORY_SIZE,
        shared_size: int = DEFAULT_SHARED_SIZE,
        buffer_base: int = DEFAULT_BUFFER_BASE,
    ) -> None:
        if memory_size <= 0 or memory_size % WORD_BYTES != 0:
            raise KernelRuntimeError("memory_size must be a positive multiple of 4")
        if shared_size <= 0 or shared_size % WORD_BYTES != 0:
            raise KernelRuntimeError("shared_size must be a positive multiple of 4")
        if buffer_base < 0 or buffer_base % WORD_BYTES != 0:
            raise KernelRuntimeError(
                "buffer_base must be a non-negative multiple of 4"
            )
        if buffer_base >= memory_size:
            raise KernelRuntimeError(
                f"buffer_base 0x{buffer_base:x} must be below memory_size "
                f"0x{memory_size:x}"
            )
        self.memory_size = memory_size
        self.shared_size = shared_size
        self.buffer_base = buffer_base
        self.memory = bytearray(memory_size)
        self._buffers: dict[str, Buffer] = {}
        self._buffer_order: list[Buffer] = []
        self._next_address = buffer_base
        self._source: str | None = None
        self._program_words: list[int] | None = None
        self._program_size = 0

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """All allocated buffers in allocation order."""
        return tuple(self._buffer_order)

    @property
    def symbols(self) -> dict[str, int]:
        """Buffer name to byte address mapping used when assembling source."""
        return {buffer.name: buffer.address for buffer in self._buffer_order}

    def alloc_buffer(self, name: str, initial: Sequence[int] | int = 0) -> Buffer:
        """Allocate a named word buffer in device memory.

        ``initial`` is either a positive word count (zero-filled) or a sequence
        of 32-bit word values copied into the new buffer at allocation time.
        """
        self._validate_new_name(name)
        if isinstance(initial, bool):
            raise KernelRuntimeError("initial must be a word count or word sequence")
        if isinstance(initial, int):
            if initial <= 0:
                raise KernelRuntimeError("buffer word count must be positive")
            word_count = initial
            values = [0] * word_count
        else:
            try:
                values = list(initial)
            except TypeError as exc:
                raise KernelRuntimeError(
                    "initial must be a word count or word sequence"
                ) from exc
            if not values:
                raise KernelRuntimeError("buffer must contain at least one word")
            word_count = len(values)
        self._validate_words(values, f"buffer {name!r}")
        byte_size = word_count * WORD_BYTES
        if self._next_address + byte_size > self.memory_size:
            raise KernelRuntimeError(
                f"buffer {name!r} ({byte_size} bytes) does not fit in memory "
                f"at 0x{self._next_address:x} "
                f"(memory size 0x{self.memory_size:x})"
            )
        address = self._next_address
        self._next_address += byte_size
        buffer = Buffer(name=name, address=address, word_count=word_count)
        self._buffers[name] = buffer
        self._buffer_order.append(buffer)
        struct.pack_into(f"<{word_count}I", self.memory, address, *values)
        return buffer

    def get_buffer(self, name: str) -> Buffer:
        """Look up an allocated buffer by name."""
        try:
            return self._buffers[name]
        except KeyError:
            raise KernelRuntimeError(f"unknown buffer {name!r}") from None

    def write_buffer(self, buffer: str | Buffer, values: Sequence[int]) -> None:
        """Copy a full buffer's worth of host words into device memory."""
        target = self._resolve_buffer(buffer)
        try:
            word_values = list(values)
        except TypeError as exc:
            raise KernelRuntimeError("values must be a sequence of words") from exc
        if len(word_values) != target.word_count:
            raise KernelRuntimeError(
                f"buffer {target.name!r} holds {target.word_count} word(s), "
                f"got {len(word_values)}"
            )
        self._validate_words(word_values, f"buffer {target.name!r}")
        struct.pack_into(
            f"<{target.word_count}I", self.memory, target.address, *word_values
        )

    def read_buffer(self, buffer: str | Buffer) -> list[int]:
        """Copy a device buffer's words back to the host."""
        target = self._resolve_buffer(buffer)
        return list(
            struct.unpack_from(
                f"<{target.word_count}I", self.memory, target.address
            )
        )

    def load_program(
        self, program: str | bytes | bytearray | Sequence[int]
    ) -> None:
        """Load a kernel program.

        ``program`` may be assembly source text, a WFO1 object as bytes, or a
        sequence of 32-bit instruction words. Source text is assembled at
        launch time, so buffers allocated after ``load_program`` are available
        to the kernel as symbols.
        """
        if isinstance(program, str):
            self._source = program
            self._program_words = None
            return
        if isinstance(program, (bytes, bytearray)):
            try:
                words = decode_object(bytes(program))
            except ObjectFormatError as exc:
                raise KernelRuntimeError(str(exc)) from exc
        else:
            try:
                words = list(program)
            except TypeError as exc:
                raise KernelRuntimeError(
                    "program must be assembly source, WFO1 bytes, or word sequence"
                ) from exc
            self._validate_words(words, "program")
        self._program_words = words
        self._source = None

    def launch(
        self, *, max_steps: int = DEFAULT_MAX_STEPS, trace: bool = False
    ) -> LaunchResult:
        """Run the loaded kernel on a fresh warp and commit device memory."""
        self._materialize_program()
        emulator = Emulator(memory_size=self.memory_size, shared_size=self.shared_size)
        emulator.memory[:] = self.memory
        records = emulator.run(max_steps=max_steps, trace=trace)
        self.memory[:] = emulator.memory
        return LaunchResult(
            steps=emulator.steps,
            barriers=emulator.barriers,
            halted=emulator.halted,
            records=tuple(records),
        )

    def _materialize_program(self) -> None:
        if self._source is not None:
            words = assemble(self._source, symbols=self.symbols)
        elif self._program_words is not None:
            words = list(self._program_words)
        else:
            raise KernelRuntimeError("no program loaded")
        program_size = len(words) * WORD_BYTES
        if program_size > self.buffer_base:
            raise KernelRuntimeError(
                f"program needs {program_size} bytes but buffer_base is "
                f"0x{self.buffer_base:x}; use a higher buffer_base"
            )
        if self._program_size:
            self.memory[: self._program_size] = b"\x00" * self._program_size
        if words:
            struct.pack_into(f"<{len(words)}I", self.memory, 0, *words)
        self._program_size = program_size

    def _validate_new_name(self, name: str) -> None:
        if not isinstance(name, str) or not _BUFFER_NAME_RE.match(name):
            raise KernelRuntimeError(
                f"invalid buffer name {name!r} "
                "(expected [A-Za-z_][A-Za-z0-9_]*)"
            )
        if name in self._buffers:
            raise KernelRuntimeError(f"buffer {name!r} is already allocated")

    def _resolve_buffer(self, buffer: str | Buffer) -> Buffer:
        if isinstance(buffer, str):
            return self.get_buffer(buffer)
        if isinstance(buffer, Buffer):
            if self._buffers.get(buffer.name) != buffer:
                raise KernelRuntimeError(
                    f"buffer {buffer.name!r} was not allocated by this runtime"
                )
            return buffer
        raise KernelRuntimeError(f"invalid buffer reference: {buffer!r}")

    @staticmethod
    def _validate_words(values: Sequence[int], context: str) -> None:
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, int):
                raise KernelRuntimeError(
                    f"{context} word {index} is not an integer: {value!r}"
                )
            if not 0 <= value <= MAX_U32:
                raise KernelRuntimeError(
                    f"{context} word {index} out of 32-bit range: {value!r}"
                )
