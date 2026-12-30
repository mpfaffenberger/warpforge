# Warpforge kernel runtime

Status: **implemented for single-warp v0 kernels.**

`warpforge.runtime` is the host-side layer between Python callers and the reference
emulator. It manages named buffers in the flat global address space, copies data between
host lists and device memory, launches a kernel, and returns launch results.

## Memory layout

```
0x0000  program image loaded at address 0
        ...
buffer_base (default 0x100)
        buffer 0 (word-aligned)
        buffer 1
        ...
memory_size (default 0x10000)
```

- `KernelRuntime(memory_size=0x10000, shared_size=0x1000, buffer_base=0x100)` configures
  the global memory size, shared scratchpad size, and first buffer address.
- The program image loads at address 0 and must end at or before `buffer_base`; a launch
  raises `KernelRuntimeError` if the assembled program is too large.
- `alloc_buffer` assigns each buffer a 4-byte-aligned, non-overlapping address upward from
  `buffer_base` and returns a `Buffer(name, address, word_count)` with `byte_size` and
  `end_address` helpers.
- Global memory (program, buffers, and kernel outputs) persists across launches. Every
  launch uses a fresh emulator, so registers, predicates, active masks, divergence state,
  shared memory, and the program counter reset each time.

## Example

[`examples/runtime_vector_add.wfasm`](../examples/runtime_vector_add.wfasm) references
buffers by symbol (`A`, `B`, `C`) instead of hard-coded addresses:

```python
from pathlib import Path

from warpforge import KernelRuntime

runtime = KernelRuntime()
runtime.alloc_buffer("A", list(range(1, 17)))
runtime.alloc_buffer("B", [100 * i for i in range(1, 17)])
c = runtime.alloc_buffer("C", 16)
runtime.load_program(Path("examples/runtime_vector_add.wfasm").read_text())
result = runtime.launch()
print(result.steps, result.halted, runtime.read_buffer(c))
```

Output:

```
10 True [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616]
```

## API summary

| API | Behavior |
| --- | --- |
| `KernelRuntime(...)` | Create a runtime with a zeroed device memory image. |
| `alloc_buffer(name, initial=0)` | Allocate a named buffer. An `int` allocates that many zero words; a sequence allocates and copies those 32-bit words. Names must match `[A-Za-z_][A-Za-z0-9_]*` and be unique. |
| `write_buffer(buffer, values)` | Copy a full buffer's worth of 32-bit host words into device memory. `buffer` may be a `Buffer` or a name. |
| `read_buffer(buffer)` | Copy a buffer's current 32-bit words back to a host list. |
| `load_program(program)` | Load assembly source (`str`), a WFO1 object (`bytes`), or raw instruction words. Replaces any previous program. Source is assembled at launch time so buffers may be allocated before or after loading. |
| `launch(max_steps=10000, trace=False)` | Assemble the loaded source if needed (raising `AssemblyError` on bad source), run the kernel on a fresh single warp, and commit updated global memory. Returns `LaunchResult(steps, barriers, halted, records)`. If the kernel traps, `EmulationError` propagates and writes from the failed run are not committed. |
| `get_buffer(name)` | Look up an allocated `Buffer` by name. |
| `buffers` / `symbols` | Allocated buffers in allocation order / `{name: address}` mapping passed to the assembler. |

Validation failures (bad names, duplicate buffers, wrong copy lengths, values outside
32-bit range, unknown buffers, buffer or program overflow) raise `KernelRuntimeError`.

## Assembly symbols

`assemble(source, symbols={...})` resolves constant symbol names where an integer
operand or directive value is accepted: `movi`, `addi`, `shli`, `.org`, and `.word`.
`KernelRuntime` passes its buffer names automatically. Symbols are not branch targets
(branches use labels or signed word offsets). Unknown symbols, invalid names or values,
symbol/label name collisions, and out-of-range immediates raise `AssemblyError`.

v0 passes buffer addresses as 12-bit signed immediates, so symbolic buffer addresses
must stay in `0..2047`. The default `buffer_base` of `0x100` leaves room for about 7 KiB
of buffers addressed symbolically.

## Current limitations and follow-ups

- Single warp / single CTA only; there is no grid or block launch geometry yet.
- No kernel argument block or scalar registers yet. Buffer addresses are bound as assembly
  symbols, and symbolic addresses are limited to 12-bit immediates.
- Copies and launches are synchronous; there are no streams or asynchronous launches.
- Shared memory is per-launch scratchpad state and is not exposed through the runtime API.
