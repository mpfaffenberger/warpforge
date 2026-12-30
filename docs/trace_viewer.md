# Trace viewer

`warpforge.traceview` is a standard-library viewer for Warpforge execution traces.
It reads the text emitted by the reference emulator's `--trace` output and renders an
aligned terminal table, a compact summary, or a self-contained interactive HTML page.

## Input format

The viewer parses the trace lines described in [ISA v0](isa.md): a hex program counter,
the disassembled instruction, and optional effects (`vN=[...]` for a register write,
`mem[0xADDR]=VALUE` for a global store, `smem[0xADDR]=VALUE` for a shared store,
`pN=0xMASK` for a predicate write from `setp`, or `active=0xMASK` for the active lane
mask on a guarded instruction, branch, `ssy`, or `sync`).
Blank lines and the emulator's trailing `memory ...`
and `halted after N steps` footer lines are ignored. Any other malformed line is
reported with its line number.

Example lines:

```text
0000  lid v0                   v0=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
0018  add v5, v2, v4           v5=[101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616]
001c  sts v5, v0               smem[0x0000]=101 smem[0x0004]=202 ...
0020  bar
0024  lds v6, v0               v6=[101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616]
002c  stg v6, v7               mem[0x0300]=101 mem[0x0304]=202 ...
0030  setp p0, v4, v7, ne       p0=0x5555
0034  guard p0
0038  add v5, v2, v4            active=0x5555 v5=[11, 2, 33, 4, ...]
003c  ssy                       active=0xffff
0040  guard p0
0044  bra +2                    active=0x5555
0048  sync                      active=0xaaaa
004c  halt
```

## Usage

Requires Python 3.11+ and the repository root on `sys.path` (run from the repo root):

```bash
# Aligned terminal table
python3 -m warpforge.traceview tests/fixtures/vector_add.trace

# Summary only
python3 -m warpforge.traceview tests/fixtures/vector_add.trace --summary

# Self-contained HTML viewer
python3 -m warpforge.traceview tests/fixtures/vector_add.trace --html trace.html

# Pipe directly from the emulator
python3 -m warpforge run examples/vector_add.wfasm --trace | python3 -m warpforge.traceview -
python3 -m warpforge run examples/shared_add.wfasm --trace | python3 -m warpforge.traceview -
python3 -m warpforge run examples/divergent_select.wfasm --trace | python3 -m warpforge.traceview -
```

The terminal table prints one row per executed instruction with its step number, PC,
instruction, and destination register or memory effects (plus predicate writes and active
lane masks when present), preceded by a summary of the step count, registers written, and
memory-write range. When a trace contains shared stores, the summary also reports the
shared-memory write count and range.

The HTML page embeds the whole trace (no external assets or network access) and lets you
step through it with the buttons, slider, arrow keys, or trace rows. The register file
grid highlights the destination register and the lanes whose value changed on the
selected step, and the memory-write list shows the global and shared stores performed
by that step (`mem[...]` and `smem[...]`).

## Scope and follow-ups

- v0 has a single warp, so the viewer shows one flat trace; multi-warp traces would need
  a warp column or one viewer per warp.
- The trace format is text-first; if trace output becomes structured (for example JSON),
  the parser can be swapped without changing the renderers.
- Timing/cycle annotations from the Phase 2 cycle-ish simulator could become extra columns
  once that model exists.
