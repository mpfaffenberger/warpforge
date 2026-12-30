# Warpforge ISA v0

Status: **initial draft, implemented by the Phase 0/1 reference assembler and emulator.**
The ISA is deliberately tiny and will grow in Phase 1.

## Machine state

- Warp width: **16 lanes** (chosen for readability and small traces; revisit before RTL).
- Vector register file: **16 registers `v0`–`v15`**, each holding one 32-bit unsigned value
  per warp lane (16 registers × 16 lanes × 32 bits).
- Predicate registers: **4 predicate registers `p0`–`p3`**, each a 16-bit lane mask
  (bit `lane` set means the predicate holds for that lane). All predicates reset to 0.
- Active mask: a 16-bit lane mask controlling which lanes execute the current
  instruction. It is all 16 lanes by default, persists across instructions, is narrowed
  for one instruction by `guard`, and tracks the current path through divergent branches
  (see [Predication](#predication)).
- Divergence stack: structured `ssy`/`sync` frames holding the pre-divergence active mask
  and deferred fall-through paths. Empty by default.
- Shared memory: a per-CTA byte-addressed scratchpad (default **4 KiB**) accessed only with
  `lds`/`sts`. It is a separate address space from the unified global/program memory.
- Barrier state: `bar` synchronizes all lanes of the warp; the single-warp reference
  emulator completes it immediately.
- Program counter: byte address of the next instruction (4-byte aligned).
- Scalar registers: deferred until uniform/control values need them.
- No flags register; `setp` writes predicates, and branches consume the active mask narrowed by
  `guard`/`@pN`.

## Data model

- Registers and memory words are 32-bit unsigned integers.
- Integer arithmetic wraps modulo 2^32.
- Memory is a unified, byte-addressed 32-bit address space.
- Word loads and stores are 4-byte aligned and little-endian.
- The reference emulator defaults to 64 KiB of global memory (`0x10000` bytes), with a flat
  program image loaded at address 0.
- Shared memory is a separate byte-addressed scratchpad, also 4-byte aligned and
  little-endian. The reference emulator defaults to 4 KiB (`0x1000` bytes), configurable
  at construction or with `--shared-size`.
- Misaligned or out-of-range global or shared accesses trap (emulator error).

## Instruction encoding

Fixed 32-bit instruction word:

| Bits | Field | Use |
| --- | --- | --- |
| 31:24 | `opcode` | operation selector |
| 23:20 | `rd` | destination / value register (4 bits) |
| 19:16 | `ra` | first source / address register (4 bits) |
| 15:12 | `rb` | second source register (4 bits) |
| 11:0 | `imm` | 12-bit immediate |

Instructions are stored as little-endian 32-bit words. Unused fields must be zero. For
`movi` and `addi`, `imm` is a signed 12-bit two's-complement value. For `shli`, `imm` is an
unsigned shift amount in 0..31. For `setp` and `guard`, the `rd` field selects a predicate
register (`p0`–`p3`, values 0..3); `setp` uses `imm` for the condition code, and `guard`
requires `ra`, `rb`, and `imm` to be zero. For `bra`, `imm` is a signed 12-bit word offset
relative to the next instruction, and `rd`, `ra`, `rb` must be zero. `mul` uses `rd`, `ra`,
and `rb` like `add`, with `imm` zero. For `ssy` and `sync`, all four fields must be zero.

## Instructions

Notation: `vd`/`vN` are vector registers, `pd`/`pN` are predicate registers (`p0`–`p3`),
`imm12` is signed 12-bit, `shamt` is 0..31. Every operation applies independently to all
active lanes (all 16 by default).

| Opcode | Mnemonic | Syntax | Semantics |
| --- | --- | --- | --- |
| `0x01` | `lid` | `lid vd` | `vd[lane] = lane` (0..15) |
| `0x02` | `movi` | `movi vd, imm12` | `vd[lane] = sign_extend(imm12)` |
| `0x03` | `addi` | `addi vd, va, imm12` | `vd[lane] = (va[lane] + sign_extend(imm12)) mod 2^32` |
| `0x04` | `shli` | `shli vd, va, shamt` | `vd[lane] = (va[lane] << shamt) mod 2^32` |
| `0x05` | `add` | `add vd, va, vb` | `vd[lane] = (va[lane] + vb[lane]) mod 2^32` |
| `0x06` | `ldg` | `ldg vd, va` | `vd[lane] = mem32[va[lane]]` |
| `0x07` | `stg` | `stg vd, va` | `mem32[va[lane]] = vd[lane]` |
| `0x08` | `lds` | `lds vd, va` | `vd[lane] = shared32[va[lane]]` |
| `0x09` | `sts` | `sts vd, va` | `shared32[va[lane]] = vd[lane]` |
| `0x0A` | `bar` | `bar` | synchronize all lanes; completes immediately for one warp |
| `0x0B` | `setp` | `setp pd, va, vb, cond` | `pd[lane] = compare(va[lane], vb[lane], cond)` |
| `0x0C` | `guard` | `guard pN` | intersect predicate `pN` with the active mask for the next instruction |
| `0x0D` | `ssy` | `ssy` | push a divergence frame with the current active mask |
| `0x0E` | `sync` | `sync` | resume the next deferred path, or restore the frame mask and pop |
| `0x0F` | `bra` | `bra offset` | PC-relative branch; taken lanes are the active (or guarded) mask |
| `0x10` | `mul` | `mul vd, va, vb` | `vd[lane] = (va[lane] * vb[lane]) mod 2^32` |
| `0xFF` | `halt` | `halt` | stop the warp; PC stays on the `halt` instruction |

Notes:

- `ldg`/`stg` address each lane independently. All active lane addresses are validated
  before a store writes anything; inactive lanes are skipped entirely.
- `lds`/`sts` do the same for the shared scratchpad, using byte offsets from shared address 0.
- `bar` is a warp barrier: every lane must arrive before any lane continues. The reference
  emulator executes a single warp, so it advances immediately and counts the barrier.
- `bra offset` branches to `pc + 4 + sign_extend(imm12) * 4`. A target outside memory
  traps.
- `bar`, `guard`, `halt`, `ssy`, and `sync` cannot be guarded (they are warp-wide control
  instructions); a `guard` immediately before one of them traps. `guard` before `bra` is
  allowed and produces a predicated branch.
- `ssy`/`sync` delimit a structured divergence region. A `bra` that splits the current
  active mask into taken and not-taken lanes requires an open `ssy` frame; `sync` without a
  matching `ssy` traps.
- `halt` must be reached explicitly. Falling through into zero padding fetches opcode `0x00`,
  which is invalid and traps.
- Other opcodes are reserved and trap in v0. A `setp` with a predicate index outside 0..3
  or a condition code outside 0..5 traps (and is noncanonical, so it disassembles as `.word`).

### `setp` condition codes

All comparisons are unsigned 32-bit:

| `imm` | Name | True when |
| --- | --- | --- |
| 0 | `eq` | `va == vb` |
| 1 | `ne` | `va != vb` |
| 2 | `lt` | `va < vb` |
| 3 | `le` | `va <= vb` |
| 4 | `gt` | `va > vb` |
| 5 | `ge` | `va >= vb` |

## Predication

Predicate registers `p0`–`p3` each hold a 16-bit lane mask: bit `lane` is 1 when the
predicate holds for that lane. All predicates reset to 0.

- `setp pd, va, vb, cond` evaluates the condition independently for all active lanes and
  writes the resulting bits into predicate `pd`. If `setp` is itself guarded, inactive lanes
  keep their previous `pd` bits.
- `guard pN` sets the execution mask for the **next** instruction to
  `active_mask & pN`, then expires; the persistent active mask is unchanged. `guard` takes
  one step and one trace line; the guarded instruction takes the next step and reports its
  `active` mask in the trace. Intersecting with the active mask keeps nested divergence
  correct.
- Inactive lanes preserve their destination register values on vector ALU/move/load
  instructions, preserve their destination predicate bits on `setp`, and skip load/store
  address validation and memory writes. A guard with an empty predicate mask is a no-op that
  still counts as one executed step.
- Guarded execution is the first divergence model: the active mask is explicit emulator
  state and is visible in traces. Predicated branches and reconvergence are a follow-up.

Example of a predicated add: `@p0 add v5, v2, v4` in `examples/predicated_add.wfasm`.

## Branches and divergence

Branches use a signed word offset relative to the next instruction and an explicit
structured reconvergence stack:

- `ssy` pushes a divergence frame containing the current active mask and an empty list of
  deferred paths. Frames nest, so a divergent path can open its own region.
- `bra offset` computes the taken mask from the current active mask (or the one-instruction
  `guard` mask if preceded by `guard`/`@pN`). The not-taken mask is
  `active_mask & ~taken_mask`:
  - If no active lane takes the branch, execution falls through with the active mask
    unchanged and no divergence is recorded.
  - If every active lane takes the branch, the warp jumps directly with the active mask
    unchanged.
  - Otherwise the branch diverges: the fall-through path `(pc + 4, not_taken_mask)` is
    pushed onto the innermost `ssy` frame, the active mask becomes the taken mask, and the
    PC jumps to the target. A divergent branch without an open `ssy` frame traps.
- `sync` reconverges the innermost frame. If the frame has deferred paths, the most recent
  one is resumed (its PC and lane mask become current); otherwise the frame's saved mask is
  restored and the frame is popped, continuing after `sync`.
- Every path opened in an `ssy` region must reach the matching `sync`. The reference
  emulator is single-warp and executes deferred paths one at a time on the same warp.

Example: `examples/divergent_select.wfasm` uses `@p0 bra` and `sync` to select between two
lane-dependent expressions.

## Assembly syntax

- One instruction or directive per line.
- Comments start with `#` or `;` and run to the end of the line.
- Mnemonics and register names are case-insensitive; vector registers are `v0`..`v15`
  and predicate registers are `p0`..`p3`.
- Labels: `LABEL:` defines a case-sensitive name matching `[A-Za-z_][A-Za-z0-9_]*` at the
  current word address. Labels may be defined before or after their use, may share a line
  with an instruction, and must be unique.
- Integers are decimal or `0x`-prefixed hexadecimal; negative immediates are allowed where
  signed.
- Operands are separated by whitespace and/or commas.
- Directives:
  - `.org ADDRESS` — set the current byte address. Must be non-negative, 4-byte aligned,
    and forward-only; the gap is padded with zero words.
  - `.word VALUE[, VALUE...]` — emit raw 32-bit words (`0`..`0xFFFFFFFF`).
- `setp pd, va, vb, cond` takes condition names `eq`, `ne`, `lt`, `le`, `gt`, `ge`.
- `bra` takes a label or a signed word offset literal (for example `bra loop`, `bra +2`,
  `bra -5`). The resolved offset must fit in signed 12 bits, i.e. -2048..2047 words.
- Symbols: `assemble(source, symbols={...})` accepts optional constant names
  matching `[A-Za-z_][A-Za-z0-9_]*` and resolves them wherever an integer operand or
  directive value is accepted (`movi`, `addi`, `shli`, `.org`, `.word`). Symbols are
  not branch targets (use labels or word offsets), must not collide with a label, and
  their values are still range-checked per operand. The kernel runtime passes buffer
  names as symbols automatically.
- `guard pN` is the explicit form; `@pN <instruction>` is assembler sugar that emits
  `guard pN` followed by the instruction. `@pN` is allowed on `lid`, `movi`, `addi`,
  `shli`, `add`, `mul`, `ldg`, `stg`, `lds`, `sts`, `setp`, and `bra` (not on `guard`, `ssy`,
  `sync`, `bar`, or `halt`).
- Examples: `examples/vector_add.wfasm`, `examples/shared_add.wfasm`,
  `examples/predicated_add.wfasm`, `examples/divergent_select.wfasm`, and
  `examples/runtime_vector_add.wfasm` (symbolic buffers for the runtime).

## Binary object format (`WFO1`)

Flat little-endian image:

| Offset | Size | Meaning |
| --- | --- | --- |
| 0 | 4 bytes | magic ASCII `WFO1` |
| 4 | 4 bytes | word count `N`, uint32 little-endian |
| 8 | 4 × N bytes | `N` 32-bit words, each little-endian |

The image is loaded at address 0 and `.org` padding is included in the word stream. Words
that are not canonical encodings of v0 instructions are treated as data and disassemble as
`.word 0x........`.

## Execution trace

`python3 -m warpforge run <file> --trace` prints one deterministic line per executed
instruction:

```
0000  lid v0                   v0=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
```

Each line contains the instruction's byte address (`pc`), its canonical disassembly, and
either the destination register's new 16-lane value or the per-lane memory writes for
`stg`. `sts` writes use `smem[0xADDR]=VALUE`; `lds` reports the destination register, and
`bar` has no extra effects. `setp` reports the new predicate mask as `pN=0xMASK`; a guarded
instruction reports its active lane mask as `active=0xMASK` before any register or memory
effects. `ssy`, `bra`, and `sync` also report `active=0xMASK` for the mask that will be used
next; branch instructions disassemble with their signed word offset (`bra +2`). Trace
formatting is provisional and consumed by the trace viewer.

## Scope and follow-ups

- Warp width 16 and 16 vector registers for v0.
- Fixed 32-bit encoding.
- Shared memory (`lds`/`sts`), a warp barrier (`bar`), predicate registers (`setp`),
  per-instruction guarded execution (`guard`/`@pN`), labels, predicated branches (`bra`),
  and a structured reconvergence stack (`ssy`/`sync`) are implemented. Unstructured jumps
  and calls, CTA-wide barriers across multiple warps, and scalar registers remain Phase 1
  follow-ups.
- Instructions and data share one address space, so data images can be embedded with
  `.org`/`.word`.
- The host kernel runtime ([docs/runtime.md](runtime.md)) binds buffer addresses as
  assembly symbols; kernel arguments and scalar registers remain Phase 1 follow-ups.
