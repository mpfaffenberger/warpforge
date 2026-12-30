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
  instruction. It is all 16 lanes by default and is narrowed for one instruction by
  `guard` (see [Predication](#predication)).
- Shared memory: a per-CTA byte-addressed scratchpad (default **4 KiB**) accessed only with
  `lds`/`sts`. It is a separate address space from the unified global/program memory.
- Barrier state: `bar` synchronizes all lanes of the warp; the single-warp reference
  emulator completes it immediately.
- Program counter: byte address of the next instruction (4-byte aligned).
- Scalar registers: deferred until uniform/control values need them.
- No flags register; `setp` writes predicates, and branches will consume predicates in a follow-up.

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
requires `ra`, `rb`, and `imm` to be zero.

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
| `0x0C` | `guard` | `guard pN` | apply predicate `pN` as the active lane mask to the next instruction |
| `0xFF` | `halt` | `halt` | stop the warp; PC stays on the `halt` instruction |

Notes:

- `ldg`/`stg` address each lane independently. All active lane addresses are validated
  before a store writes anything; inactive lanes are skipped entirely.
- `lds`/`sts` do the same for the shared scratchpad, using byte offsets from shared address 0.
- `bar` is a warp barrier: every lane must arrive before any lane continues. The reference
  emulator executes a single warp, so it advances immediately and counts the barrier.
- `bar`, `guard`, and `halt` cannot be guarded (they are warp-wide control instructions);
  a `guard` immediately before one of them traps.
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
- `guard pN` sets the active mask for the **next** lane-wise instruction to predicate `pN`,
  then the active mask returns to all 16 lanes for the following instruction. `guard` takes
  one step and one trace line; the guarded instruction takes the next step and reports its
  `active` mask in the trace.
- Inactive lanes preserve their destination register values on vector ALU/move/load
  instructions, preserve their destination predicate bits on `setp`, and skip load/store
  address validation and memory writes. A guard with an empty predicate mask is a no-op that
  still counts as one executed step.
- Guarded execution is the first divergence model: the active mask is explicit emulator
  state and is visible in traces. Predicated branches and reconvergence are a follow-up.

Example of a predicated add: `@p0 add v5, v2, v4` in `examples/predicated_add.wfasm`.

## Assembly syntax

- One instruction or directive per line.
- Comments start with `#` or `;` and run to the end of the line.
- Mnemonics and register names are case-insensitive; vector registers are `v0`..`v15`
  and predicate registers are `p0`..`p3`.
- Integers are decimal or `0x`-prefixed hexadecimal; negative immediates are allowed where
  signed.
- Operands are separated by whitespace and/or commas.
- Directives:
  - `.org ADDRESS` — set the current byte address. Must be non-negative, 4-byte aligned,
    and forward-only; the gap is padded with zero words.
  - `.word VALUE[, VALUE...]` — emit raw 32-bit words (`0`..`0xFFFFFFFF`).
- `setp pd, va, vb, cond` takes condition names `eq`, `ne`, `lt`, `le`, `gt`, `ge`.
- `guard pN` is the explicit form; `@pN <instruction>` is assembler sugar that emits
  `guard pN` followed by the instruction. `@pN` is allowed on `lid`, `movi`, `addi`,
  `shli`, `add`, `ldg`, `stg`, `lds`, `sts`, and `setp` (not on `guard`, `bar`, or `halt`).
- Labels and branches are not part of v0 yet.
- Examples: `examples/vector_add.wfasm`, `examples/shared_add.wfasm`, and
  `examples/predicated_add.wfasm`.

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
effects. Trace formatting is provisional and consumed by the trace viewer.

## Scope and follow-ups

- Warp width 16 and 16 vector registers for v0.
- Fixed 32-bit encoding.
- Shared memory (`lds`/`sts`), a warp barrier (`bar`), predicate registers (`setp`), and
  per-instruction guarded execution (`guard`/`@pN`) are implemented. CTA-wide barriers
  across multiple warps arrive with multi-warp execution; predicated branches, a
  reconvergence stack, and scalar registers also belong to Phase 1.
- Instructions and data share one address space, so data images can be embedded with
  `.org`/`.word`.
