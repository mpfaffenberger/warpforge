# Randomized instruction testing

Warpforge includes a seeded random instruction generator and an independent spec
oracle. Hand-written tests keep known examples stable; randomized tests compare the
reference emulator against a direct reading of [the ISA](isa.md) over a much wider
space of register values, immediates, shifts, and predicates. Every case is
deterministic from its seed, so any failure is reproducible.

## What is covered

The current first slice generates straight-line programs using the vector ALU/move
instructions and predication:

- `lid`, `movi`, `addi`, `shli`, `add`, `mul`
- `setp` with all six unsigned condition codes
- one-instruction `@pN` guards on any of the above, including guarded `setp`
- inactive-lane preservation for vector registers and predicate registers

Each generated program is rendered as assembly, assembled, run in the reference
emulator, and compared with the spec oracle. The comparison checks the final value of
every lane in `v0`–`v15` and every predicate register `p0`–`p3`.

## Running it

From the repository root:

```bash
python3 -m warpforge fuzz --cases 50 --seed 1
```

A passing run prints:

```text
passed 50 randomized instruction cases (base seed 1)
```

Case `N` uses seed `seed + N`. On a mismatch the command exits non-zero, prints the
first differing lanes or predicates and the failing assembly source, and includes the
exact command to reproduce that single case, for example:

```bash
python3 -m warpforge fuzz --cases 1 --seed 17
```

## Python API

The generator and oracle are importable for use in tests or custom harnesses:

```python
from warpforge import SpecInstruction, check_case, execute_spec, generate_case

state = execute_spec([
    SpecInstruction("lid", rd=0),
    SpecInstruction("movi", rd=1, imm=-1),
    SpecInstruction("add", rd=2, ra=0, rb=1),
])
print(state.regs[2][0])  # 4294967295

case = generate_case(1234)
check_case(case)
```

- `warpforge.oracle.SpecInstruction` describes one structured instruction; `guard` is
  an optional predicate index.
- `execute_spec(instructions)` executes from reset (all registers and predicates zero)
  and returns an `OracleState` with immutable `regs` and `preds`.
- `warpforge.randomtest.generate_case(seed)` returns a `RandomCase` containing the
  instructions and rendered assembly source.
- `warpforge.randomtest.check_case(case)` assembles and runs the case, raising
  `RandomTestFailure` with the seed, mismatch details, and source on failure.
- `warpforge.randomtest.run_random_tests(cases, seed)` runs `seed + 0` through
  `seed + cases - 1` and returns the generated cases.

## Limits and follow-ups

The oracle deliberately models only the subset above; it does not call emulator code.
Randomized memory programs (`ldg`/`stg`/`lds`/`sts`) need address-generation constraints
to avoid traps, and control-flow/divergence programs need an oracle model of `ssy`,
`bra`, and `sync`. Both are natural follow-ups on the same framework.
