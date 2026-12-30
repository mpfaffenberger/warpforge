# Warpforge kernel library

Status: **started — contains the single-warp sum reduction, inclusive prefix sum,
and 4x4 matrix multiply kernels.**

`warpforge.kernels` is the home for small, reusable, hand-written kernels and
matching host helpers built on the single-warp v0 runtime
([docs/runtime.md](runtime.md)). Each kernel is stored as assembly source with
symbolic buffer names (`A`, `OUT`, ...) so callers can allocate buffers in any
order.

## Warp sum reduction

`warp_reduce_sum(values)` sums a sequence of 32-bit words across the 16-lane
warp and returns the result modulo 2^32.

```python
from warpforge.kernels import warp_reduce_sum

print(warp_reduce_sum(list(range(1, 17))))  # 136
print(warp_reduce_sum([5, 7, 11]))          # 23 (partial chunk zero-padded)
print(warp_reduce_sum([]))                  # 0
```

### Kernel

The kernel source is exported as `warpforge.kernels.REDUCE_SUM_SOURCE` and
mirrored in
[`examples/runtime_reduction.wfasm`](../examples/runtime_reduction.wfasm). It
expects two buffers:

| Symbol | Words | Role |
| --- | --- | --- |
| `A` | 16 | input values, one per lane |
| `OUT` | 1 | result written by lane 0 |

It runs a four-stage shared-memory tree reduction:

1. Every lane loads `A[lane]`, stores it at `shared[lane * 4]`, and hits `bar`.
2. Predicates `p0`–`p3` are set once for `lane < 8`, `lane < 4`, `lane < 2`,
   and `lane < 1` with `setp ... lt`.
3. Each stage adds the value the given number of lanes up: shared offsets
   `+32`, `+16`, `+8`, `+4` bytes (8, 4, 2, 1 words). Guarded `@pN lds`,
   `@pN add`, and `@pN sts` retire half the contributing lanes per stage, with
   a `bar` between stages so the next read sees the reduced values.
4. After the fourth stage lane 0 holds the sum of all 16 lanes and stores it
   to `OUT[0]` with a guarded `stg`.

A launch of the example takes 47 instructions (including the `guard` words)
and 4 barriers, and reports guarded active masks `0x00ff`, `0x000f`, `0x0003`,
and `0x0001` in the trace.

### Host helper behavior

- Accepts any sequence of unsigned 32-bit words; an empty sequence returns 0.
- Splits input into 16-word warp chunks and does one fresh `KernelRuntime`
  launch per chunk; a partial final chunk is zero-padded.
- Sums chunk results on the host modulo 2^32. Invalid words (non-integers,
  booleans, or values outside 0..0xFFFFFFFF) raise `KernelRuntimeError`.

## Warp prefix sum

`warp_prefix_sum(values)` computes the inclusive prefix sum (scan) of a
sequence of 32-bit words across the 16-lane warp and returns a list of the same
length, modulo 2^32: `result[i] = sum(values[: i + 1]) mod 2^32`.

```python
from warpforge.kernels import warp_prefix_sum

print(warp_prefix_sum([1, 2, 3, 4]))  # [1, 3, 6, 10]
print(warp_prefix_sum([5, 7, 11]))    # [5, 12, 23]
print(warp_prefix_sum([]))            # []
```

### Kernel

The kernel source is exported as `warpforge.kernels.PREFIX_SUM_SOURCE` and
mirrored in
[`examples/runtime_prefix_sum.wfasm`](../examples/runtime_prefix_sum.wfasm). It
expects two buffers:

| Symbol | Words | Role |
| --- | --- | --- |
| `A` | 16 | input values, one per lane |
| `OUT` | 16 | inclusive prefix sums, one word per lane |

It runs a four-stage Hillis-Steele scan in shared memory:

1. Every lane loads `A[lane]`, stores it at `shared[lane * 4]`, and hits `bar`.
2. Predicates `p0`–`p3` are set once for `lane >= 1`, `lane >= 2`, `lane >= 4`,
   and `lane >= 8` with `setp ... ge`.
3. Each stage adds the shared value 1, 2, 4, or 8 lanes below the current lane
   (shared byte offsets `-4`, `-8`, `-16`, `-32`), guarded by `p0`–`p3` so lanes
   below the offset keep their partial sum, with a `bar` between stages so the
   next read sees the updated values.
4. After the fourth stage every lane holds its inclusive prefix sum and stores
   it to `OUT[lane]`.

A launch of the example takes 49 instructions (including the `guard` words)
and 5 barriers, and reports guarded active masks `0xfffe`, `0xfffc`, `0xfff0`,
and `0xff00` in the trace.

### Host helper behavior

- Accepts any sequence of unsigned 32-bit words; an empty sequence returns
  `[]`.
- Splits input into 16-word warp chunks and does one fresh `KernelRuntime`
  launch per chunk; a partial final chunk is zero-padded and the result is
  truncated to the input length.
- Carries the running total across chunks and computes the result modulo
  2^32. Invalid words (non-integers, booleans, or values outside
  0..0xFFFFFFFF) raise `KernelRuntimeError`.

## 4x4 matrix multiply

`warp_matmul4(a, b)` multiplies two 4x4 matrices of unsigned 32-bit words
row-major and returns the 4x4 product modulo 2^32:
`c[i][j] = sum(a[i][k] * b[k][j] for k in range(4)) mod 2^32`.

```python
from warpforge.kernels import warp_matmul4

a = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
print(warp_matmul4(a, identity) == a)  # True
```

### Kernel

The kernel source is exported as `warpforge.kernels.MATMUL4_SOURCE` and
mirrored in [`examples/runtime_matmul.wfasm`](../examples/runtime_matmul.wfasm).
It expects three buffers:

| Symbol | Words | Role |
| --- | --- | --- |
| `A` | 16 | left matrix, row-major |
| `B` | 16 | right matrix, row-major |
| `OUT` | 16 | product matrix, row-major |

Each of the 16 lanes computes one output element `C[row][col]` with
`row = lane // 4` and `col = lane % 4`:

1. The lane derives its column byte offset `col * 4` by subtracting 16 bytes
   from `lane * 4` up to three times under `p0`–`p2`, and its row byte offset
   `row * 16` from three guarded `>= 4`, `>= 8`, and `>= 12` comparisons.
2. It initializes `acc = 0`, `k = 0`, and pointers to `A[row][0]` and
   `B[0][col]`.
3. The `loop:` body loads `A[row][k]` and `B[k][col]`, multiplies them with
   `mul`, accumulates the product, advances the pointers by 4 bytes (next
   column of `A`) and 16 bytes (next row of `B`), increments `k`, and repeats
   with `@p0 bra loop` while `k < 4`. The predicate is uniform across lanes,
   so the backward branch is taken by all lanes or none and never diverges
   (no `ssy`/`sync`).
4. After the fourth product, every lane stores its `acc` to `OUT[lane]`.

A launch of the example takes 74 instructions (44 words in the program image)
and no barriers; the loop executes `mul` four times before `halt`.

### Host helper behavior

- `a` and `b` must each be four sequences of four unsigned 32-bit words in
  row-major order.
- Returns a list of four rows of four words with every entry reduced modulo
  2^32. Invalid shapes or words (non-integers, booleans, or values outside
  0..0xFFFFFFFF) raise `KernelRuntimeError`.

## Adding a kernel

- Put the source in `warpforge/kernels.py` with symbolic buffers, mirror it in
  `examples/`, and add tests in `tests/test_kernels.py`.
- Update this document and the roadmap.

## Limitations and follow-ups

- Single warp per launch: scanning more than 16 words costs one launch per
  chunk; a multi-warp scan needs a block/grid runtime.
- Matrix multiply is fixed at 4x4 because a single 16-lane warp maps one lane
  to each output element; larger tiles and blocking need multi-warp launch
  geometry and scalar registers.
- No shared-memory API in the runtime yet, so the host cannot inspect the
  kernel scratchpad; results come back through `OUT`.
- Vector add already lives in
  [`examples/runtime_vector_add.wfasm`](../examples/runtime_vector_add.wfasm).
