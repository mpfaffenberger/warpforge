"""Small kernel library for the single-warp v0 reference model.

Kernel sources use symbolic buffer names and run through
:class:`warpforge.runtime.KernelRuntime`. See docs/kernels.md.
"""

from __future__ import annotations

from collections.abc import Sequence

from .isa import MAX_U32, WARP_WIDTH
from .runtime import KernelRuntime, KernelRuntimeError

# Mirrored in examples/runtime_reduction.wfasm (keep the two in sync).
REDUCE_SUM_SOURCE = """\
# Warp sum reduction: OUT[0] = sum(A[0..15]) mod 2^32.
# A (16 words) and OUT (1 word) are buffer symbols supplied by
# warpforge.runtime. Each lane stages its value in shared memory, then four
# guarded tree-reduction stages halve the contributing lanes (8, 4, 2, 1)
# with a barrier between stages; lane 0 stores the final sum.

        lid   v0              # v0[lane] = lane
        shli  v1, v0, 2       # v1 = lane * 4 (shared byte offset)
        addi  v2, v1, A       # address of A[lane]
        ldg   v3, v2          # v3 = A[lane]
        sts   v3, v1          # shared[lane * 4] = A[lane]
        bar

        movi  v4, 8           # stage 1: lanes 0..7 add the value 8 lanes up
        setp  p0, v0, v4, lt
        movi  v5, 4           # stage 2: lanes 0..3 add the value 4 lanes up
        setp  p1, v0, v5, lt
        movi  v6, 2           # stage 3: lanes 0..1 add the value 2 lanes up
        setp  p2, v0, v6, lt
        movi  v7, 1           # stage 4: lane 0 adds the value 1 lane up
        setp  p3, v0, v7, lt

        addi  v8, v1, 32      # partner offset = (lane + 8) * 4
        @p0   lds v9, v8
        @p0   add v3, v3, v9
        @p0   sts v3, v1
        bar

        addi  v8, v1, 16      # partner offset = (lane + 4) * 4
        @p1   lds v9, v8
        @p1   add v3, v3, v9
        @p1   sts v3, v1
        bar

        addi  v8, v1, 8       # partner offset = (lane + 2) * 4
        @p2   lds v9, v8
        @p2   add v3, v3, v9
        @p2   sts v3, v1
        bar

        addi  v8, v1, 4       # partner offset = (lane + 1) * 4
        @p3   lds v9, v8
        @p3   add v3, v3, v9
        addi  v10, v1, OUT    # address of OUT[lane]; only lane 0 stores
        @p3   stg v3, v10
        halt
"""


# Mirrored in examples/runtime_prefix_sum.wfasm (keep the two in sync).
PREFIX_SUM_SOURCE = """\
# Warp inclusive prefix sum: OUT[i] = sum(A[0..i]) mod 2^32.
# A (16 words) and OUT (16 words) are buffer symbols supplied by
# warpforge.runtime. Each lane stages its value in shared memory, then four
# guarded Hillis-Steele scan stages add the value from 1, 2, 4, and 8 lanes
# below (with a barrier between stages); every lane stores its inclusive scan
# result to OUT[lane].

        lid   v0              # v0[lane] = lane
        shli  v1, v0, 2       # v1 = lane * 4 (shared byte offset)
        addi  v2, v1, A       # address of A[lane]
        ldg   v3, v2          # v3 = A[lane]
        sts   v3, v1          # shared[lane * 4] = A[lane]
        bar

        movi  v4, 1           # stage 1: lanes 1..15 add the value 1 lane below
        setp  p0, v0, v4, ge
        movi  v5, 2           # stage 2: lanes 2..15 add the value 2 lanes below
        setp  p1, v0, v5, ge
        movi  v6, 4           # stage 3: lanes 4..15 add the value 4 lanes below
        setp  p2, v0, v6, ge
        movi  v7, 8           # stage 4: lanes 8..15 add the value 8 lanes below
        setp  p3, v0, v7, ge

        addi  v8, v1, -4      # partner offset = (lane - 1) * 4
        @p0   lds v9, v8
        @p0   add v3, v3, v9
        @p0   sts v3, v1
        bar

        addi  v8, v1, -8      # partner offset = (lane - 2) * 4
        @p1   lds v9, v8
        @p1   add v3, v3, v9
        @p1   sts v3, v1
        bar

        addi  v8, v1, -16     # partner offset = (lane - 4) * 4
        @p2   lds v9, v8
        @p2   add v3, v3, v9
        @p2   sts v3, v1
        bar

        addi  v8, v1, -32     # partner offset = (lane - 8) * 4
        @p3   lds v9, v8
        @p3   add v3, v3, v9
        @p3   sts v3, v1
        bar

        addi  v10, v1, OUT    # address of OUT[lane]
        stg   v3, v10
        halt
"""


# Mirrored in examples/runtime_matmul.wfasm (keep the two in sync).
MATMUL4_SOURCE = """\
# Single-warp 4x4 matrix multiply: OUT = A * B mod 2^32, row-major.
# A (16 words), B (16 words), and OUT (16 words) are buffer symbols supplied
# by warpforge.runtime. Lane = row * 4 + col computes C[row][col]: it derives
# the row byte offset and column byte offset, then loops over k = 0..3
# accumulating A[row][k] * B[k][col] with a uniform guarded backward branch.

        lid   v0              # v0[lane] = lane
        shli  v1, v0, 2       # v1 = lane * 4 (bytes)
        movi  v4, 16
        setp  p0, v1, v4, ge
        @p0   addi v1, v1, -16
        setp  p1, v1, v4, ge
        @p1   addi v1, v1, -16
        setp  p2, v1, v4, ge
        @p2   addi v1, v1, -16  # v1 = col * 4 (bytes)

        movi  v2, 0           # row byte offset = row * 16
        movi  v3, 4
        setp  p0, v0, v3, ge
        @p0   addi v2, v2, 16
        movi  v3, 8
        setp  p1, v0, v3, ge
        @p1   addi v2, v2, 16
        movi  v3, 12
        setp  p2, v0, v3, ge
        @p2   addi v2, v2, 16

        movi  v10, 0          # accumulator
        movi  v11, 0          # k = 0
        movi  v12, 4          # loop bound
        addi  v5, v2, A       # &A[row][0]
        addi  v6, v1, B       # &B[0][col]
loop:
        ldg   v7, v5          # A[row][k]
        ldg   v8, v6          # B[k][col]
        mul   v9, v7, v8
        add   v10, v10, v9    # acc += A[row][k] * B[k][col]
        addi  v5, v5, 4       # next A column
        addi  v6, v6, 16      # next B row
        addi  v11, v11, 1     # k += 1
        setp  p0, v11, v12, lt
        @p0   bra loop        # uniform branch: all lanes take or none
        shli  v13, v0, 2      # lane * 4 bytes
        addi  v13, v13, OUT   # &OUT[lane]
        stg   v10, v13
        halt
"""


def warp_reduce_sum(values: Sequence[int]) -> int:
    """Return the sum of ``values`` modulo 2^32 across the 16-lane warp.

    ``values`` may be any sequence of unsigned 32-bit words. It is processed in
    warp-width (16-word) chunks with one kernel launch per chunk; a partial
    final chunk is zero-padded. An empty sequence returns 0, and invalid words
    raise :class:`~warpforge.runtime.KernelRuntimeError`.
    """
    words = list(values)
    total = 0
    for start in range(0, len(words), WARP_WIDTH):
        chunk = words[start : start + WARP_WIDTH]
        padded = chunk + [0] * (WARP_WIDTH - len(chunk))
        runtime = KernelRuntime()
        runtime.alloc_buffer("A", padded)
        out = runtime.alloc_buffer("OUT", 1)
        runtime.load_program(REDUCE_SUM_SOURCE)
        runtime.launch()
        total = (total + runtime.read_buffer(out)[0]) & MAX_U32
    return total


def warp_prefix_sum(values: Sequence[int]) -> list[int]:
    """Return the inclusive prefix sums of ``values`` modulo 2^32.

    ``result[i] = sum(values[: i + 1]) mod 2^32`` for every input element.
    ``values`` may be any sequence of unsigned 32-bit words. It is processed
    in warp-width (16-word) chunks with one kernel launch per chunk and the
    running total carried across chunks; a partial final chunk is zero-padded
    and the result is truncated to the input length. An empty sequence returns
    an empty list, and invalid words raise
    :class:`~warpforge.runtime.KernelRuntimeError`.
    """
    words = list(values)
    results: list[int] = []
    carry = 0
    for start in range(0, len(words), WARP_WIDTH):
        chunk = words[start : start + WARP_WIDTH]
        count = len(chunk)
        padded = chunk + [0] * (WARP_WIDTH - count)
        runtime = KernelRuntime()
        runtime.alloc_buffer("A", padded)
        out = runtime.alloc_buffer("OUT", WARP_WIDTH)
        runtime.load_program(PREFIX_SUM_SOURCE)
        runtime.launch()
        scan = runtime.read_buffer(out)
        for index in range(count):
            results.append((scan[index] + carry) & MAX_U32)
        carry = (carry + scan[count - 1]) & MAX_U32
    return results


def _flatten_4x4(matrix: Sequence[Sequence[int]], name: str) -> list[int]:
    try:
        rows = [list(row) for row in matrix]
    except TypeError as exc:
        raise KernelRuntimeError(
            f"matrix {name} must be a 4x4 sequence of 32-bit words"
        ) from exc
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        raise KernelRuntimeError(
            f"matrix {name} must be 4x4 (4 rows of 4 words)"
        )
    return [value for row in rows for value in row]


def warp_matmul4(
    a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]
) -> list[list[int]]:
    """Multiply two 4x4 matrices of unsigned 32-bit words on the 16-lane warp.

    ``a`` and ``b`` must each be four sequences of four unsigned 32-bit words
    in row-major order. Returns ``c`` as a list of four rows of four words with
    ``c[i][j] = sum(a[i][k] * b[k][j] for k in range(4)) mod 2^32``. Invalid
    shapes or words raise :class:`~warpforge.runtime.KernelRuntimeError`.
    """
    flat_a = _flatten_4x4(a, "A")
    flat_b = _flatten_4x4(b, "B")
    runtime = KernelRuntime()
    runtime.alloc_buffer("A", flat_a)
    runtime.alloc_buffer("B", flat_b)
    out = runtime.alloc_buffer("OUT", WARP_WIDTH)
    runtime.load_program(MATMUL4_SOURCE)
    runtime.launch()
    words = runtime.read_buffer(out)
    return [words[row * 4 : (row + 1) * 4] for row in range(4)]
