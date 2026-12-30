"""Small kernel library for the single-warp v0 reference model.

Kernel sources use symbolic buffer names and run through
:class:`warpforge.runtime.KernelRuntime`. See docs/kernels.md.
"""

from __future__ import annotations

from collections.abc import Sequence

from .isa import MAX_U32, WARP_WIDTH
from .runtime import KernelRuntime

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
