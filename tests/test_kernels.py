import random
import unittest
from pathlib import Path

from warpforge.isa import MAX_U32, WARP_WIDTH
from warpforge.kernels import REDUCE_SUM_SOURCE, warp_reduce_sum
from warpforge.runtime import KernelRuntime, KernelRuntimeError

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "runtime_reduction.wfasm"


def run_reduce_kernel(values: list[int]):
    runtime = KernelRuntime()
    a = runtime.alloc_buffer("A", values)
    out = runtime.alloc_buffer("OUT", 1)
    runtime.load_program(REDUCE_SUM_SOURCE)
    result = runtime.launch(trace=True)
    return runtime, a, out, result


class ReduceSumKernelTests(unittest.TestCase):
    def test_example_matches_library_source(self) -> None:
        self.assertEqual(EXAMPLE.read_text(encoding="utf-8"), REDUCE_SUM_SOURCE)

    def test_kernel_sums_sixteen_lanes(self) -> None:
        values = list(range(1, WARP_WIDTH + 1))
        runtime, a, out, result = run_reduce_kernel(values)
        self.assertEqual(a.address, 0x100)
        self.assertEqual(out.address, 0x140)
        self.assertTrue(result.halted)
        self.assertEqual(result.barriers, 4)
        self.assertEqual(runtime.read_buffer(out), [136])
        self.assertEqual(runtime.read_buffer("OUT"), [136])
        self.assertEqual(result.records[-1].text, "halt")
        self.assertEqual([record.text for record in result.records].count("bar"), 4)

    def test_kernel_runs_four_guarded_tree_stages(self) -> None:
        runtime, a, out, result = run_reduce_kernel([1] * WARP_WIDTH)
        active_masks = {
            record.active_mask
            for record in result.records
            if record.active_mask is not None
        }
        self.assertTrue({0x00FF, 0x000F, 0x0003, 0x0001} <= active_masks)
        self.assertEqual(runtime.read_buffer(out), [WARP_WIDTH])


class WarpReduceSumTests(unittest.TestCase):
    def test_sums_match_python_across_chunk_sizes(self) -> None:
        rng = random.Random(1234)
        for length in (1, 2, 15, 16, 17, 31, 32, 48):
            values = [rng.randrange(0, 100_000) for _ in range(length)]
            with self.subTest(length=length):
                self.assertEqual(warp_reduce_sum(values), sum(values) & MAX_U32)

    def test_wraps_modulo_2_32(self) -> None:
        self.assertEqual(warp_reduce_sum([MAX_U32, 2]), 1)
        self.assertEqual(
            warp_reduce_sum([MAX_U32] * WARP_WIDTH), (MAX_U32 * WARP_WIDTH) & MAX_U32
        )

    def test_empty_and_partial_chunk(self) -> None:
        self.assertEqual(warp_reduce_sum([]), 0)
        self.assertEqual(warp_reduce_sum((5, 7, 11)), 23)

    def test_validates_words(self) -> None:
        for bad in ([-1], [2**32], ["7"], [True]):
            with self.subTest(bad=bad):
                with self.assertRaises(KernelRuntimeError):
                    warp_reduce_sum(bad)
