import random
import unittest
from pathlib import Path

from warpforge.isa import MAX_U32, WARP_WIDTH
from warpforge.kernels import (
    MATMUL4_SOURCE,
    PREFIX_SUM_SOURCE,
    REDUCE_SUM_SOURCE,
    warp_matmul4,
    warp_prefix_sum,
    warp_reduce_sum,
)
from warpforge.runtime import KernelRuntime, KernelRuntimeError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
REDUCE_EXAMPLE = EXAMPLES / "runtime_reduction.wfasm"
PREFIX_EXAMPLE = EXAMPLES / "runtime_prefix_sum.wfasm"
MATMUL_EXAMPLE = EXAMPLES / "runtime_matmul.wfasm"


def matmul_oracle(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    return [
        [
            sum(a[row][k] * b[k][col] for k in range(4)) & MAX_U32
            for col in range(4)
        ]
        for row in range(4)
    ]


def run_descriptor_kernel(source: str, values: list[int], out_words: int):
    runtime = KernelRuntime()
    a = runtime.alloc_buffer("A", values)
    out = runtime.alloc_buffer("OUT", out_words)
    runtime.load_program(source)
    result = runtime.launch(trace=True)
    return runtime, a, out, result


def run_reduce_kernel(values: list[int]):
    return run_descriptor_kernel(REDUCE_SUM_SOURCE, values, 1)


def run_prefix_kernel(values: list[int]):
    return run_descriptor_kernel(PREFIX_SUM_SOURCE, values, WARP_WIDTH)


def prefix_oracle(values: list[int]) -> list[int]:
    running = 0
    result = []
    for value in values:
        running = (running + value) & MAX_U32
        result.append(running)
    return result


class ReduceSumKernelTests(unittest.TestCase):
    def test_example_matches_library_source(self) -> None:
        self.assertEqual(
            REDUCE_EXAMPLE.read_text(encoding="utf-8"), REDUCE_SUM_SOURCE
        )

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


class PrefixSumKernelTests(unittest.TestCase):
    def test_example_matches_library_source(self) -> None:
        self.assertEqual(
            PREFIX_EXAMPLE.read_text(encoding="utf-8"), PREFIX_SUM_SOURCE
        )

    def test_kernel_scans_sixteen_lanes(self) -> None:
        values = list(range(1, WARP_WIDTH + 1))
        runtime, a, out, result = run_prefix_kernel(values)
        self.assertEqual(a.address, 0x100)
        self.assertEqual(out.address, 0x140)
        self.assertTrue(result.halted)
        self.assertEqual(result.barriers, 5)
        self.assertEqual(
            runtime.read_buffer(out),
            [1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136],
        )
        self.assertEqual(result.records[-1].text, "halt")
        bars = [record.text for record in result.records]
        self.assertEqual(bars.count("bar"), 5)

    def test_kernel_runs_four_guarded_hillis_steele_stages(self) -> None:
        runtime, a, out, result = run_prefix_kernel([1] * WARP_WIDTH)
        active_masks = {
            record.active_mask
            for record in result.records
            if record.active_mask is not None
        }
        self.assertTrue({0xFFFE, 0xFFFC, 0xFFF0, 0xFF00} <= active_masks)
        self.assertEqual(runtime.read_buffer(out), list(range(1, WARP_WIDTH + 1)))

    def test_partial_chunk_zero_padding(self) -> None:
        runtime, a, out, result = run_prefix_kernel([5, 7, 11] + [0] * 13)
        self.assertTrue(result.halted)
        self.assertEqual(runtime.read_buffer(out)[:3], [5, 12, 23])


class WarpPrefixSumTests(unittest.TestCase):
    def test_prefix_sums_match_python_across_chunk_sizes(self) -> None:
        rng = random.Random(4321)
        for length in (1, 2, 15, 16, 17, 31, 32, 48):
            values = [rng.randrange(0, 100_000) for _ in range(length)]
            with self.subTest(length=length):
                self.assertEqual(warp_prefix_sum(values), prefix_oracle(values))

    def test_carries_running_total_across_chunks(self) -> None:
        values = list(range(1, 34))
        result = warp_prefix_sum(values)
        self.assertEqual(len(result), 33)
        self.assertEqual(result[15], 136)
        self.assertEqual(result[16], 153)
        self.assertEqual(result[-1], sum(values) & MAX_U32)

    def test_wraps_modulo_2_32(self) -> None:
        values = [MAX_U32, 2, MAX_U32, 3, 5]
        self.assertEqual(warp_prefix_sum(values), prefix_oracle(values))
        self.assertEqual(warp_prefix_sum([MAX_U32] * WARP_WIDTH), prefix_oracle([MAX_U32] * WARP_WIDTH))

    def test_empty_and_partial_chunk(self) -> None:
        self.assertEqual(warp_prefix_sum([]), [])
        self.assertEqual(warp_prefix_sum((5, 7, 11)), [5, 12, 23])

    def test_validates_words(self) -> None:
        for bad in ([-1], [2**32], ["7"], [True]):
            with self.subTest(bad=bad):
                with self.assertRaises(KernelRuntimeError):
                    warp_prefix_sum(bad)


class Matmul4KernelTests(unittest.TestCase):
    def test_example_matches_library_source(self) -> None:
        self.assertEqual(
            MATMUL_EXAMPLE.read_text(encoding="utf-8"), MATMUL4_SOURCE
        )

    def test_kernel_multiplies_two_four_by_four_matrices(self) -> None:
        flat_a = list(range(1, WARP_WIDTH + 1))
        flat_b = [100 * value for value in range(1, WARP_WIDTH + 1)]
        a_matrix = [flat_a[row * 4 : (row + 1) * 4] for row in range(4)]
        b_matrix = [flat_b[row * 4 : (row + 1) * 4] for row in range(4)]
        runtime = KernelRuntime()
        a = runtime.alloc_buffer("A", flat_a)
        b = runtime.alloc_buffer("B", flat_b)
        out = runtime.alloc_buffer("OUT", WARP_WIDTH)
        runtime.load_program(MATMUL4_SOURCE)
        result = runtime.launch(trace=True)
        self.assertEqual(a.address, 0x100)
        self.assertEqual(b.address, 0x140)
        self.assertEqual(out.address, 0x180)
        self.assertTrue(result.halted)
        self.assertEqual(result.barriers, 0)
        self.assertEqual(result.steps, 74)
        flat_out = runtime.read_buffer(out)
        expected = matmul_oracle(a_matrix, b_matrix)
        self.assertEqual(flat_out, [value for row in expected for value in row])
        self.assertEqual(result.records[-1].text, "halt")
        texts = [record.text for record in result.records]
        self.assertEqual(texts.count("mul v9, v7, v8"), 4)

    def test_kernel_loop_is_uniform_and_divergence_free(self) -> None:
        runtime = KernelRuntime()
        runtime.alloc_buffer("A", [1] * WARP_WIDTH)
        runtime.alloc_buffer("B", [1] * WARP_WIDTH)
        out = runtime.alloc_buffer("OUT", WARP_WIDTH)
        runtime.load_program(MATMUL4_SOURCE)
        result = runtime.launch(trace=True)
        self.assertEqual(runtime.read_buffer(out), [4] * WARP_WIDTH)
        branches = [record for record in result.records if record.text == "bra -10"]
        self.assertEqual(len(branches), 4)
        self.assertEqual(
            [record.active_mask for record in branches], [0xFFFF] * 4
        )
        self.assertFalse(
            any(record.text in ("ssy", "sync") for record in result.records)
        )

    def test_kernel_handles_identity_and_wraparound(self) -> None:
        identity = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
        b_matrix = [
            [MAX_U32, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ]
        runtime = KernelRuntime()
        runtime.alloc_buffer("A", [value for row in identity for value in row])
        runtime.alloc_buffer("B", [value for row in b_matrix for value in row])
        out = runtime.alloc_buffer("OUT", WARP_WIDTH)
        runtime.load_program(MATMUL4_SOURCE)
        runtime.launch()
        flat_out = runtime.read_buffer(out)
        self.assertEqual(flat_out, [value for row in b_matrix for value in row])


class WarpMatmul4Tests(unittest.TestCase):
    def test_matches_python_oracle(self) -> None:
        rng = random.Random(2468)
        for trial in range(4):
            a = [[rng.randrange(0, 100_000) for _ in range(4)] for _ in range(4)]
            b = [[rng.randrange(0, 100_000) for _ in range(4)] for _ in range(4)]
            with self.subTest(trial=trial):
                self.assertEqual(warp_matmul4(a, b), matmul_oracle(a, b))

    def test_identity_and_wraparound(self) -> None:
        identity = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
        a = [
            [MAX_U32, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ]
        self.assertEqual(warp_matmul4(a, identity), a)
        self.assertEqual(warp_matmul4(identity, a), a)
        ones = [[MAX_U32] * 4 for _ in range(4)]
        wrapped = warp_matmul4(ones, ones)
        self.assertEqual(wrapped, matmul_oracle(ones, ones))
        self.assertEqual(wrapped, [[4] * 4 for _ in range(4)])

    def test_validates_shapes(self) -> None:
        good = [[1] * 4 for _ in range(4)]
        for bad in (
            [[1] * 4 for _ in range(3)],
            [[1] * 3 for _ in range(4)],
            [1] * 16,
            42,
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(KernelRuntimeError):
                    warp_matmul4(bad, good)
                with self.assertRaises(KernelRuntimeError):
                    warp_matmul4(good, bad)

    def test_validates_words(self) -> None:
        good = [[1] * 4 for _ in range(4)]
        for bad_word in (-1, 2**32, "7", True):
            bad = [[bad_word] * 4 for _ in range(4)]
            with self.subTest(bad_word=bad_word):
                with self.assertRaises(KernelRuntimeError):
                    warp_matmul4(bad, good)
                with self.assertRaises(KernelRuntimeError):
                    warp_matmul4(good, bad)

