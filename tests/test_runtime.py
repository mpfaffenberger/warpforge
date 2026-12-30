import unittest
from pathlib import Path

from warpforge.assembler import AssemblyError, assemble
from warpforge.emulator import EmulationError
from warpforge.isa import WARP_WIDTH
from warpforge.objectfile import encode_object
from warpforge.runtime import Buffer, KernelRuntime, KernelRuntimeError, LaunchResult

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "runtime_vector_add.wfasm"
EXPECTED_C = [101 * (lane + 1) for lane in range(WARP_WIDTH)]


def make_vector_runtime() -> tuple[KernelRuntime, Buffer, Buffer, Buffer]:
    runtime = KernelRuntime()
    a = runtime.alloc_buffer("A", list(range(1, WARP_WIDTH + 1)))
    b = runtime.alloc_buffer("B", [100 * (lane + 1) for lane in range(WARP_WIDTH)])
    c = runtime.alloc_buffer("C", WARP_WIDTH)
    return runtime, a, b, c


class RuntimeEndToEndTests(unittest.TestCase):
    def test_runtime_vector_add_example(self) -> None:
        runtime, a, b, c = make_vector_runtime()
        self.assertEqual(a.address, 0x100)
        self.assertEqual(b.address, 0x140)
        self.assertEqual(c.address, 0x180)
        self.assertEqual(a.word_count, WARP_WIDTH)
        self.assertEqual(a.byte_size, 0x40)
        self.assertEqual(a.end_address, b.address)
        self.assertEqual(runtime.buffers, (a, b, c))
        self.assertEqual(
            runtime.symbols, {"A": 0x100, "B": 0x140, "C": 0x180}
        )
        self.assertEqual(runtime.get_buffer("B"), b)

        runtime.load_program(EXAMPLE.read_text(encoding="utf-8"))
        result = runtime.launch(trace=True)

        self.assertIsInstance(result, LaunchResult)
        self.assertTrue(result.halted)
        self.assertEqual(result.steps, 10)
        self.assertEqual(result.barriers, 0)
        self.assertEqual(len(result.records), 10)
        self.assertEqual(result.records[0].text, "lid v0")
        self.assertEqual(result.records[-1].text, "halt")
        self.assertEqual(runtime.read_buffer(c), EXPECTED_C)
        self.assertEqual(runtime.read_buffer("C"), EXPECTED_C)
        self.assertEqual(runtime.memory[0x180:0x184], b"e\x00\x00\x00")

    def test_load_program_accepts_words_and_wfo1_object(self) -> None:
        runtime, a, b, c = make_vector_runtime()
        source = EXAMPLE.read_text(encoding="utf-8")
        words = assemble(
            source, symbols={"A": a.address, "B": b.address, "C": c.address}
        )

        runtime.load_program(words)
        first = runtime.launch()
        self.assertEqual(first.steps, 10)
        self.assertEqual(runtime.read_buffer(c), EXPECTED_C)

        runtime.write_buffer(c, [0] * WARP_WIDTH)
        runtime.load_program(encode_object(words))
        second = runtime.launch()
        self.assertEqual(second.steps, 10)
        self.assertEqual(runtime.read_buffer(c), EXPECTED_C)

    def test_source_can_be_loaded_before_buffers_are_allocated(self) -> None:
        runtime = KernelRuntime()
        runtime.load_program(EXAMPLE.read_text(encoding="utf-8"))
        a = runtime.alloc_buffer("A", list(range(1, WARP_WIDTH + 1)))
        runtime.alloc_buffer("B", [100 * (lane + 1) for lane in range(WARP_WIDTH)])
        c = runtime.alloc_buffer("C", WARP_WIDTH)
        self.assertEqual(a.address, 0x100)

        runtime.launch()
        self.assertEqual(runtime.read_buffer(c), EXPECTED_C)

    def test_write_and_read_buffer_round_trip(self) -> None:
        runtime = KernelRuntime()
        buffer = runtime.alloc_buffer("X", 4)
        self.assertEqual(runtime.read_buffer(buffer), [0, 0, 0, 0])
        runtime.write_buffer("X", [1, 2, 3, 0xFFFFFFFF])
        self.assertEqual(runtime.read_buffer(buffer), [1, 2, 3, 0xFFFFFFFF])
        self.assertEqual(
            runtime.memory[buffer.address : buffer.address + 4],
            b"\x01\x00\x00\x00",
        )
        runtime.write_buffer(buffer, [10, 20, 30, 40])
        self.assertEqual(runtime.read_buffer("X"), [10, 20, 30, 40])

    def test_buffers_persist_across_launches_and_warp_state_resets(self) -> None:
        runtime = KernelRuntime()
        a = runtime.alloc_buffer("A", list(range(1, WARP_WIDTH + 1)))
        c = runtime.alloc_buffer("C", WARP_WIDTH)
        source = """
        lid   v0
        shli  v0, v0, 2
        addi  v1, v0, A
        ldg   v2, v1
        addi  v3, v0, C
        ldg   v4, v3
        add   v5, v2, v4
        stg   v5, v3
        halt
        """
        runtime.load_program(source)

        first = runtime.launch(trace=True)
        self.assertEqual(first.steps, 9)
        self.assertEqual(runtime.read_buffer(c), list(range(1, WARP_WIDTH + 1)))

        second = runtime.launch(trace=True)
        self.assertEqual(second.steps, 9)
        self.assertEqual(second.records[0].pc, 0)
        self.assertEqual(
            runtime.read_buffer(c),
            [2 * (lane + 1) for lane in range(WARP_WIDTH)],
        )
        self.assertEqual(runtime.read_buffer(a), list(range(1, WARP_WIDTH + 1)))

    def test_launch_without_program_raises(self) -> None:
        runtime = KernelRuntime()
        with self.assertRaisesRegex(KernelRuntimeError, "no program loaded"):
            runtime.launch()

    def test_emulation_error_propagates_without_committing_memory(self) -> None:
        runtime = KernelRuntime()
        buffer = runtime.alloc_buffer("X", [7, 8, 9, 10])
        runtime.load_program("movi v0, 0x101\nstg v0, v0\nhalt\n")
        with self.assertRaisesRegex(EmulationError, "misaligned"):
            runtime.launch()
        self.assertEqual(runtime.read_buffer(buffer), [7, 8, 9, 10])


class RuntimeValidationTests(unittest.TestCase):
    def test_invalid_runtime_configuration(self) -> None:
        with self.assertRaisesRegex(KernelRuntimeError, "memory_size"):
            KernelRuntime(memory_size=0)
        with self.assertRaisesRegex(KernelRuntimeError, "memory_size"):
            KernelRuntime(memory_size=6)
        with self.assertRaisesRegex(KernelRuntimeError, "shared_size"):
            KernelRuntime(shared_size=0)
        with self.assertRaisesRegex(KernelRuntimeError, "buffer_base"):
            KernelRuntime(buffer_base=2)
        with self.assertRaisesRegex(KernelRuntimeError, "buffer_base"):
            KernelRuntime(buffer_base=-4)
        with self.assertRaisesRegex(KernelRuntimeError, "buffer_base"):
            KernelRuntime(memory_size=0x100, buffer_base=0x100)

    def test_invalid_allocations(self) -> None:
        runtime = KernelRuntime(memory_size=0x120)
        for name in ("", "1A", "A-B", "A B", None):
            with self.subTest(name=name):
                with self.assertRaisesRegex(KernelRuntimeError, "invalid buffer"):
                    runtime.alloc_buffer(name)  # type: ignore[arg-type]
        for initial in (0, -1, True, [], [1, -1], [1, 1 << 32], ["x"]):
            with self.subTest(initial=initial):
                with self.assertRaises(KernelRuntimeError):
                    runtime.alloc_buffer("BAD", initial)  # type: ignore[arg-type]
        runtime.alloc_buffer("A", 8)
        with self.assertRaisesRegex(KernelRuntimeError, "already allocated"):
            runtime.alloc_buffer("A", 1)
        with self.assertRaisesRegex(KernelRuntimeError, "does not fit"):
            runtime.alloc_buffer("B", 1)

    def test_unknown_and_foreign_buffers_are_rejected(self) -> None:
        runtime = KernelRuntime()
        other = KernelRuntime()
        foreign = other.alloc_buffer("X", 2)
        with self.assertRaisesRegex(KernelRuntimeError, "unknown buffer"):
            runtime.get_buffer("X")
        with self.assertRaisesRegex(KernelRuntimeError, "unknown buffer"):
            runtime.read_buffer("X")
        with self.assertRaisesRegex(KernelRuntimeError, "unknown buffer"):
            runtime.write_buffer("X", [1, 2])
        with self.assertRaisesRegex(KernelRuntimeError, "not allocated"):
            runtime.read_buffer(foreign)
        with self.assertRaisesRegex(KernelRuntimeError, "invalid buffer"):
            runtime.read_buffer(123)  # type: ignore[arg-type]

    def test_write_buffer_validation(self) -> None:
        runtime = KernelRuntime()
        runtime.alloc_buffer("A", 2)
        with self.assertRaisesRegex(KernelRuntimeError, "holds 2 word"):
            runtime.write_buffer("A", [1])
        with self.assertRaisesRegex(KernelRuntimeError, "holds 2 word"):
            runtime.write_buffer("A", [1, 2, 3])
        with self.assertRaisesRegex(KernelRuntimeError, "sequence of words"):
            runtime.write_buffer("A", 5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(KernelRuntimeError, "out of 32-bit range"):
            runtime.write_buffer("A", [1, 1 << 32])
        with self.assertRaisesRegex(KernelRuntimeError, "not an integer"):
            runtime.write_buffer("A", [1, "x"])  # type: ignore[list-item]

    def test_load_program_validation(self) -> None:
        runtime = KernelRuntime()
        with self.assertRaisesRegex(KernelRuntimeError, "program"):
            runtime.load_program(123)  # type: ignore[arg-type]
        with self.assertRaisesRegex(KernelRuntimeError, "magic"):
            runtime.load_program(b"BAD!" + bytes(4))
        with self.assertRaisesRegex(KernelRuntimeError, "out of 32-bit range"):
            runtime.load_program([1 << 32])

    def test_program_must_fit_before_buffer_base(self) -> None:
        runtime = KernelRuntime(buffer_base=0xC)
        runtime.load_program("lid v0\nhalt\n")
        runtime.alloc_buffer("A", 1)
        result = runtime.launch()
        self.assertEqual(result.steps, 2)

        small = KernelRuntime(buffer_base=0x8)
        small.load_program("lid v0\nmovi v1, 1\nhalt\n")
        with self.assertRaisesRegex(KernelRuntimeError, "program needs 12 bytes"):
            small.launch()

    def test_assembly_errors_from_source_propagate(self) -> None:
        runtime = KernelRuntime()
        runtime.load_program("movi v0, MISSING\nhalt\n")
        with self.assertRaisesRegex(AssemblyError, "unknown symbol"):
            runtime.launch()


if __name__ == "__main__":
    unittest.main()
