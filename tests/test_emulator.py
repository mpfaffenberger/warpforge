import unittest

from warpforge.assembler import assemble
from warpforge.emulator import EmulationError, Emulator
from warpforge.isa import WARP_WIDTH, Opcode, encode
from warpforge.objectfile import encode_object


def run_source(
    source: str,
    *,
    memory_size: int = 0x10000,
    trace: bool = True,
):
    emulator = Emulator(memory_size=memory_size)
    emulator.load_words(assemble(source))
    records = emulator.run(trace=trace)
    return emulator, records


class ArithmeticTests(unittest.TestCase):
    def test_lane_math_and_trace(self) -> None:
        source = """
        lid v0
        shli v1, v0, 2
        movi v2, -1
        addi v3, v1, 5
        add v4, v3, v2
        halt
        """
        emulator, records = run_source(source)
        self.assertTrue(emulator.halted)
        self.assertEqual(emulator.steps, 6)
        self.assertEqual(len(records), 6)
        self.assertEqual(emulator.regs[0], list(range(WARP_WIDTH)))
        self.assertEqual(emulator.regs[1], [lane * 4 for lane in range(WARP_WIDTH)])
        self.assertEqual(emulator.regs[2], [0xFFFFFFFF] * WARP_WIDTH)
        self.assertEqual(emulator.regs[3], [lane * 4 + 5 for lane in range(WARP_WIDTH)])
        self.assertEqual(emulator.regs[4], [lane * 4 + 4 for lane in range(WARP_WIDTH)])
        self.assertEqual(
            [record.text for record in records],
            [
                "lid v0",
                "shli v1, v0, 2",
                "movi v2, -1",
                "addi v3, v1, 5",
                "add v4, v3, v2",
                "halt",
            ],
        )
        self.assertEqual(emulator.pc, 5 * 4)
        self.assertIn("v0=[0, 1, 2", records[0].format_line())

    def test_mul_is_lane_wise_and_wraps_modulo_2_32(self) -> None:
        source = """
        lid v0
        shli v1, v0, 2
        movi v2, 3
        mul v3, v1, v2
        movi v4, -1
        mul v5, v4, v4
        halt
        """
        emulator, records = run_source(source)
        self.assertEqual(emulator.regs[3], [lane * 12 for lane in range(WARP_WIDTH)])
        self.assertEqual(emulator.regs[5], [1] * WARP_WIDTH)
        self.assertEqual(records[3].text, "mul v3, v1, v2")
        self.assertEqual(records[3].values, tuple(lane * 12 for lane in range(WARP_WIDTH)))

    def test_wraparound(self) -> None:
        emulator, _ = run_source("movi v0, -1\naddi v1, v0, 1\nhalt\n")
        self.assertEqual(emulator.regs[1], [0] * WARP_WIDTH)
        emulator, _ = run_source("movi v0, 2047\naddi v1, v0, 1\nhalt\n")
        self.assertEqual(emulator.regs[1], [2048] * WARP_WIDTH)

    def test_run_without_trace_returns_empty_list(self) -> None:
        emulator, records = run_source("halt\n", trace=False)
        self.assertEqual(records, [])
        self.assertTrue(emulator.halted)


class MemoryTests(unittest.TestCase):
    def test_ldg_and_stg_are_lane_wise_little_endian(self) -> None:
        source = """
        lid v0
        shli v0, v0, 2
        addi v1, v0, 0x100
        ldg v2, v1
        addi v3, v0, 0x200
        stg v2, v3
        halt
        """
        emulator = Emulator()
        emulator.write_words(0x100, list(range(1, 17)))
        emulator.load_words(assemble(source))
        records = emulator.run(trace=True)

        self.assertEqual(emulator.read_words(0x200, 16), list(range(1, 17)))
        self.assertEqual(emulator.memory[0x200], 1)
        self.assertEqual(emulator.memory[0x201:0x204], b"\x00\x00\x00")
        self.assertEqual(records[3].text, "ldg v2, v1")
        self.assertEqual(records[3].values, tuple(range(1, 17)))
        self.assertEqual(records[5].text, "stg v2, v3")
        self.assertEqual(records[5].memory_writes[0], (0x200, 1))
        self.assertEqual(records[5].memory_writes[-1], (0x200 + 15 * 4, 16))
        self.assertIn("mem[0x0200]=1", records[5].format_line())

    def test_misaligned_and_out_of_range_accesses_trap(self) -> None:
        with self.assertRaises(EmulationError) as ctx:
            run_source("movi v0, 0x101\nldg v1, v0\nhalt\n")
        self.assertIn("misaligned", str(ctx.exception))

        with self.assertRaises(EmulationError) as ctx:
            run_source("movi v0, 0x100\nldg v1, v0\nhalt\n", memory_size=0x100)
        self.assertIn("out of range", str(ctx.exception))

    def test_memory_helper_validation(self) -> None:
        emulator = Emulator(memory_size=0x100)
        with self.assertRaises(EmulationError):
            emulator.read_words(0x2, 1)
        with self.assertRaises(EmulationError):
            emulator.read_words(0xFE, 1)
        with self.assertRaises(EmulationError):
            emulator.write_words(0xFC, [1, 2])


class TrapTests(unittest.TestCase):
    def test_unknown_opcode_and_missing_halt_trap(self) -> None:
        emulator = Emulator()
        emulator.load_words([0x00000000])
        with self.assertRaises(EmulationError) as ctx:
            emulator.run()
        self.assertIn("unknown opcode", str(ctx.exception))

        emulator = Emulator()
        emulator.load_words(assemble("lid v0\n"))
        with self.assertRaises(EmulationError) as ctx:
            emulator.run()
        self.assertIn("at pc 0x0004", str(ctx.exception))

    def test_step_budget(self) -> None:
        program = [encode(Opcode.LID, rd=0)] * 10
        emulator = Emulator()
        emulator.load_words(program)
        with self.assertRaises(EmulationError) as ctx:
            emulator.run(max_steps=5)
        self.assertIn("did not halt within 5 steps", str(ctx.exception))

    def test_step_after_halt_traps(self) -> None:
        emulator, _ = run_source("halt\n")
        with self.assertRaises(EmulationError) as ctx:
            emulator.step()
        self.assertIn("halted", str(ctx.exception))

    def test_invalid_shift_from_raw_word_traps(self) -> None:
        emulator = Emulator()
        emulator.load_words(
            [encode(Opcode.SHLI, rd=1, ra=2, imm=32), encode(Opcode.HALT)]
        )
        with self.assertRaises(EmulationError) as ctx:
            emulator.run()
        self.assertIn("invalid shift amount", str(ctx.exception))

    def test_load_object(self) -> None:
        emulator = Emulator()
        emulator.load_object(encode_object(assemble("halt\n")))
        emulator.run()
        self.assertTrue(emulator.halted)


if __name__ == "__main__":
    unittest.main()
