import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from warpforge.assembler import AssemblyError, assemble
from warpforge.cli import main as cli_main
from warpforge.disassembler import disassemble
from warpforge.emulator import EmulationError, Emulator
from warpforge.isa import WARP_WIDTH, Opcode, encode
from warpforge.objectfile import decode_object, encode_object

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "shared_add.wfasm"


def run_source(
    source: str,
    *,
    shared_size: int = 0x1000,
    trace: bool = True,
):
    emulator = Emulator(shared_size=shared_size)
    emulator.load_words(assemble(source))
    records = emulator.run(trace=trace)
    return emulator, records


class SharedAssemblyTests(unittest.TestCase):
    def test_assemble_disassemble_round_trip(self) -> None:
        source = """
        lds v1, v2
        sts v3, v4
        bar
        halt
        """
        words = assemble(source)
        self.assertEqual(
            words,
            [
                encode(Opcode.LDS, rd=1, ra=2),
                encode(Opcode.STS, rd=3, ra=4),
                encode(Opcode.BAR),
                encode(Opcode.HALT),
            ],
        )
        self.assertEqual(
            disassemble(words), "lds v1, v2\nsts v3, v4\nbar\nhalt\n"
        )
        self.assertEqual(assemble(disassemble(words)), words)

    def test_operand_validation(self) -> None:
        with self.assertRaises(AssemblyError):
            assemble("bar v0\n")
        with self.assertRaises(AssemblyError):
            assemble("lds v0\n")
        with self.assertRaises(AssemblyError):
            assemble("sts v0, v1, v2\n")

    def test_noncanonical_fields_disassemble_as_data(self) -> None:
        word = encode(Opcode.BAR) | 0x1
        self.assertEqual(disassemble([word]), ".word 0x0a000001\n")


class SharedMemoryTests(unittest.TestCase):
    def test_lds_sts_are_lane_wise_and_barrier_tracks_count(self) -> None:
        source = """
        lid v0
        shli v0, v0, 2
        addi v1, v0, 0x100
        lds v2, v1
        addi v3, v0, 0x200
        sts v2, v3
        bar
        addi v4, v0, 0x200
        lds v5, v4
        halt
        """
        emulator = Emulator()
        emulator.write_shared_words(0x100, list(range(1, 17)))
        emulator.load_words(assemble(source))
        records = emulator.run(trace=True)

        self.assertEqual(emulator.read_shared_words(0x200, 16), list(range(1, 17)))
        self.assertEqual(emulator.regs[5], list(range(1, 17)))
        self.assertEqual(emulator.barriers, 1)
        self.assertEqual(records[3].text, "lds v2, v1")
        self.assertEqual(records[3].values, tuple(range(1, 17)))
        self.assertEqual(records[5].text, "sts v2, v3")
        self.assertEqual(records[5].shared_writes[0], (0x200, 1))
        self.assertEqual(records[5].shared_writes[-1], (0x200 + 15 * 4, 16))
        self.assertEqual(records[5].memory_writes, ())
        self.assertIn("smem[0x0200]=1", records[5].format_line())
        self.assertEqual(records[6].text, "bar")
        self.assertEqual(records[8].text, "lds v5, v4")

    def test_shared_and_global_memory_are_separate(self) -> None:
        emulator = Emulator()
        emulator.write_words(0x100, [0xAA] * 16)
        emulator.write_shared_words(0x100, [0xBB] * 16)
        emulator.load_words(
            assemble(
                """
                movi v0, 0x100
                lds v1, v0
                stg v1, v0
                halt
                """
            )
        )
        emulator.run()
        self.assertEqual(emulator.read_shared_words(0x100, 4), [0xBB] * 4)
        self.assertEqual(emulator.regs[1], [0xBB] * WARP_WIDTH)
        self.assertEqual(emulator.read_words(0x100, 1), [0xBB])
        self.assertEqual(emulator.read_words(0x104, 4), [0xAA] * 4)

    def test_shared_misaligned_and_out_of_range_trap(self) -> None:
        with self.assertRaises(EmulationError) as ctx:
            run_source("movi v0, 0x102\nlds v1, v0\nhalt\n")
        self.assertIn("misaligned shared access", str(ctx.exception))

        with self.assertRaises(EmulationError) as ctx:
            run_source("movi v0, 0x100\nlds v1, v0\nhalt\n", shared_size=0x100)
        self.assertIn("shared memory access out of range", str(ctx.exception))

        with self.assertRaises(EmulationError) as ctx:
            run_source("movi v0, 0x102\nsts v1, v0\nhalt\n")
        self.assertIn("misaligned shared access", str(ctx.exception))

    def test_sts_validates_all_lanes_before_writing(self) -> None:
        source = """
        lid v0
        shli v0, v0, 2
        movi v1, 0xCC
        add v2, v0, v1
        movi v3, 7
        sts v3, v2
        halt
        """
        emulator = Emulator(shared_size=0x100)
        emulator.load_words(assemble(source))
        with self.assertRaises(EmulationError) as ctx:
            emulator.run()
        self.assertIn("shared memory access out of range", str(ctx.exception))
        self.assertEqual(emulator.read_shared_words(0xCC, 13), [0] * 13)

    def test_shared_helper_validation(self) -> None:
        emulator = Emulator(shared_size=0x100)
        with self.assertRaises(EmulationError):
            emulator.write_shared_words(0x2, [1])
        with self.assertRaises(EmulationError):
            emulator.write_shared_words(0xFC, [1, 2])
        with self.assertRaises(EmulationError):
            emulator.read_shared_words(0x0, -1)
        with self.assertRaises(ValueError):
            Emulator(shared_size=0)
        with self.assertRaises(ValueError):
            Emulator(shared_size=2)


class SharedAddExampleTests(unittest.TestCase):
    def test_shared_add_example_end_to_end(self) -> None:
        words = assemble(EXAMPLE.read_text(encoding="utf-8"))
        self.assertEqual(decode_object(encode_object(words)), words)
        self.assertEqual(assemble(disassemble(words)), words)

        emulator = Emulator()
        emulator.load_object(encode_object(words))
        records = emulator.run(trace=True)

        self.assertTrue(emulator.halted)
        self.assertEqual(emulator.steps, 13)
        self.assertEqual(len(records), 13)
        self.assertEqual(emulator.barriers, 1)
        expected = [101 * (lane + 1) for lane in range(16)]
        self.assertEqual(emulator.read_words(0x300, 16), expected)
        self.assertEqual(emulator.read_shared_words(0, 16), expected)
        self.assertEqual(records[7].text, "sts v5, v0")
        self.assertEqual(records[8].text, "bar")
        self.assertEqual(records[9].text, "lds v6, v0")
        self.assertEqual(records[-1].text, "halt")

    def test_cli_dump_shared(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = cli_main(
                [
                    "run",
                    str(EXAMPLE),
                    "--dump",
                    "0x300:4",
                    "--dump-shared",
                    "0x0:4",
                ]
            )
        self.assertEqual(rc, 0)
        output = stdout.getvalue()
        self.assertIn("memory 0x0300: [101, 202, 303, 404]", output)
        self.assertIn("shared 0x0000: [101, 202, 303, 404]", output)
        self.assertIn("halted after 13 steps", output)


if __name__ == "__main__":
    unittest.main()
