import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from warpforge.assembler import AssemblyError, assemble
from warpforge.cli import main as cli_main
from warpforge.disassembler import disassemble, disassemble_word
from warpforge.emulator import EmulationError, Emulator
from warpforge.isa import (
    CONDITION_NAMES,
    FULL_LANE_MASK,
    WARP_WIDTH,
    Opcode,
    decode,
    encode,
)
from warpforge.objectfile import decode_object, encode_object

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "predicated_add.wfasm"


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


class PredicateEncodingTests(unittest.TestCase):
    def test_encode_decode_setp_and_guard_fields(self) -> None:
        word = encode(Opcode.SETP, rd=2, ra=5, rb=6, imm=4)
        inst = decode(word)
        self.assertEqual(inst.opcode, Opcode.SETP)
        self.assertEqual((inst.rd, inst.ra, inst.rb, inst.imm), (2, 5, 6, 4))
        self.assertEqual(
            decode(encode(Opcode.GUARD, rd=3)).opcode, Opcode.GUARD
        )

    def test_assemble_disassemble_round_trip(self) -> None:
        source = """
        setp p0, v1, v2, eq
        setp p1, v3, v4, ne
        setp p2, v5, v6, lt
        setp p3, v7, v8, le
        setp p0, v9, v10, gt
        setp p1, v11, v12, ge
        guard p2
        add v1, v2, v3
        halt
        """
        words = assemble(source)
        self.assertEqual(
            words,
            [
                encode(Opcode.SETP, rd=0, ra=1, rb=2, imm=0),
                encode(Opcode.SETP, rd=1, ra=3, rb=4, imm=1),
                encode(Opcode.SETP, rd=2, ra=5, rb=6, imm=2),
                encode(Opcode.SETP, rd=3, ra=7, rb=8, imm=3),
                encode(Opcode.SETP, rd=0, ra=9, rb=10, imm=4),
                encode(Opcode.SETP, rd=1, ra=11, rb=12, imm=5),
                encode(Opcode.GUARD, rd=2),
                encode(Opcode.ADD, rd=1, ra=2, rb=3),
                encode(Opcode.HALT),
            ],
        )
        text = disassemble(words)
        self.assertIn("setp p0, v1, v2, eq", text)
        self.assertIn("setp p1, v11, v12, ge", text)
        self.assertIn("guard p2", text)
        self.assertEqual(assemble(text), words)

    def test_at_predicate_sugar_and_case_insensitivity(self) -> None:
        words = assemble("@P1 ADD V3, V1, V2\n")
        self.assertEqual(
            words,
            [
                encode(Opcode.GUARD, rd=1),
                encode(Opcode.ADD, rd=3, ra=1, rb=2),
            ],
        )
        self.assertEqual(
            disassemble(words), "guard p1\nadd v3, v1, v2\n"
        )
        self.assertEqual(assemble(disassemble(words)), words)

        words = assemble("@p0 setp p1, v2, v3, lt\nhalt\n")
        self.assertEqual(
            words,
            [
                encode(Opcode.GUARD, rd=0),
                encode(Opcode.SETP, rd=1, ra=2, rb=3, imm=2),
                encode(Opcode.HALT),
            ],
        )

    def test_operand_validation(self) -> None:
        for source in (
            "setp p4, v0, v1, eq\n",
            "setp v0, v1, v2, eq\n",
            "setp p0, v1, v2\n",
            "setp p0, v1, v2, wat\n",
            "guard\n",
            "guard p4\n",
            "guard v0\n",
            "@p0\n",
            "@p4 add v0, v1, v2\n",
            "@p0 bar\n",
            "@p0 halt\n",
            "@p0 guard p0\n",
            "@p0 .org 0x100\n",
        ):
            with self.subTest(source=source):
                with self.assertRaises(AssemblyError):
                    assemble(source)

    def test_noncanonical_predicate_fields_disassemble_as_data(self) -> None:
        words = [
            encode(Opcode.SETP, rd=4, ra=1, rb=2, imm=0),
            encode(Opcode.SETP, rd=0, ra=1, rb=2, imm=6),
            encode(Opcode.GUARD, rd=4),
            encode(Opcode.GUARD, rd=0) | 1,
        ]
        for word in words:
            with self.subTest(word=f"0x{word:08x}"):
                self.assertEqual(
                    disassemble_word(word), f".word 0x{word:08x}"
                )
        self.assertEqual(assemble(disassemble(words)), words)


class PredicateExecutionTests(unittest.TestCase):
    def test_setp_condition_codes_are_unsigned(self) -> None:
        comparisons = {
            "eq": lambda left, right: left == right,
            "ne": lambda left, right: left != right,
            "lt": lambda left, right: left < right,
            "le": lambda left, right: left <= right,
            "gt": lambda left, right: left > right,
            "ge": lambda left, right: left >= right,
        }
        for name in CONDITION_NAMES:
            with self.subTest(condition=name):
                emulator, records = run_source(
                    f"lid v0\nmovi v1, 8\nsetp p0, v0, v1, {name}\nhalt\n"
                )
                expected = 0
                for lane in range(WARP_WIDTH):
                    if comparisons[name](lane, 8):
                        expected |= 1 << lane
                self.assertEqual(emulator.preds[0], expected)
                self.assertEqual(records[2].predicate_writes, ((0, expected),))
                self.assertEqual(records[2].text, f"setp p0, v0, v1, {name}")
                self.assertIn(f"p0=0x{expected:04x}", records[2].format_line())

        emulator, records = run_source(
            "movi v0, -1\nmovi v1, 0\n"
            "setp p0, v0, v1, gt\nsetp p1, v0, v1, lt\nhalt\n"
        )
        self.assertEqual(emulator.preds[0], FULL_LANE_MASK)
        self.assertEqual(emulator.preds[1], 0)
        self.assertEqual(records[2].predicate_writes, ((0, FULL_LANE_MASK),))

    def test_guard_masks_alu_writes_and_preserves_inactive_lanes(self) -> None:
        emulator, records = run_source(
            """
            lid v0
            movi v1, 8
            setp p0, v0, v1, lt
            movi v2, 42
            @p0 addi v2, v2, 1
            halt
            """
        )
        self.assertEqual(emulator.regs[2], [43] * 8 + [42] * 8)
        self.assertEqual(records[2].predicate_writes, ((0, 0x00FF),))
        self.assertEqual(records[4].text, "guard p0")
        guarded = records[5]
        self.assertEqual(guarded.text, "addi v2, v2, 1")
        self.assertEqual(guarded.active_mask, 0x00FF)
        self.assertEqual(guarded.values, tuple([43] * 8 + [42] * 8))
        line = guarded.format_line()
        self.assertIn("active=0x00ff", line)
        self.assertIn("v2=[43, 43, 43, 43, 43, 43, 43, 43, 42", line)
        self.assertIsNone(records[6].active_mask)

    def test_guard_resets_after_one_instruction(self) -> None:
        emulator, records = run_source(
            """
            lid v0
            movi v1, 4
            setp p0, v0, v1, lt
            movi v2, 0
            @p0 movi v2, 9
            movi v3, 5
            halt
            """
        )
        self.assertEqual(emulator.regs[2], [9] * 4 + [0] * 12)
        self.assertEqual(emulator.regs[3], [5] * WARP_WIDTH)
        self.assertEqual(records[5].active_mask, 0x000F)
        self.assertIsNone(records[6].active_mask)

    def test_guarded_setp_preserves_inactive_predicate_bits(self) -> None:
        emulator, records = run_source(
            """
            lid v0
            movi v1, 8
            setp p0, v0, v1, lt
            setp p1, v0, v0, eq
            @p0 setp p1, v0, v0, ne
            halt
            """
        )
        self.assertEqual(emulator.preds[0], 0x00FF)
        self.assertEqual(emulator.preds[1], 0xFF00)
        guarded = records[5]
        self.assertEqual(guarded.active_mask, 0x00FF)
        self.assertEqual(guarded.predicate_writes, ((1, 0xFF00),))
        self.assertIn("p1=0xff00", guarded.format_line())

    def test_guarded_store_only_writes_active_lanes(self) -> None:
        source = """
            lid v0
            movi v1, 8
            setp p0, v0, v1, lt
            shli v2, v0, 2
            addi v2, v2, 0x100
            movi v3, 99
            @p0 stg v3, v2
            halt
        """
        emulator = Emulator(memory_size=0x120)
        emulator.load_words(assemble(source))
        records = emulator.run(trace=True)
        self.assertEqual(emulator.read_words(0x100, 8), [99] * 8)
        store = records[7]
        self.assertEqual(store.text, "stg v3, v2")
        self.assertEqual(store.active_mask, 0x00FF)
        self.assertEqual(
            store.memory_writes,
            tuple((0x100 + lane * 4, 99) for lane in range(8)),
        )

        with self.assertRaises(EmulationError) as ctx:
            run_source(source.replace("@p0 stg", "stg"), memory_size=0x120)
        self.assertIn("out of range", str(ctx.exception))

    def test_guarded_load_skips_inactive_lanes(self) -> None:
        source = """
            lid v0
            movi v2, 8
            setp p0, v0, v2, lt
            shli v1, v0, 2
            addi v1, v1, 0x100
            movi v3, 7
            @p0 ldg v3, v1
            halt
        """
        emulator = Emulator(memory_size=0x120)
        emulator.load_words(assemble(source))
        emulator.write_words(0x100, [11, 22, 33, 44, 55, 66, 77, 88])
        records = emulator.run(trace=True)
        expected = [11, 22, 33, 44, 55, 66, 77, 88] + [7] * 8
        self.assertEqual(emulator.regs[3], expected)
        load = records[7]
        self.assertEqual(load.text, "ldg v3, v1")
        self.assertEqual(load.active_mask, 0x00FF)
        self.assertEqual(load.values, tuple(expected))

    def test_guarded_store_validates_active_lanes_before_writing(self) -> None:
        source = """
            lid v0
            shli v0, v0, 2
            addi v1, v0, 0x40
            ldg v2, v1
            movi v3, 8
            setp p0, v0, v3, lt
            movi v4, 7
            @p0 stg v4, v2
            halt
        """
        emulator = Emulator()
        emulator.load_words(assemble(source))
        emulator.write_words(0x40, [0x100, 0x102] + [0x100] * 14)
        with self.assertRaises(EmulationError) as ctx:
            emulator.run()
        self.assertIn("misaligned", str(ctx.exception))
        self.assertEqual(emulator.read_words(0x100, 1), [0])

    def test_guard_with_empty_mask_is_a_no_op(self) -> None:
        emulator, records = run_source(
            """
            movi v0, 0x400
            movi v1, 5
            setp p0, v1, v1, ne
            @p0 movi v1, 99
            @p0 stg v1, v0
            halt
            """,
            memory_size=0x100,
        )
        self.assertEqual(emulator.preds[0], 0)
        self.assertEqual(emulator.regs[1], [5] * WARP_WIDTH)
        self.assertEqual(records[4].active_mask, 0)
        self.assertEqual(records[4].values, (5,) * WARP_WIDTH)
        self.assertEqual(records[6].active_mask, 0)
        self.assertEqual(records[6].memory_writes, ())

    def test_guard_cannot_target_control_ops(self) -> None:
        for target in ("bar", "halt", "guard p1"):
            with self.subTest(target=target):
                with self.assertRaises(EmulationError) as ctx:
                    run_source(f"guard p0\n{target}\nhalt\n")
                self.assertIn("cannot guard", str(ctx.exception))

    def test_invalid_setp_and_guard_fields_trap_from_raw_words(self) -> None:
        cases = [
            (
                encode(Opcode.SETP, rd=4, ra=0, rb=0, imm=0),
                "invalid predicate register p4",
            ),
            (
                encode(Opcode.SETP, rd=0, ra=0, rb=0, imm=6),
                "invalid condition code 6",
            ),
            (encode(Opcode.GUARD, rd=4), "invalid predicate register p4"),
        ]
        for word, message in cases:
            with self.subTest(word=f"0x{word:08x}"):
                emulator = Emulator()
                emulator.load_words([word, encode(Opcode.HALT)])
                with self.assertRaises(EmulationError) as ctx:
                    emulator.run()
                self.assertIn(message, str(ctx.exception))


class PredicatedAddExampleTests(unittest.TestCase):
    def test_example_end_to_end(self) -> None:
        words = assemble(EXAMPLE.read_text(encoding="utf-8"))
        self.assertEqual(decode_object(encode_object(words)), words)
        self.assertEqual(assemble(disassemble(words)), words)

        emulator = Emulator()
        emulator.load_object(encode_object(words))
        records = emulator.run(trace=True)

        self.assertTrue(emulator.halted)
        self.assertEqual(emulator.steps, 14)
        self.assertEqual(len(records), 14)
        expected = [
            11,
            2,
            33,
            4,
            55,
            66,
            7,
            88,
            99,
            10,
            121,
            132,
            143,
            14,
            165,
            176,
        ]
        self.assertEqual(emulator.read_words(0x300, 16), expected)
        expected_mask = sum(
            1 << lane
            for lane in (0, 2, 4, 5, 7, 8, 10, 11, 12, 14, 15)
        )
        self.assertEqual(records[8].text, "setp p0, v4, v7, ne")
        self.assertEqual(records[8].predicate_writes, ((0, expected_mask),))
        self.assertEqual(records[9].text, "guard p0")
        self.assertEqual(records[10].text, "add v5, v2, v4")
        self.assertEqual(records[10].active_mask, expected_mask)
        self.assertEqual(records[-1].text, "halt")

    def test_cli_dump_predicated_add(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = cli_main(
                ["run", str(EXAMPLE), "--dump", "0x300:4"]
            )
        self.assertEqual(rc, 0)
        output = stdout.getvalue()
        self.assertIn("memory 0x0300: [11, 2, 33, 4]", output)
        self.assertIn("halted after 14 steps", output)


if __name__ == "__main__":
    unittest.main()
