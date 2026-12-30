import unittest

from warpforge.assembler import AssemblyError, assemble
from warpforge.disassembler import disassemble, disassemble_word
from warpforge.isa import Opcode, decode, encode
from warpforge.objectfile import ObjectFormatError, decode_object, encode_object


class EncodingTests(unittest.TestCase):
    def test_encode_decode_fields(self) -> None:
        word = encode(Opcode.ADDI, rd=3, ra=7, imm=-1)
        self.assertEqual(word, 0x03370FFF)
        inst = decode(word)
        self.assertEqual(inst.opcode, Opcode.ADDI)
        self.assertEqual((inst.rd, inst.ra, inst.rb), (3, 7, 0))
        self.assertEqual(inst.imm, 0xFFF)
        self.assertEqual(inst.imm_signed, -1)

    def test_encode_rejects_bad_register(self) -> None:
        with self.assertRaises(ValueError):
            encode(Opcode.LID, rd=16)

    def test_decode_rejects_unknown_opcode(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            decode(0x00000000)
        self.assertIn("unknown opcode 0x00", str(ctx.exception))


class AssemblerTests(unittest.TestCase):
    def test_assemble_all_instructions_and_syntax_forms(self) -> None:
        source = """
        # comments and case are ignored
        LID v0
        shli V0, v0, 2 ; semicolon comment
        addi v1, v0, -1
        movi v2, 0x7ff
        add v3, v1, v2
        mul v5, v3, v2
        ldg v4, v3
        stg v4, v1
        halt
        """
        words = assemble(source)
        self.assertEqual(
            words,
            [
                encode(Opcode.LID, rd=0),
                encode(Opcode.SHLI, rd=0, ra=0, imm=2),
                encode(Opcode.ADDI, rd=1, ra=0, imm=-1),
                encode(Opcode.MOVI, rd=2, imm=0x7FF),
                encode(Opcode.ADD, rd=3, ra=1, rb=2),
                encode(Opcode.MUL, rd=5, ra=3, rb=2),
                encode(Opcode.LDG, rd=4, ra=3),
                encode(Opcode.STG, rd=4, ra=1),
                encode(Opcode.HALT),
            ],
        )

    def test_org_pads_with_words_and_word_emits_raw_data(self) -> None:
        words = assemble(".org 0x10\n.word 1, 0xFFFFFFFF\n")
        self.assertEqual(len(words), 6)
        self.assertEqual(words[:4], [0, 0, 0, 0])
        self.assertEqual(words[4:], [1, 0xFFFFFFFF])

    def test_org_must_move_forward_and_align(self) -> None:
        with self.assertRaises(AssemblyError) as ctx:
            assemble("halt\n.org 0x0\n")
        self.assertIn("backwards", str(ctx.exception))
        with self.assertRaises(AssemblyError) as ctx:
            assemble(".org 0x2\n")
        self.assertIn("multiple of 4", str(ctx.exception))

    def test_invalid_register_reports_line_number(self) -> None:
        with self.assertRaises(AssemblyError) as ctx:
            assemble("halt\nmovi v16, 1\n")
        self.assertIn("line 2:", str(ctx.exception))
        self.assertIn("out of range", str(ctx.exception))

    def test_immediate_ranges(self) -> None:
        for source in (
            "movi v0, 2048\n",
            "addi v0, v1, -2049\n",
            "shli v0, v1, 32\n",
            "shli v0, v1, -1\n",
        ):
            with self.subTest(source=source):
                with self.assertRaises(AssemblyError):
                    assemble(source)

    def test_operand_count_and_unknown_mnemonic(self) -> None:
        with self.assertRaises(AssemblyError):
            assemble("add v0, v1\n")
        with self.assertRaises(AssemblyError):
            assemble("pow v0, v1\n")

    def test_disassembly_round_trips(self) -> None:
        source = """
        lid v0
        shli v0, v0, 2
        addi v1, v0, 0x100
        ldg v2, v1
        add v3, v2, v0
        mul v4, v3, v0
        stg v4, v1
        halt
        """
        words = assemble(source)
        text = disassemble(words)
        self.assertIn("shli v0, v0, 2", text)
        self.assertIn("mul v4, v3, v0", text)
        self.assertEqual(assemble(text), words)

    def test_disassembler_emits_dot_word_for_noncanonical_and_data_words(self) -> None:
        words = [
            0x00000000,
            0xFFFFFFFF,
            encode(Opcode.HALT) | 0x1,
            encode(Opcode.MUL, rd=1, ra=2, rb=3) | 0x1,
        ]
        self.assertEqual(disassemble_word(words[0]), ".word 0x00000000")
        self.assertEqual(disassemble_word(words[1]), ".word 0xffffffff")
        self.assertEqual(disassemble_word(words[2]), ".word 0xff000001")
        self.assertEqual(disassemble_word(words[3]), ".word 0x10123001")
        self.assertEqual(assemble(disassemble(words)), words)

    def test_disassemble_with_addresses(self) -> None:
        words = assemble("lid v0\nhalt\n")
        self.assertEqual(
            disassemble(words, show_addresses=True),
            "0000: lid v0\n0004: halt\n",
        )


class SymbolAssemblerTests(unittest.TestCase):
    def test_symbols_resolve_in_immediates_and_directives(self) -> None:
        words = assemble(
            """
            movi v0, BASE
            addi v1, v0, OFFSET
            .org DATA
            .word VALUE
            """,
            symbols={
                "BASE": 0x100,
                "OFFSET": 16,
                "DATA": 0x10,
                "VALUE": 0xDEADBEEF,
            },
        )
        self.assertEqual(
            words,
            [
                encode(Opcode.MOVI, rd=0, imm=0x100),
                encode(Opcode.ADDI, rd=1, ra=0, imm=16),
                0,
                0,
                0xDEADBEEF,
            ],
        )

    def test_symbols_work_alongside_labels(self) -> None:
        words = assemble(
            """
            movi v0, START
            loop:
            addi v0, v0, STEP
            bra loop
            halt
            """,
            symbols={"START": 10, "STEP": 1},
        )
        self.assertEqual(
            words,
            [
                encode(Opcode.MOVI, rd=0, imm=10),
                encode(Opcode.ADDI, rd=0, ra=0, imm=1),
                encode(Opcode.BRA, imm=-2),
                encode(Opcode.HALT),
            ],
        )

    def test_unknown_symbol_reports_line_number(self) -> None:
        with self.assertRaises(AssemblyError) as ctx:
            assemble("halt\nmovi v0, MISSING\n", symbols={"KNOWN": 1})
        self.assertIn("line 2:", str(ctx.exception))
        self.assertIn("unknown symbol", str(ctx.exception))

    def test_symbol_immediate_range_is_checked(self) -> None:
        with self.assertRaisesRegex(AssemblyError, "out of 12-bit signed range"):
            assemble("movi v0, FAR\n", symbols={"FAR": 0x800})
        with self.assertRaisesRegex(AssemblyError, "out of 12-bit signed range"):
            assemble("addi v0, v1, NEG\n", symbols={"NEG": -2049})

    def test_invalid_symbols_are_rejected(self) -> None:
        for symbols in ({"1BAD": 1}, {1: 1}, {"A": "1"}, {"A": True}):
            with self.subTest(symbols=symbols):
                with self.assertRaises(AssemblyError):
                    assemble("halt\n", symbols=symbols)
        with self.assertRaisesRegex(AssemblyError, "conflicts with a label"):
            assemble("loop:\nhalt\nmovi v0, loop\n", symbols={"loop": 0x100})


class ObjectFormatTests(unittest.TestCase):
    def test_encode_decode_round_trip(self) -> None:
        data = encode_object([1, 0xFFFFFFFF, 0])
        self.assertTrue(data.startswith(b"WFO1"))
        self.assertEqual(decode_object(data), [1, 0xFFFFFFFF, 0])

    def test_empty_object(self) -> None:
        self.assertEqual(decode_object(encode_object([])), [])

    def test_malformed_objects(self) -> None:
        with self.assertRaises(ObjectFormatError):
            decode_object(b"WFO")
        with self.assertRaises(ObjectFormatError):
            decode_object(b"BAD!" + b"\x00" * 4)
        good = encode_object([1, 2])
        with self.assertRaises(ObjectFormatError) as ctx:
            decode_object(good[:-2])
        self.assertIn("truncated", str(ctx.exception))
        with self.assertRaises(ObjectFormatError) as ctx:
            decode_object(good + b"\x00")
        self.assertIn("trailing", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
