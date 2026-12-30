import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from warpforge.assembler import AssemblyError, assemble
from warpforge.cli import main as cli_main
from warpforge.disassembler import disassemble, disassemble_word
from warpforge.emulator import EmulationError, Emulator
from warpforge.isa import FULL_LANE_MASK, WARP_WIDTH, Opcode, decode, encode
from warpforge.objectfile import decode_object, encode_object

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "divergent_select.wfasm"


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


class BranchEncodingTests(unittest.TestCase):
    def test_encode_decode_ssy_sync_bra(self) -> None:
        self.assertEqual(decode(encode(Opcode.SSY)).opcode, Opcode.SSY)
        self.assertEqual(decode(encode(Opcode.SYNC)).opcode, Opcode.SYNC)
        word = encode(Opcode.BRA, imm=(-3) & 0xFFF)
        inst = decode(word)
        self.assertEqual(inst.opcode, Opcode.BRA)
        self.assertEqual(inst.imm_signed, -3)

    def test_assemble_disassemble_round_trip(self) -> None:
        source = """
        ssy
        @p0 bra target
        bra -2
        target:
        sync
        halt
        """
        words = assemble(source)
        self.assertEqual(
            words,
            [
                encode(Opcode.SSY),
                encode(Opcode.GUARD, rd=0),
                encode(Opcode.BRA, imm=1),
                encode(Opcode.BRA, imm=(-2) & 0xFFF),
                encode(Opcode.SYNC),
                encode(Opcode.HALT),
            ],
        )
        text = disassemble(words)
        self.assertEqual(
            text,
            "ssy\nguard p0\nbra +1\nbra -2\nsync\nhalt\n",
        )
        self.assertEqual(assemble(text), words)

    def test_labels_forward_backward_and_same_line(self) -> None:
        source = """
        movi v0, 0
        movi v1, 3
        loop: addi v0, v0, 1
        setp p0, v0, v1, lt
        @p0 bra loop
        halt
        """
        emulator, records = run_source(source)
        self.assertEqual(emulator.regs[0], [3] * WARP_WIDTH)
        self.assertEqual(records[-1].text, "halt")

    def test_label_and_branch_validation(self) -> None:
        for source, message in (
            ("bra nowhere\nhalt\n", "undefined label"),
            ("x: halt\nx: halt\n", "duplicate label"),
            ("1bad: halt\n", "invalid label"),
            ("bra 2048\nhalt\n", "out of 12-bit"),
            ("bra -2049\nhalt\n", "out of 12-bit"),
            ("ssy 1\nhalt\n", "ssy expects 0"),
            ("sync p0\nhalt\n", "sync expects 0"),
            ("bra\nhalt\n", "bra expects 1"),
            ("@p0 ssy\nhalt\n", "cannot predicate"),
            ("@p0 sync\nhalt\n", "cannot predicate"),
        ):
            with self.subTest(source=source):
                with self.assertRaisesRegex(AssemblyError, message):
                    assemble(source)

    def test_noncanonical_branch_words_disassemble_as_data(self) -> None:
        words = [
            encode(Opcode.SSY, rd=1),
            encode(Opcode.SYNC, ra=1),
            encode(Opcode.BRA, rb=1),
            encode(Opcode.BRA, ra=1, imm=2),
        ]
        for word in words:
            with self.subTest(word=f"0x{word:08x}"):
                self.assertEqual(
                    disassemble_word(word), f".word 0x{word:08x}"
                )
        self.assertEqual(assemble(disassemble(words)), words)


class BranchExecutionTests(unittest.TestCase):
    def test_if_else_divergence_and_reconvergence(self) -> None:
        source = """
        lid v0
        movi v1, 8
        setp p0, v0, v1, lt
        movi v2, 0
        ssy
        @p0 bra then_path
        movi v2, 200
        bra join
        then_path:
        movi v2, 100
        join:
        sync
        halt
        """
        emulator, records = run_source(source)
        self.assertEqual(emulator.regs[2], [100] * 8 + [200] * 8)
        self.assertEqual(emulator.active_mask, FULL_LANE_MASK)
        self.assertEqual(emulator.divergence_stack, [])
        self.assertEqual(records[5].text, "guard p0")
        self.assertEqual(records[6].text, "bra +2")
        self.assertEqual(records[6].active_mask, 0x00FF)
        self.assertEqual(records[7].text, "movi v2, 100")
        self.assertEqual(records[8].text, "sync")
        self.assertEqual(records[8].active_mask, 0xFF00)
        self.assertEqual(records[9].text, "movi v2, 200")
        self.assertEqual(records[10].text, "bra +1")
        self.assertEqual(records[11].text, "sync")
        self.assertEqual(records[11].active_mask, FULL_LANE_MASK)

    def test_nested_divergence_restores_masks_in_order(self) -> None:
        source = """
        lid v0
        movi v1, 8
        setp p0, v0, v1, lt
        movi v2, 4
        setp p1, v0, v2, lt
        movi v3, 0
        ssy
        @p0 bra outer_true
        movi v3, 100
        bra outer_join
        outer_true:
        ssy
        @p1 bra inner_true
        movi v3, 20
        bra inner_join
        inner_true:
        movi v3, 10
        inner_join:
        sync
        outer_join:
        sync
        halt
        """
        emulator, _ = run_source(source)
        self.assertEqual(emulator.regs[3], [10] * 4 + [20] * 4 + [100] * 8)
        self.assertEqual(emulator.active_mask, FULL_LANE_MASK)
        self.assertEqual(emulator.divergence_stack, [])

    def test_uniform_branch_loop_needs_no_ssy(self) -> None:
        source = """
        movi v0, 0
        movi v1, 5
        movi v2, 0
        loop:
        addi v2, v2, 1
        addi v0, v0, 1
        setp p0, v0, v1, lt
        @p0 bra loop
        halt
        """
        emulator, records = run_source(source)
        self.assertEqual(emulator.regs[0], [5] * WARP_WIDTH)
        self.assertEqual(emulator.regs[2], [5] * WARP_WIDTH)
        self.assertEqual(emulator.divergence_stack, [])
        self.assertEqual(emulator.active_mask, FULL_LANE_MASK)
        self.assertEqual(sum(1 for r in records if r.text == "bra -5"), 5)

    def test_zero_mask_branch_falls_through_without_divergence(self) -> None:
        source = """
        movi v0, 7
        movi v1, 7
        setp p0, v0, v1, ne
        movi v2, 1
        @p0 bra skip
        movi v2, 2
        skip:
        halt
        """
        emulator, records = run_source(source)
        self.assertEqual(emulator.regs[2], [2] * WARP_WIDTH)
        self.assertEqual(emulator.preds[0], 0)
        branch = records[5]
        self.assertEqual(branch.text, "bra +1")
        self.assertEqual(branch.active_mask, FULL_LANE_MASK)

    def test_guard_intersects_current_active_mask(self) -> None:
        source = """
        lid v0
        movi v1, 4
        setp p0, v0, v1, lt
        movi v2, 8
        setp p1, v0, v2, lt
        movi v3, 0
        ssy
        @p0 bra path
        bra join
        path:
        @p1 movi v3, 9
        join:
        sync
        halt
        """
        emulator, records = run_source(source)
        self.assertEqual(emulator.regs[3], [9] * 4 + [0] * 12)
        guarded = next(r for r in records if r.text == "movi v3, 9")
        self.assertEqual(guarded.active_mask, 0x000F)

    def test_branch_traps(self) -> None:
        with self.assertRaisesRegex(EmulationError, "sync without matching ssy"):
            run_source("sync\nhalt\n")

        divergent = """
        lid v0
        movi v1, 8
        setp p0, v0, v1, lt
        @p0 bra +1
        halt
        halt
        """
        with self.assertRaisesRegex(EmulationError, "divergent branch without ssy"):
            run_source(divergent)

        for target in ("ssy", "sync"):
            with self.subTest(target=target):
                with self.assertRaisesRegex(EmulationError, "cannot guard"):
                    run_source(f"guard p0\n{target}\nhalt\n")

        emulator = Emulator(memory_size=0x40)
        emulator.load_words(
            [encode(Opcode.BRA, imm=20), encode(Opcode.HALT)]
        )
        with self.assertRaisesRegex(EmulationError, "branch target out of range"):
            emulator.run()


class DivergentSelectExampleTests(unittest.TestCase):
    def test_example_end_to_end(self) -> None:
        words = assemble(EXAMPLE.read_text(encoding="utf-8"))
        self.assertEqual(decode_object(encode_object(words)), words)
        self.assertEqual(assemble(disassemble(words)), words)

        emulator = Emulator()
        emulator.load_object(encode_object(words))
        records = emulator.run(trace=True)

        self.assertTrue(emulator.halted)
        self.assertEqual(emulator.steps, 19)
        self.assertEqual(len(records), 19)
        expected = [
            17,
            4,
            17,
            8,
            17,
            12,
            17,
            16,
            18,
            20,
            22,
            24,
            26,
            28,
            30,
            32,
        ]
        self.assertEqual(emulator.read_words(0x300, 16), expected)
        self.assertEqual(emulator.active_mask, FULL_LANE_MASK)
        self.assertEqual(emulator.divergence_stack, [])
        self.assertEqual(records[8].text, "ssy")
        self.assertEqual(records[9].text, "guard p0")
        self.assertEqual(records[10].text, "bra +2")
        self.assertEqual(records[10].active_mask, 0x0055)
        self.assertEqual(records[12].text, "sync")
        self.assertEqual(records[12].active_mask, 0xFFAA)
        self.assertEqual(records[15].text, "sync")
        self.assertEqual(records[15].active_mask, FULL_LANE_MASK)

    def test_cli_dump_divergent_select(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = cli_main(["run", str(EXAMPLE), "--dump", "0x300:4"])
        self.assertEqual(rc, 0)
        output = stdout.getvalue()
        self.assertIn("memory 0x0300: [17, 4, 17, 8]", output)
        self.assertIn("halted after 19 steps", output)


if __name__ == "__main__":
    unittest.main()
