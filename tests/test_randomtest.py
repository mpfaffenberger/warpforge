import contextlib
import io
import unittest

from warpforge.cli import main
from warpforge.isa import MAX_U32, WARP_WIDTH
from warpforge.oracle import SpecInstruction, execute_spec
from warpforge.randomtest import (
    SUPPORTED_MNEMONICS,
    RandomCase,
    RandomTestFailure,
    check_case,
    generate_case,
    run_random_tests,
)


class OracleTests(unittest.TestCase):
    def test_arithmetic_and_moves_match_spec(self) -> None:
        state = execute_spec(
            [
                SpecInstruction("lid", rd=0),
                SpecInstruction("movi", rd=1, imm=-1),
                SpecInstruction("add", rd=2, ra=0, rb=1),
                SpecInstruction("mul", rd=3, ra=2, rb=0),
                SpecInstruction("shli", rd=4, ra=0, imm=31),
                SpecInstruction("addi", rd=5, ra=1, imm=1),
            ]
        )
        for lane in range(WARP_WIDTH):
            self.assertEqual(state.regs[0][lane], lane)
            self.assertEqual(state.regs[1][lane], MAX_U32)
            self.assertEqual(state.regs[2][lane], (lane - 1) & MAX_U32)
            self.assertEqual(
                state.regs[3][lane],
                (((lane - 1) & MAX_U32) * lane) & MAX_U32,
            )
            self.assertEqual(state.regs[4][lane], (lane << 31) & MAX_U32)
            self.assertEqual(state.regs[5][lane], 0)

    def test_setp_conditions_are_unsigned(self) -> None:
        left = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        right = 5
        checks = {
            0: lambda a, b: a == b,
            1: lambda a, b: a != b,
            2: lambda a, b: a < b,
            3: lambda a, b: a <= b,
            4: lambda a, b: a > b,
            5: lambda a, b: a >= b,
        }
        for condition, predicate in checks.items():
            with self.subTest(condition=condition):
                state = execute_spec(
                    [
                        SpecInstruction("lid", rd=0),
                        SpecInstruction("movi", rd=1, imm=right),
                        SpecInstruction(
                            "setp", rd=0, ra=0, rb=1, condition=condition
                        ),
                    ]
                )
                expected = 0
                for lane, value in enumerate(left):
                    if predicate(value, right):
                        expected |= 1 << lane
                self.assertEqual(state.preds[0], expected)

    def test_guards_preserve_inactive_lanes_and_predicates(self) -> None:
        state = execute_spec(
            [
                SpecInstruction("movi", rd=1, imm=8),
                SpecInstruction("lid", rd=0),
                SpecInstruction("setp", rd=0, ra=0, rb=1, condition=2),
                SpecInstruction("setp", rd=1, ra=0, rb=0, condition=0),
                SpecInstruction(
                    "setp", rd=1, ra=0, rb=0, condition=1, guard=0
                ),
                SpecInstruction("movi", rd=2, imm=7),
                SpecInstruction("addi", rd=2, ra=2, imm=1, guard=0),
            ]
        )
        self.assertEqual(state.preds[0], 0x00FF)
        self.assertEqual(state.preds[1], 0xFF00)
        expected_v2 = tuple(8 if lane < 8 else 7 for lane in range(WARP_WIDTH))
        self.assertEqual(state.regs[2], expected_v2)

    def test_unknown_instruction_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            execute_spec([SpecInstruction("sub", rd=0, ra=1, rb=2)])


class GeneratorTests(unittest.TestCase):
    def test_same_seed_is_deterministic(self) -> None:
        first = generate_case(1234)
        second = generate_case(1234)
        self.assertEqual(first, second)
        self.assertNotEqual(first.source, generate_case(1235).source)

    def test_generated_corpus_covers_all_mnemonics_and_guards(self) -> None:
        cases = [generate_case(seed) for seed in range(20)]
        mnemonics = {
            instruction.mnemonic
            for case in cases
            for instruction in case.instructions
        }
        guards = {
            instruction.guard
            for case in cases
            for instruction in case.instructions
        }
        self.assertEqual(mnemonics, set(SUPPORTED_MNEMONICS))
        self.assertTrue(any(guard is not None for guard in guards))
        for case in cases:
            self.assertTrue(case.source.endswith("halt\n"))

    def test_invalid_instruction_count_bounds(self) -> None:
        with self.assertRaises(ValueError):
            generate_case(0, min_instructions=0)
        with self.assertRaises(ValueError):
            generate_case(0, min_instructions=5, max_instructions=4)


class RandomizedCaseTests(unittest.TestCase):
    def test_random_cases_match_emulator(self) -> None:
        cases = run_random_tests(50, seed=2026)
        self.assertEqual(len(cases), 50)

    def test_mismatch_reports_seed_and_first_difference(self) -> None:
        case = RandomCase(
            seed=7,
            instructions=(SpecInstruction("movi", rd=0, imm=1),),
            source="movi v0, 2\nhalt\n",
        )
        with self.assertRaises(RandomTestFailure) as ctx:
            check_case(case, case_index=3)
        message = str(ctx.exception)
        self.assertIn("seed 7", message)
        self.assertIn("case 3", message)
        self.assertIn("v0[0]: emulator=2, oracle=1", message)

    def test_fuzz_cli_reports_success(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["fuzz", "--cases", "5", "--seed", "9"])
        self.assertEqual(code, 0)
        self.assertIn("passed 5 randomized instruction cases", output.getvalue())


if __name__ == "__main__":
    unittest.main()
