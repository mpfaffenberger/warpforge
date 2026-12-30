import contextlib
import io
import unittest

from warpforge.cli import main
from warpforge.isa import MAX_U32, WARP_WIDTH
from warpforge.oracle import SpecInstruction, execute_spec
from warpforge.randomtest import (
    GLOBAL_DATA_BASE,
    MEMORY_MNEMONICS,
    SHARED_DATA_BASE,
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

    def test_global_memory_load_store(self) -> None:
        state = execute_spec(
            [
                SpecInstruction("lid", rd=0),
                SpecInstruction("shli", rd=0, ra=0, imm=2),
                SpecInstruction("movi", rd=1, imm=5),
                SpecInstruction("stg", rd=1, ra=0),
                SpecInstruction("ldg", rd=2, ra=0),
            ],
            memory_size=64,
            initial_memory=[0] * 16,
        )
        self.assertEqual(state.memory, (5,) * 16)
        self.assertEqual(state.regs[2], (5,) * WARP_WIDTH)

    def test_guarded_shared_memory_preserves_inactive_lanes(self) -> None:
        state = execute_spec(
            [
                SpecInstruction("lid", rd=0),
                SpecInstruction("shli", rd=0, ra=0, imm=2),
                SpecInstruction("movi", rd=1, imm=8),
                SpecInstruction("setp", rd=0, ra=0, rb=1, condition=2),
                SpecInstruction("movi", rd=2, imm=7),
                SpecInstruction("movi", rd=3, imm=99),
                SpecInstruction("sts", rd=2, ra=0, guard=0),
                SpecInstruction("lds", rd=3, ra=0, guard=0),
            ],
            shared_size=64,
        )
        self.assertEqual(state.shared[0], 7)
        self.assertEqual(state.shared[1], 7)
        self.assertEqual(state.shared[2], 0)
        expected_v3 = tuple(7 if lane < 2 else 99 for lane in range(WARP_WIDTH))
        self.assertEqual(state.regs[3], expected_v3)

    def test_guarded_memory_skips_inactive_lane_validation(self) -> None:
        state = execute_spec(
            [
                SpecInstruction("lid", rd=0),
                SpecInstruction("movi", rd=2, imm=0),
                SpecInstruction("setp", rd=0, ra=0, rb=2, condition=0),
                SpecInstruction("setp", rd=1, ra=0, rb=2, condition=4),
                SpecInstruction("lid", rd=1),
                SpecInstruction("addi", rd=1, ra=1, imm=1, guard=1),
                SpecInstruction("movi", rd=4, imm=0x55),
                SpecInstruction("stg", rd=4, ra=1, guard=0),
                SpecInstruction("ldg", rd=5, ra=1, guard=0),
            ],
            memory_size=64,
            initial_memory=[0] * 16,
        )
        self.assertEqual(state.memory[0], 0x55)
        self.assertEqual(state.memory[1], 0)
        self.assertEqual(
            state.regs[5], (0x55,) + (0,) * (WARP_WIDTH - 1)
        )

    def test_memory_address_validation_rejects_bad_accesses(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            execute_spec(
                [
                    SpecInstruction("lid", rd=0),
                    SpecInstruction("addi", rd=0, ra=0, imm=1),
                    SpecInstruction("movi", rd=1, imm=1),
                    SpecInstruction("stg", rd=1, ra=0),
                ],
                memory_size=64,
            )
        self.assertIn("misaligned global", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            execute_spec(
                [
                    SpecInstruction("movi", rd=0, imm=64),
                    SpecInstruction("movi", rd=1, imm=1),
                    SpecInstruction("ldg", rd=2, ra=0),
                ],
                memory_size=64,
            )
        self.assertIn("out of range", str(ctx.exception))

    def test_colliding_store_writes_lanes_in_order(self) -> None:
        state = execute_spec(
            [
                SpecInstruction("movi", rd=0, imm=0),
                SpecInstruction("lid", rd=1),
                SpecInstruction("stg", rd=1, ra=0),
            ],
            memory_size=64,
        )
        self.assertEqual(state.memory[0], WARP_WIDTH - 1)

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
        self.assertTrue(set(MEMORY_MNEMONICS) <= mnemonics)
        self.assertTrue(any(guard is not None for guard in guards))
        for case in cases:
            self.assertTrue(case.source.endswith("halt\n"))

    def test_generated_cases_seed_initial_data_memory(self) -> None:
        case = generate_case(7)
        self.assertEqual(len(case.initial_memory), WARP_WIDTH)
        self.assertEqual(len(case.initial_shared), WARP_WIDTH)
        self.assertEqual(case.initial_memory[0][0], GLOBAL_DATA_BASE)
        self.assertEqual(case.initial_shared[0][0], SHARED_DATA_BASE)
        for address, value in case.initial_memory + case.initial_shared:
            self.assertEqual(address % 4, 0)
            self.assertTrue(0 <= value <= MAX_U32)

    def test_invalid_instruction_count_bounds(self) -> None:
        with self.assertRaises(ValueError):
            generate_case(0, min_instructions=0)
        with self.assertRaises(ValueError):
            generate_case(0, min_instructions=5, max_instructions=4)


class RandomizedCaseTests(unittest.TestCase):
    def test_random_cases_match_emulator(self) -> None:
        cases = run_random_tests(50, seed=2026)
        self.assertEqual(len(cases), 50)
        memory_cases = [
            case
            for case in cases
            if any(
                instruction.mnemonic in MEMORY_MNEMONICS
                for instruction in case.instructions
            )
        ]
        self.assertTrue(memory_cases)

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

    def test_mismatch_reports_memory_difference(self) -> None:
        case = RandomCase(
            seed=11,
            instructions=(
                SpecInstruction("movi", rd=0, imm=2),
                SpecInstruction("movi", rd=1, imm=0),
                SpecInstruction("stg", rd=0, ra=1),
                SpecInstruction("movi", rd=0, imm=7),
            ),
            source=(
                "movi v0, 1\n"
                "movi v1, 0\n"
                "stg v0, v1\n"
                "movi v0, 7\n"
                "halt\n"
            ),
        )
        with self.assertRaises(RandomTestFailure) as ctx:
            check_case(case)
        message = str(ctx.exception)
        self.assertIn("mem[0x0000]: emulator=1, oracle=2", message)

    def test_fuzz_cli_reports_success(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["fuzz", "--cases", "5", "--seed", "9"])
        self.assertEqual(code, 0)
        self.assertIn("passed 5 randomized instruction cases", output.getvalue())


if __name__ == "__main__":
    unittest.main()
