import unittest
from pathlib import Path

from warpforge.assembler import assemble
from warpforge.disassembler import disassemble
from warpforge.emulator import Emulator
from warpforge.objectfile import decode_object, encode_object

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "vector_add.wfasm"


class VectorAddExampleTests(unittest.TestCase):
    def test_vector_add_example_end_to_end(self) -> None:
        words = assemble(EXAMPLE.read_text(encoding="utf-8"))

        self.assertEqual(decode_object(encode_object(words)), words)
        self.assertEqual(assemble(disassemble(words)), words)

        emulator = Emulator()
        emulator.load_object(encode_object(words))
        records = emulator.run(trace=True)

        self.assertTrue(emulator.halted)
        self.assertEqual(emulator.steps, 10)
        self.assertEqual(len(records), 10)
        expected = [101 * (lane + 1) for lane in range(16)]
        self.assertEqual(expected[:3], [101, 202, 303])
        self.assertEqual(expected[-1], 1616)
        self.assertEqual(emulator.read_words(0x300, 16), expected)
        self.assertEqual(records[0].text, "lid v0")
        self.assertEqual(records[-1].text, "halt")


if __name__ == "__main__":
    unittest.main()
