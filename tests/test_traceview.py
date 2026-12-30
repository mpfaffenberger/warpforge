import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from warpforge.traceview import (
    TraceParseError,
    main,
    parse_trace,
    render_html,
    render_summary,
    render_terminal,
    summarize,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "vector_add.trace"

SAMPLE = """\
0000  lid v0                   v0=[0, 1, 2, 3]
0004  add v1, v0, v0           v1=[0, 2, 4, 6]
0008  stg v1, v0               mem[0x0100]=0 mem[0x0104]=2
000c  halt
halted after 4 steps
"""


class ParseTraceTests(unittest.TestCase):
    def test_parse_vector_add_fixture(self) -> None:
        steps = parse_trace(FIXTURE.read_text(encoding="utf-8"))

        self.assertEqual(len(steps), 10)
        first = steps[0]
        self.assertEqual(first.pc, 0)
        self.assertEqual(first.instruction, "lid v0")
        self.assertEqual(first.register, 0)
        self.assertEqual(first.values, tuple(range(16)))
        self.assertEqual(first.memory_writes, ())

        store = steps[8]
        self.assertEqual(store.pc, 0x20)
        self.assertEqual(store.instruction, "stg v5, v6")
        self.assertIsNone(store.register)
        self.assertIsNone(store.values)
        self.assertEqual(len(store.memory_writes), 16)
        self.assertEqual(store.memory_writes[0], (0x300, 101))
        self.assertEqual(store.memory_writes[-1], (0x33C, 1616))

        halt = steps[9]
        self.assertEqual(halt.pc, 0x24)
        self.assertEqual(halt.instruction, "halt")
        self.assertEqual(halt.memory_writes, ())

    def test_parse_ignores_blank_lines_and_footer(self) -> None:
        steps = parse_trace(SAMPLE)
        self.assertEqual(len(steps), 4)
        self.assertEqual(steps[0].values, (0, 1, 2, 3))
        self.assertEqual(steps[2].memory_writes, ((0x100, 0), (0x104, 2)))

    def test_parse_empty_text(self) -> None:
        self.assertEqual(parse_trace("\n\n"), [])

    def test_parse_rejects_malformed_lines(self) -> None:
        with self.assertRaisesRegex(TraceParseError, "line 1"):
            parse_trace("not a trace line\n")

    def test_parse_rejects_bad_lane_value(self) -> None:
        with self.assertRaisesRegex(TraceParseError, "line 1"):
            parse_trace("0000  movi v1, 1  v1=[1, nope]\n")

    def test_parse_rejects_register_out_of_range(self) -> None:
        with self.assertRaisesRegex(TraceParseError, "register index out of range"):
            parse_trace("0000  lid v16  v16=[1, 2]\n")

    def test_parse_rejects_trailing_garbage(self) -> None:
        with self.assertRaisesRegex(TraceParseError, "unexpected text"):
            parse_trace("0000  lid v0  v0=[1, 2] garbage\n")

    def test_parse_rejects_multiple_register_effects(self) -> None:
        with self.assertRaisesRegex(TraceParseError, "multiple register effects"):
            parse_trace("0000  lid v0  v0=[1, 2] v1=[3, 4]\n")


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.steps = parse_trace(FIXTURE.read_text(encoding="utf-8"))

    def test_summarize(self) -> None:
        summary = summarize(self.steps)
        self.assertEqual(summary.steps, 10)
        self.assertEqual(summary.unique_pcs, 10)
        self.assertEqual(summary.registers_written, (0, 1, 2, 3, 4, 5, 6))
        self.assertEqual(summary.memory_writes, 16)
        self.assertEqual(summary.min_address, 0x300)
        self.assertEqual(summary.max_address, 0x33C)
        self.assertEqual(summary.lane_count, 16)

    def test_render_summary(self) -> None:
        text = render_summary(self.steps)
        self.assertIn("10 steps, 10 unique PCs", text)
        self.assertIn("lanes per vector: 16", text)
        self.assertIn("registers written: v0, v1, v2, v3, v4, v5, v6", text)
        self.assertIn("memory writes: 16 words in 0x0300..0x033c", text)

    def test_render_terminal(self) -> None:
        text = render_terminal(self.steps)
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("10 steps, 10 unique PCs"))
        header = next(line for line in lines if "instruction" in line)
        self.assertIn("step", header)
        self.assertIn("effects", header)
        self.assertIn("lid v0", text)
        self.assertIn("v5=[101, 202, 303", text)
        self.assertIn("mem[0x0300]=101", text)
        self.assertTrue(lines[-1].rstrip().endswith("halt"))
        self.assertTrue(text.endswith("\n"))

    def test_render_empty_terminal(self) -> None:
        self.assertEqual(render_terminal([]), "")

    def test_render_html_contains_data_and_controls(self) -> None:
        page = render_html(self.steps, title="Vector <add>")

        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertIn("<title>Vector &lt;add&gt;</title>", page)
        self.assertIn("10 steps, 10 unique PCs", page)
        self.assertIn("stg v5, v6", page)
        self.assertIn('id="trace-data"', page)
        self.assertIn('id="registers"', page)
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)

        match = re.search(
            r'<script type="application/json" id="trace-data">(.*?)</script>',
            page,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        assert match is not None
        payload = json.loads(match.group(1))
        self.assertEqual(len(payload["steps"]), 10)
        self.assertEqual(payload["laneCount"], 16)
        self.assertEqual(payload["registerCount"], 16)
        self.assertEqual(payload["steps"][0]["values"], list(range(16)))
        self.assertEqual(payload["steps"][8]["memoryWrites"][0], [0x300, 101])

    def test_render_html_escapes_instruction_text(self) -> None:
        steps = parse_trace("0000  <img src=x onerror=alert(1)>  v0=[1, 2]\n")
        page = render_html(steps)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", page)
        self.assertNotIn("<img src=x", page)

    def test_render_html_rejects_empty_trace(self) -> None:
        with self.assertRaises(ValueError):
            render_html([])


class CliTests(unittest.TestCase):
    def test_cli_terminal_html_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "sample.trace"
            trace_path.write_text(SAMPLE, encoding="utf-8")
            html_path = Path(tmp) / "viewer.html"

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = main([str(trace_path), "--html", str(html_path), "--summary"])
            self.assertEqual(rc, 0)
            self.assertTrue(html_path.exists())
            self.assertIn("wrote HTML trace viewer", stdout.getvalue())
            self.assertIn("4 steps, 4 unique PCs", stdout.getvalue())
            self.assertIn('id="trace-data"', html_path.read_text(encoding="utf-8"))

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = main([str(trace_path)])
            self.assertEqual(rc, 0)
            self.assertIn("lid v0", stdout.getvalue())
            self.assertIn("mem[0x0100]=0", stdout.getvalue())

    def test_cli_reads_stdin(self) -> None:
        stdout = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(SAMPLE)), redirect_stdout(stdout):
            rc = main(["-", "--summary"])
        self.assertEqual(rc, 0)
        self.assertIn("4 steps, 4 unique PCs", stdout.getvalue())

    def test_cli_empty_trace_fails(self) -> None:
        with (
            mock.patch("sys.stdin", io.StringIO("")),
            redirect_stderr(io.StringIO()) as err,
        ):
            with self.assertRaises(SystemExit) as ctx:
                main(["-"])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("no trace steps found", err.getvalue())

    def test_cli_invalid_line_fails_with_line_number(self) -> None:
        with (
            mock.patch("sys.stdin", io.StringIO("bogus\n")),
            redirect_stderr(io.StringIO()) as err,
        ):
            with self.assertRaises(SystemExit) as ctx:
                main(["-"])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("line 1", err.getvalue())


class SharedTraceTests(unittest.TestCase):
    def test_parse_and_render_shared_writes(self) -> None:
        steps = parse_trace(
            "0000  sts v0, v1               smem[0x0000]=7 smem[0x0004]=8\n"
        )
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].instruction, "sts v0, v1")
        self.assertEqual(steps[0].shared_writes, ((0, 7), (4, 8)))
        summary = summarize(steps)
        self.assertEqual(summary.shared_writes, 2)
        self.assertEqual(summary.shared_min_address, 0)
        self.assertEqual(summary.shared_max_address, 4)
        self.assertIn(
            "shared memory writes: 2 words in 0x0000..0x0004",
            render_summary(steps),
        )
        self.assertIn("smem[0x0000]=7", render_terminal(steps))
        page = render_html(steps)
        self.assertIn("smem[0x0000]=7", page)
        match = re.search(
            r'<script type="application/json" id="trace-data">(.*?)</script>',
            page,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        assert match is not None
        payload = json.loads(match.group(1))
        self.assertEqual(payload["steps"][0]["sharedWrites"], [[0, 7], [4, 8]])


class PredicateEffectTests(unittest.TestCase):
    SAMPLE = (
        "0000  setp p0, v1, v2, gt  p0=0x0f0f\n"
        "0004  guard p0\n"
        "0008  add v3, v1, v2  active=0x0f0f v3=[1, 2]\n"
    )

    def test_parse_predicate_and_active_mask_effects(self) -> None:
        steps = parse_trace(self.SAMPLE)
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps[0].predicate_writes, ((0, 0x0F0F),))
        self.assertIsNone(steps[0].active_mask)
        self.assertEqual(steps[1].predicate_writes, ())
        self.assertEqual(steps[2].active_mask, 0x0F0F)
        self.assertEqual(steps[2].values, (1, 2))

        text = render_terminal(steps)
        self.assertIn("p0=0x0f0f", text)
        self.assertIn("active=0x0f0f", text)

        page = render_html(steps)
        match = re.search(
            r'<script type="application/json" id="trace-data">(.*?)</script>',
            page,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        assert match is not None
        payload = json.loads(match.group(1))
        self.assertEqual(payload["steps"][0]["predicateWrites"], [[0, 0x0F0F]])
        self.assertIsNone(payload["steps"][0]["activeMask"])
        self.assertEqual(payload["steps"][2]["activeMask"], 0x0F0F)

    def test_parse_rejects_bad_predicate_effects(self) -> None:
        with self.assertRaisesRegex(TraceParseError, "predicate index out of range"):
            parse_trace("0000  guard p4  p4=0x0001\n")
        with self.assertRaisesRegex(TraceParseError, "lane mask out of range"):
            parse_trace("0000  guard p0  p0=0x10000\n")
        with self.assertRaisesRegex(TraceParseError, "multiple active masks"):
            parse_trace("0000  add v0, v1, v2  active=0x0001 active=0x0002\n")


if __name__ == "__main__":
    unittest.main()
