"""Terminal and HTML viewers for Warpforge execution traces."""

from __future__ import annotations

import argparse
import html
import json
import re
import string
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MAX_U32 = 0xFFFFFFFF
NUM_VECTOR_REGISTERS = 16
NUM_PREDICATE_REGISTERS = 4
MAX_LANE_MASK = 0xFFFF

_TRACE_LINE_RE = re.compile(r"^(?P<pc>[0-9a-fA-F]{4,})\s+(?P<body>.+)$")
_REGISTER_RE = re.compile(r"v(?P<register>\d+)=\[(?P<values>[^\]]*)\]")
_MEMORY_RE = re.compile(r"mem\[0x(?P<address>[0-9a-fA-F]+)\]=(?P<value>\d+)")
_SHARED_MEMORY_RE = re.compile(
    r"smem\[0x(?P<address>[0-9a-fA-F]+)\]=(?P<value>\d+)"
)
_PREDICATE_RE = re.compile(
    r"p(?P<predicate>\d+)=0x(?P<mask>[0-9a-fA-F]+)"
)
_ACTIVE_MASK_RE = re.compile(r"active=0x(?P<mask>[0-9a-fA-F]+)")
_FOOTER_RE = re.compile(
    r"^(?:halted after \d+ steps|memory 0x[0-9a-fA-F]+: \[[^\]]*\])$"
)


class TraceParseError(ValueError):
    """Raised when trace text cannot be parsed."""


@dataclass(frozen=True)
class TraceStep:
    """One parsed line of a Warpforge execution trace."""

    pc: int
    instruction: str
    register: int | None = None
    values: tuple[int, ...] | None = None
    memory_writes: tuple[tuple[int, int], ...] = ()
    shared_writes: tuple[tuple[int, int], ...] = ()
    predicate_writes: tuple[tuple[int, int], ...] = ()
    active_mask: int | None = None


@dataclass(frozen=True)
class TraceSummary:
    """Aggregate facts about a parsed trace."""

    steps: int
    unique_pcs: int
    registers_written: tuple[int, ...]
    memory_writes: int
    min_address: int | None
    max_address: int | None
    lane_count: int
    shared_writes: int = 0
    shared_min_address: int | None = None
    shared_max_address: int | None = None


def _parse_int(text: str, what: str, lineno: int) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise TraceParseError(f"line {lineno}: invalid {what} {text!r}") from exc
    if not 0 <= value <= MAX_U32:
        raise TraceParseError(f"line {lineno}: {what} out of 32-bit range: {value}")
    return value


def _parse_lanes(text: str, lineno: int) -> tuple[int, ...]:
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(part == "" for part in parts):
        raise TraceParseError(f"line {lineno}: malformed lane list")
    return tuple(_parse_int(part, "lane value", lineno) for part in parts)


def parse_trace(text: str) -> list[TraceStep]:
    """Parse emulator trace text into a list of steps.

    Blank lines and the emulator's trailing ``memory``/``halted`` lines are
    ignored. Any other line that is not a trace line raises TraceParseError.
    """
    steps: list[TraceStep] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or _FOOTER_RE.match(line):
            continue
        match = _TRACE_LINE_RE.match(line)
        if match is None:
            raise TraceParseError(f"line {lineno}: not a trace line: {line!r}")
        pc = int(match.group("pc"), 16)
        body = match.group("body").strip()

        extra_starts = []
        for pattern in (
            _REGISTER_RE,
            _MEMORY_RE,
            _SHARED_MEMORY_RE,
            _PREDICATE_RE,
            _ACTIVE_MASK_RE,
        ):
            found = pattern.search(body)
            if found is not None:
                extra_starts.append(found.start())
        if extra_starts:
            split = min(extra_starts)
            instruction = body[:split].strip()
            extras = body[split:].strip()
        else:
            instruction = body
            extras = ""
        if not instruction:
            raise TraceParseError(f"line {lineno}: missing instruction text")

        register: int | None = None
        values: tuple[int, ...] | None = None
        memory_writes: list[tuple[int, int]] = []
        shared_writes: list[tuple[int, int]] = []
        predicate_writes: list[tuple[int, int]] = []
        active_mask: int | None = None
        position = 0
        while position < len(extras):
            if extras[position].isspace():
                position += 1
                continue
            reg_match = _REGISTER_RE.match(extras, position)
            mem_match = _MEMORY_RE.match(extras, position)
            shared_match = _SHARED_MEMORY_RE.match(extras, position)
            pred_match = _PREDICATE_RE.match(extras, position)
            active_match = _ACTIVE_MASK_RE.match(extras, position)
            if reg_match is not None:
                if register is not None:
                    raise TraceParseError(
                        f"line {lineno}: multiple register effects on one line"
                    )
                register = int(reg_match.group("register"))
                if register >= NUM_VECTOR_REGISTERS:
                    raise TraceParseError(
                        f"line {lineno}: register index out of range: v{register}"
                    )
                values = _parse_lanes(reg_match.group("values"), lineno)
                position = reg_match.end()
            elif mem_match is not None:
                address = int(mem_match.group("address"), 16)
                value = _parse_int(mem_match.group("value"), "memory value", lineno)
                memory_writes.append((address, value))
                position = mem_match.end()
            elif shared_match is not None:
                address = int(shared_match.group("address"), 16)
                value = _parse_int(
                    shared_match.group("value"), "shared memory value", lineno
                )
                shared_writes.append((address, value))
                position = shared_match.end()
            elif pred_match is not None:
                predicate = int(pred_match.group("predicate"))
                if predicate >= NUM_PREDICATE_REGISTERS:
                    raise TraceParseError(
                        f"line {lineno}: predicate index out of range: p{predicate}"
                    )
                mask = int(pred_match.group("mask"), 16)
                if mask > MAX_LANE_MASK:
                    raise TraceParseError(
                        f"line {lineno}: lane mask out of range: 0x{mask:x}"
                    )
                predicate_writes.append((predicate, mask))
                position = pred_match.end()
            elif active_match is not None:
                if active_mask is not None:
                    raise TraceParseError(
                        f"line {lineno}: multiple active masks on one line"
                    )
                active_mask = int(active_match.group("mask"), 16)
                if active_mask > MAX_LANE_MASK:
                    raise TraceParseError(
                        f"line {lineno}: lane mask out of range: 0x{active_mask:x}"
                    )
                position = active_match.end()
            else:
                token = extras[position:].split(maxsplit=1)[0]
                raise TraceParseError(
                    f"line {lineno}: unexpected text in trace effects: {token!r}"
                )

        steps.append(
            TraceStep(
                pc=pc,
                instruction=instruction,
                register=register,
                values=values,
                memory_writes=tuple(memory_writes),
                shared_writes=tuple(shared_writes),
                predicate_writes=tuple(predicate_writes),
                active_mask=active_mask,
            )
        )
    return steps


def summarize(steps: Sequence[TraceStep]) -> TraceSummary:
    """Compute aggregate facts about a trace."""
    registers = sorted({step.register for step in steps if step.register is not None})
    writes = [write for step in steps for write in step.memory_writes]
    addresses = [address for address, _ in writes]
    shared_writes = [write for step in steps for write in step.shared_writes]
    shared_addresses = [address for address, _ in shared_writes]
    lane_count = max(
        (len(step.values) for step in steps if step.values is not None),
        default=0,
    )
    return TraceSummary(
        steps=len(steps),
        unique_pcs=len({step.pc for step in steps}),
        registers_written=tuple(registers),
        memory_writes=len(writes),
        min_address=min(addresses) if addresses else None,
        max_address=max(addresses) if addresses else None,
        lane_count=lane_count,
        shared_writes=len(shared_writes),
        shared_min_address=min(shared_addresses) if shared_addresses else None,
        shared_max_address=max(shared_addresses) if shared_addresses else None,
    )


def render_summary(steps: Sequence[TraceStep]) -> str:
    """Render a short human-readable summary of a trace."""
    summary = summarize(steps)
    lines = [f"{summary.steps} steps, {summary.unique_pcs} unique PCs"]
    if summary.lane_count:
        lines.append(f"lanes per vector: {summary.lane_count}")
    if summary.registers_written:
        registers = ", ".join(f"v{reg}" for reg in summary.registers_written)
        lines.append(f"registers written: {registers}")
    else:
        lines.append("registers written: none")
    if summary.memory_writes and summary.min_address is not None:
        assert summary.max_address is not None
        lines.append(
            f"memory writes: {summary.memory_writes} words in "
            f"0x{summary.min_address:04x}..0x{summary.max_address:04x}"
        )
    else:
        lines.append("memory writes: none")
    if summary.shared_writes and summary.shared_min_address is not None:
        assert summary.shared_max_address is not None
        lines.append(
            f"shared memory writes: {summary.shared_writes} words in "
            f"0x{summary.shared_min_address:04x}..0x{summary.shared_max_address:04x}"
        )
    return "\n".join(lines)


def _format_effects(step: TraceStep) -> str:
    parts: list[str] = []
    for predicate, mask in step.predicate_writes:
        parts.append(f"p{predicate}=0x{mask:04x}")
    if step.active_mask is not None:
        parts.append(f"active=0x{step.active_mask:04x}")
    if step.register is not None and step.values is not None:
        values = ", ".join(str(value) for value in step.values)
        parts.append(f"v{step.register}=[{values}]")
    if step.memory_writes:
        parts.extend(
            f"mem[0x{address:04x}]={value}" for address, value in step.memory_writes
        )
    if step.shared_writes:
        parts.extend(
            f"smem[0x{address:04x}]={value}" for address, value in step.shared_writes
        )
    return " ".join(parts)


def render_terminal(steps: Sequence[TraceStep]) -> str:
    """Render a trace as a summary plus an aligned text table."""
    if not steps:
        return ""
    index_width = len(str(len(steps)))
    pc_width = max(4, max(len(f"{step.pc:04x}") for step in steps))
    instr_width = max(len(step.instruction) for step in steps)
    lines = [render_summary(steps), ""]
    header = (
        f"{'step':>{index_width}}  {'pc':<{pc_width}}  "
        f"{'instruction':<{instr_width}}  effects"
    )
    lines.append(header.rstrip())
    for index, step in enumerate(steps, start=1):
        pc_text = f"{step.pc:0{pc_width}x}"
        effects = _format_effects(step)
        row = (
            f"{index:>{index_width}}  {pc_text:<{pc_width}}  "
            f"{step.instruction:<{instr_width}}  {effects}"
        )
        lines.append(row.rstrip())
    return "\n".join(lines) + "\n"


def _steps_payload(steps: Sequence[TraceStep]) -> str:
    """Serialize trace steps as HTML-safe JSON for the viewer script."""
    summary = summarize(steps)
    payload = {
        "steps": [
            {
                "pc": f"{step.pc:04x}",
                "instruction": step.instruction,
                "register": step.register,
                "values": list(step.values) if step.values is not None else None,
                "memoryWrites": [list(write) for write in step.memory_writes],
                "sharedWrites": [list(write) for write in step.shared_writes],
                "predicateWrites": [
                    list(write) for write in step.predicate_writes
                ],
                "activeMask": step.active_mask,
            }
            for step in steps
        ],
        "laneCount": summary.lane_count,
        "registerCount": max(
            NUM_VECTOR_REGISTERS,
            max(summary.registers_written, default=-1) + 1,
        ),
    }
    return (
        json.dumps(payload, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _render_trace_rows(steps: Sequence[TraceStep]) -> str:
    rows = []
    for index, step in enumerate(steps):
        rows.append(
            f'<tr data-step="{index}">'
            f"<td>{index + 1}</td>"
            f'<td class="pc">0x{step.pc:04x}</td>'
            f"<td>{html.escape(step.instruction)}</td>"
            f"<td>{html.escape(_format_effects(step))}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def render_html(steps: Sequence[TraceStep], *, title: str = "Warpforge trace") -> str:
    """Render a trace as a self-contained interactive HTML page."""
    if not steps:
        raise ValueError("cannot render an empty trace")
    template = string.Template(_HTML_TEMPLATE)
    return template.substitute(
        title=html.escape(title),
        summary=html.escape(render_summary(steps)),
        rows=_render_trace_rows(steps),
        data=_steps_payload(steps),
        max_index=str(len(steps) - 1),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m warpforge.traceview",
        description="View Warpforge execution traces as a table or HTML page.",
    )
    parser.add_argument("trace", help="trace text file, or - to read stdin")
    parser.add_argument("--summary", action="store_true", help="print only the summary")
    parser.add_argument(
        "--html", metavar="PATH", help="write a self-contained HTML viewer"
    )
    parser.add_argument("--title", default="Warpforge trace", help="HTML page title")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.trace == "-":
            text = sys.stdin.read()
        else:
            text = Path(args.trace).read_text(encoding="utf-8")
        steps = parse_trace(text)
        if not steps:
            raise TraceParseError("no trace steps found")
        if args.html:
            output = Path(args.html)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(render_html(steps, title=args.title), encoding="utf-8")
            print(f"wrote HTML trace viewer to {output} ({len(steps)} steps)")
        if args.summary:
            print(render_summary(steps))
        elif not args.html:
            print(render_terminal(steps), end="")
    except (OSError, TraceParseError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<style>
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0; padding: 1.25rem; font-family: system-ui, sans-serif; line-height: 1.45; }
h1 { font-size: 1.35rem; margin: 0 0 0.5rem; }
h2 { font-size: 1.05rem; margin: 1.25rem 0 0.5rem; }
pre.summary { margin: 0 0 1rem; padding: 0.6rem 0.75rem; border-radius: 6px; background: rgba(127, 127, 127, 0.12); overflow-x: auto; }
.controls { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; margin-bottom: 0.75rem; }
button { padding: 0.35rem 0.7rem; border-radius: 6px; border: 1px solid rgba(127, 127, 127, 0.5); background: transparent; cursor: pointer; }
button:hover { background: rgba(127, 127, 127, 0.15); }
#current-step { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; margin-bottom: 0.75rem; white-space: pre-wrap; }
table { border-collapse: collapse; width: 100%; margin-bottom: 1rem; }
th, td { border: 1px solid rgba(127, 127, 127, 0.35); padding: 0.25rem 0.45rem; text-align: left; }
td.pc { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
#registers td { text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
#registers tr.dest th { background: rgba(64, 140, 255, 0.18); }
#registers td.changed { background: rgba(255, 190, 60, 0.35); font-weight: 600; }
#registers th { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
#trace-table tbody tr { cursor: pointer; }
#trace-table tbody tr:hover { background: rgba(127, 127, 127, 0.12); }
#trace-table tbody tr.current { background: rgba(64, 140, 255, 0.18); }
#trace-table td { vertical-align: top; }
</style>
</head>
<body>
<h1>$title</h1>
<pre class="summary">$summary</pre>
<div class="controls">
  <button type="button" id="prev">Previous</button>
  <button type="button" id="next">Next</button>
  <input type="range" id="slider" min="0" max="$max_index" value="0">
  <span id="step-label"></span>
</div>
<div id="current-step"></div>
<h2>Register file</h2>
<table id="registers"></table>
<h2>Memory writes</h2>
<ul id="memory-writes"></ul>
<h2>Trace</h2>
<table id="trace-table">
<thead><tr><th>step</th><th>pc</th><th>instruction</th><th>effects</th></tr></thead>
<tbody>
$rows
</tbody>
</table>
<script type="application/json" id="trace-data">$data</script>
<script>
(function () {
  "use strict";
  var payload = JSON.parse(document.getElementById("trace-data").textContent);
  var steps = payload.steps;
  var laneCount = payload.laneCount;
  var registerCount = payload.registerCount;
  var current = 0;
  var prevButton = document.getElementById("prev");
  var nextButton = document.getElementById("next");
  var slider = document.getElementById("slider");
  var stepLabel = document.getElementById("step-label");
  var currentStep = document.getElementById("current-step");
  var registers = document.getElementById("registers");
  var memoryList = document.getElementById("memory-writes");
  var traceRows = document.querySelectorAll("#trace-table tbody tr");

  function emptyRegs() {
    var regs = [];
    for (var r = 0; r < registerCount; r++) {
      var lanes = [];
      for (var lane = 0; lane < laneCount; lane++) {
        lanes.push(0);
      }
      regs.push(lanes);
    }
    return regs;
  }

  function stateAt(index) {
    var regs = emptyRegs();
    var memory = {};
    var shared = {};
    for (var i = 0; i <= index; i++) {
      var step = steps[i];
      if (step.register !== null && step.values !== null) {
        regs[step.register] = step.values.slice();
      }
      for (var j = 0; j < step.memoryWrites.length; j++) {
        memory[step.memoryWrites[j][0]] = step.memoryWrites[j][1];
      }
      for (var j = 0; j < step.sharedWrites.length; j++) {
        shared[step.sharedWrites[j][0]] = step.sharedWrites[j][1];
      }
    }
    return { regs: regs, memory: memory, shared: shared };
  }

  function hexAddress(address) {
    return "0x" + address.toString(16).padStart(4, "0");
  }

  function formatEffects(step) {
    var parts = [];
    for (var i = 0; i < step.predicateWrites.length; i++) {
      var mask = step.predicateWrites[i][1].toString(16).padStart(4, "0");
      parts.push("p" + step.predicateWrites[i][0] + "=0x" + mask);
    }
    if (step.activeMask !== null) {
      parts.push("active=0x" + step.activeMask.toString(16).padStart(4, "0"));
    }
    if (step.register !== null && step.values !== null) {
      parts.push("v" + step.register + "=[" + step.values.join(", ") + "]");
    }
    for (var i = 0; i < step.memoryWrites.length; i++) {
      parts.push("mem[" + hexAddress(step.memoryWrites[i][0]) + "]=" + step.memoryWrites[i][1]);
    }
    for (var i = 0; i < step.sharedWrites.length; i++) {
      parts.push("smem[" + hexAddress(step.sharedWrites[i][0]) + "]=" + step.sharedWrites[i][1]);
    }
    return parts.join(" ");
  }

  function render() {
    var step = steps[current];
    var before = current > 0 ? stateAt(current - 1) : { regs: emptyRegs(), memory: {}, shared: {} };
    var after = stateAt(current);

    stepLabel.textContent = "step " + (current + 1) + " / " + steps.length;
    slider.value = String(current);
    prevButton.disabled = current === 0;
    nextButton.disabled = current === steps.length - 1;

    var line = "pc 0x" + step.pc + "  " + step.instruction;
    var effects = formatEffects(step);
    if (effects) {
      line += "  " + effects;
    }
    currentStep.textContent = line;

    if (laneCount > 0) {
      var html = "<thead><tr><th>register</th>";
      for (var lane = 0; lane < laneCount; lane++) {
        html += "<th>L" + lane + "</th>";
      }
      html += "</tr></thead><tbody>";
      for (var r = 0; r < registerCount; r++) {
        html += "<tr" + (step.register === r ? ' class="dest"' : "") + "><th>v" + r + "</th>";
        for (var lane = 0; lane < laneCount; lane++) {
          var value = after.regs[r][lane];
          var changed = value !== before.regs[r][lane];
          html += "<td" + (changed ? ' class="changed"' : "") + ">" + value + "</td>";
        }
        html += "</tr>";
      }
      html += "</tbody>";
      registers.innerHTML = html;
    }

    memoryList.textContent = "";
    if (step.memoryWrites.length === 0 && step.sharedWrites.length === 0) {
      var none = document.createElement("li");
      none.textContent = "none";
      memoryList.appendChild(none);
    } else {
      for (var i = 0; i < step.memoryWrites.length; i++) {
        var item = document.createElement("li");
        var write = step.memoryWrites[i];
        item.textContent = "mem[" + hexAddress(write[0]) + "] = " + write[1];
        memoryList.appendChild(item);
      }
      for (var i = 0; i < step.sharedWrites.length; i++) {
        var item = document.createElement("li");
        var write = step.sharedWrites[i];
        item.textContent = "smem[" + hexAddress(write[0]) + "] = " + write[1];
        memoryList.appendChild(item);
      }
    }

    for (var rowIndex = 0; rowIndex < traceRows.length; rowIndex++) {
      var row = traceRows[rowIndex];
      if (rowIndex === current) {
        row.classList.add("current");
      } else {
        row.classList.remove("current");
      }
    }
  }

  function go(index) {
    current = Math.max(0, Math.min(steps.length - 1, index));
    render();
  }

  prevButton.addEventListener("click", function () { go(current - 1); });
  nextButton.addEventListener("click", function () { go(current + 1); });
  slider.addEventListener("input", function () { go(Number(slider.value)); });
  for (var rowIndex = 0; rowIndex < traceRows.length; rowIndex++) {
    traceRows[rowIndex].addEventListener("click", function (event) {
      go(Number(event.currentTarget.getAttribute("data-step")));
    });
  }
  document.addEventListener("keydown", function (event) {
    if (event.key === "ArrowLeft") {
      go(current - 1);
    } else if (event.key === "ArrowRight") {
      go(current + 1);
    }
  });
  render();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
