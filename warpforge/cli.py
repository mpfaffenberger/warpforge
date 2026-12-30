"""Command-line interface for the Warpforge reference tools."""

from __future__ import annotations

import argparse
from pathlib import Path

from .assembler import assemble
from .disassembler import disassemble
from .emulator import EmulationError, Emulator
from .isa import OBJECT_MAGIC
from .objectfile import decode_object, encode_object
from .randomtest import RandomTestFailure, run_random_tests


def _load_program(path: Path) -> list[int]:
    data = path.read_bytes()
    if data.startswith(OBJECT_MAGIC):
        return decode_object(data)
    return assemble(data.decode("utf-8"))


def _cmd_assemble(args: argparse.Namespace) -> int:
    source = Path(args.input).read_text(encoding="utf-8")
    words = assemble(source)
    data = encode_object(words)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print(f"wrote {len(words)} words ({len(data)} bytes) to {output}")
    return 0


def _cmd_disassemble(args: argparse.Namespace) -> int:
    data = Path(args.input).read_bytes()
    words = decode_object(data)
    print(disassemble(words, show_addresses=not args.no_addresses), end="")
    return 0


def _parse_dump(spec: str) -> tuple[int, int]:
    if ":" not in spec:
        raise ValueError(f"invalid --dump spec {spec!r} (expected ADDRESS:COUNT)")
    address_text, count_text = spec.split(":", 1)
    address = int(address_text, 0)
    count = int(count_text, 0)
    if address < 0 or count < 0:
        raise ValueError(f"invalid --dump spec {spec!r}")
    return address, count


def _cmd_run(args: argparse.Namespace) -> int:
    words = _load_program(Path(args.input))
    emulator = Emulator(
        memory_size=args.memory_size, shared_size=args.shared_size
    )
    emulator.load_words(words)
    records = emulator.run(max_steps=args.max_steps, trace=args.trace)
    if args.trace:
        for record in records:
            print(record.format_line())
    for spec in args.dump or []:
        address, count = _parse_dump(spec)
        values = emulator.read_words(address, count)
        values_text = ", ".join(str(value) for value in values)
        print(f"memory 0x{address:04x}: [{values_text}]")
    for spec in args.dump_shared or []:
        address, count = _parse_dump(spec)
        values = emulator.read_shared_words(address, count)
        values_text = ", ".join(str(value) for value in values)
        print(f"shared 0x{address:04x}: [{values_text}]")
    print(f"halted after {emulator.steps} steps")
    return 0


def _cmd_fuzz(args: argparse.Namespace) -> int:
    if args.cases <= 0:
        raise ValueError("--cases must be positive")
    cases = run_random_tests(args.cases, args.seed)
    print(
        f"passed {len(cases)} randomized instruction cases "
        f"(base seed {args.seed})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warpforge",
        description="Warpforge reference assembler and emulator.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    assemble_parser = subparsers.add_parser(
        "assemble", help="assemble .wfasm source into a WFO1 object"
    )
    assemble_parser.add_argument("input", help="assembly source file")
    assemble_parser.add_argument(
        "-o", "--output", required=True, help="output object file"
    )
    assemble_parser.set_defaults(func=_cmd_assemble)

    disassemble_parser = subparsers.add_parser(
        "disassemble", help="disassemble a WFO1 object file"
    )
    disassemble_parser.add_argument("input", help="object file")
    disassemble_parser.add_argument(
        "--no-addresses",
        action="store_true",
        help="omit address prefixes",
    )
    disassemble_parser.set_defaults(func=_cmd_disassemble)

    run_parser = subparsers.add_parser(
        "run",
        help="run a .wfasm or WFO1 program in the reference emulator",
    )
    run_parser.add_argument("input", help="assembly source or object file")
    run_parser.add_argument(
        "--trace",
        action="store_true",
        help="print one trace line per executed instruction",
    )
    run_parser.add_argument(
        "--dump",
        action="append",
        metavar="ADDR:COUNT",
        help="dump COUNT words starting at byte address ADDR after halt (repeatable)",
    )
    run_parser.add_argument(
        "--max-steps",
        type=int,
        default=10_000,
        help="instruction budget before trapping (default: 10000)",
    )
    run_parser.add_argument(
        "--dump-shared",
        action="append",
        metavar="ADDR:COUNT",
        help="dump COUNT shared words starting at byte offset ADDR after halt (repeatable)",
    )
    run_parser.add_argument(
        "--memory-size",
        type=int,
        default=0x10000,
        help="data memory size in bytes (default: 65536)",
    )
    run_parser.add_argument(
        "--shared-size",
        type=int,
        default=0x1000,
        help="shared memory size in bytes (default: 4096)",
    )
    run_parser.set_defaults(func=_cmd_run)

    fuzz_parser = subparsers.add_parser(
        "fuzz",
        help="run seeded randomized instruction tests against the spec oracle",
    )
    fuzz_parser.add_argument(
        "--cases",
        type=int,
        default=50,
        help="number of random programs to check (default: 50)",
    )
    fuzz_parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="base random seed; case N uses seed + N (default: 1)",
    )
    fuzz_parser.set_defaults(func=_cmd_fuzz)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (EmulationError, RandomTestFailure, OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
