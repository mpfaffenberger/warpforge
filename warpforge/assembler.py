"""Assembler for Warpforge assembly text."""

from __future__ import annotations

import re
from collections.abc import Mapping

from .isa import (
    CONDITION_CODES,
    MAX_U32,
    NUM_PREDS,
    NUM_VREGS,
    Opcode,
    encode,
)

_REGISTER_RE = re.compile(r"^[vV]([0-9]+)$")
_PREDICATE_RE = re.compile(r"^[pP]([0-9]+)$")
_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_GUARDABLE_MNEMONICS = {
    "lid",
    "movi",
    "addi",
    "shli",
    "add",
    "mul",
    "ldg",
    "stg",
    "lds",
    "sts",
    "setp",
    "bra",
}


class AssemblyError(ValueError):
    """Raised when assembly source is invalid."""

    def __init__(self, message: str, line_no: int | None = None):
        self.line_no = line_no
        super().__init__(f"line {line_no}: {message}" if line_no else message)


def _strip_comment(line: str) -> str:
    cut = len(line)
    for marker in ("#", ";"):
        index = line.find(marker)
        if index != -1:
            cut = min(cut, index)
    return line[:cut]


def _parse_int(
    token: str, line_no: int, symbols: Mapping[str, int] | None = None
) -> int:
    if symbols and token in symbols:
        return symbols[token]
    try:
        return int(token, 0)
    except ValueError as exc:
        if symbols is not None and _LABEL_RE.match(token):
            raise AssemblyError(f"unknown symbol {token!r}", line_no) from exc
        raise AssemblyError(f"invalid integer {token!r}", line_no) from exc


def _parse_register(token: str, line_no: int) -> int:
    match = _REGISTER_RE.match(token.strip())
    if not match:
        raise AssemblyError(
            f"invalid register {token!r} (expected v0..v{NUM_VREGS - 1})", line_no
        )
    number = int(match.group(1), 10)
    if not 0 <= number < NUM_VREGS:
        raise AssemblyError(
            f"register out of range: {token!r} (expected v0..v{NUM_VREGS - 1})",
            line_no,
        )
    return number


def _parse_predicate(token: str, line_no: int) -> int:
    match = _PREDICATE_RE.match(token.strip())
    if not match:
        raise AssemblyError(
            f"invalid predicate {token!r} (expected p0..p{NUM_PREDS - 1})", line_no
        )
    number = int(match.group(1), 10)
    if not 0 <= number < NUM_PREDS:
        raise AssemblyError(
            f"predicate out of range: {token!r} (expected p0..p{NUM_PREDS - 1})",
            line_no,
        )
    return number


def _require_operands(
    mnemonic: str, operands: list[str], expected: int, line_no: int
) -> None:
    if len(operands) != expected:
        raise AssemblyError(
            f"{mnemonic} expects {expected} operand(s), got {len(operands)}", line_no
        )


def _parse_signed_imm(
    token: str, line_no: int, symbols: Mapping[str, int] | None = None
) -> int:
    value = _parse_int(token, line_no, symbols)
    if not -2048 <= value <= 2047:
        raise AssemblyError(f"immediate out of 12-bit signed range: {value}", line_no)
    return value


def _assemble_line(
    tokens: list[str],
    line_no: int,
    words: list[int],
    patches: list[tuple[int, str, int, int]],
    symbols: Mapping[str, int] | None = None,
) -> None:
    if tokens[0].startswith("@"):
        predicate = _parse_predicate(tokens[0][1:], line_no)
        if len(tokens) < 2:
            raise AssemblyError(f"{tokens[0]} expects an instruction", line_no)
        target = tokens[1].lower()
        if target not in _GUARDABLE_MNEMONICS:
            raise AssemblyError(
                f"cannot predicate {tokens[1]!r} with {tokens[0]}", line_no
            )
        words.append(encode(Opcode.GUARD, rd=predicate))
        _assemble_line(tokens[1:], line_no, words, patches, symbols)
        return

    mnemonic = tokens[0].lower()
    operands = tokens[1:]

    if mnemonic == ".org":
        _require_operands(mnemonic, operands, 1, line_no)
        address = _parse_int(operands[0], line_no, symbols)
        if address < 0 or address % 4 != 0:
            raise AssemblyError(
                ".org address must be a non-negative multiple of 4, "
                f"got {operands[0]!r}",
                line_no,
            )
        target_words = address // 4
        if target_words < len(words):
            raise AssemblyError(
                f".org address 0x{address:x} moves backwards "
                f"(current address 0x{len(words) * 4:x})",
                line_no,
            )
        words.extend([0] * (target_words - len(words)))
        return

    if mnemonic == ".word":
        if not operands:
            raise AssemblyError(".word expects at least one value", line_no)
        for token in operands:
            value = _parse_int(token, line_no, symbols)
            if not 0 <= value <= MAX_U32:
                raise AssemblyError(
                    f".word value out of 32-bit range: {value}", line_no
                )
            words.append(value)
        return

    if mnemonic == "halt":
        _require_operands(mnemonic, operands, 0, line_no)
        words.append(encode(Opcode.HALT))
        return

    if mnemonic == "bar":
        _require_operands(mnemonic, operands, 0, line_no)
        words.append(encode(Opcode.BAR))
        return

    if mnemonic == "setp":
        _require_operands(mnemonic, operands, 4, line_no)
        predicate = _parse_predicate(operands[0], line_no)
        condition_name = operands[3].lower()
        if condition_name not in CONDITION_CODES:
            raise AssemblyError(
                f"unknown condition {operands[3]!r} "
                f"(expected one of {', '.join(CONDITION_CODES)})",
                line_no,
            )
        words.append(
            encode(
                Opcode.SETP,
                rd=predicate,
                ra=_parse_register(operands[1], line_no),
                rb=_parse_register(operands[2], line_no),
                imm=CONDITION_CODES[condition_name],
            )
        )
        return

    if mnemonic == "guard":
        _require_operands(mnemonic, operands, 1, line_no)
        words.append(
            encode(Opcode.GUARD, rd=_parse_predicate(operands[0], line_no))
        )
        return

    if mnemonic == "ssy":
        _require_operands(mnemonic, operands, 0, line_no)
        words.append(encode(Opcode.SSY))
        return

    if mnemonic == "sync":
        _require_operands(mnemonic, operands, 0, line_no)
        words.append(encode(Opcode.SYNC))
        return

    if mnemonic == "bra":
        _require_operands(mnemonic, operands, 1, line_no)
        branch_address = len(words) * 4
        words.append(0)
        patches.append((len(words) - 1, operands[0], branch_address, line_no))
        return

    if mnemonic == "lid":
        _require_operands(mnemonic, operands, 1, line_no)
        words.append(encode(Opcode.LID, rd=_parse_register(operands[0], line_no)))
        return

    if mnemonic == "movi":
        _require_operands(mnemonic, operands, 2, line_no)
        words.append(
            encode(
                Opcode.MOVI,
                rd=_parse_register(operands[0], line_no),
                imm=_parse_signed_imm(operands[1], line_no, symbols),
            )
        )
        return

    if mnemonic == "addi":
        _require_operands(mnemonic, operands, 3, line_no)
        words.append(
            encode(
                Opcode.ADDI,
                rd=_parse_register(operands[0], line_no),
                ra=_parse_register(operands[1], line_no),
                imm=_parse_signed_imm(operands[2], line_no, symbols),
            )
        )
        return

    if mnemonic == "shli":
        _require_operands(mnemonic, operands, 3, line_no)
        shift = _parse_int(operands[2], line_no, symbols)
        if not 0 <= shift <= 31:
            raise AssemblyError(f"shift amount must be 0..31, got {shift}", line_no)
        words.append(
            encode(
                Opcode.SHLI,
                rd=_parse_register(operands[0], line_no),
                ra=_parse_register(operands[1], line_no),
                imm=shift,
            )
        )
        return

    if mnemonic in ("add", "mul"):
        _require_operands(mnemonic, operands, 3, line_no)
        opcode = Opcode.ADD if mnemonic == "add" else Opcode.MUL
        words.append(
            encode(
                opcode,
                rd=_parse_register(operands[0], line_no),
                ra=_parse_register(operands[1], line_no),
                rb=_parse_register(operands[2], line_no),
            )
        )
        return

    if mnemonic in ("ldg", "stg", "lds", "sts"):
        _require_operands(mnemonic, operands, 2, line_no)
        opcode = {
            "ldg": Opcode.LDG,
            "stg": Opcode.STG,
            "lds": Opcode.LDS,
            "sts": Opcode.STS,
        }[mnemonic]
        words.append(
            encode(
                opcode,
                rd=_parse_register(operands[0], line_no),
                ra=_parse_register(operands[1], line_no),
            )
        )
        return

    raise AssemblyError(f"unknown mnemonic {tokens[0]!r}", line_no)


def assemble(
    source: str, symbols: Mapping[str, int] | None = None
) -> list[int]:
    """Assemble Warpforge source text into 32-bit words.

    ``symbols`` optionally maps constant names to integer values. Symbol names
    can be used anywhere an integer operand or directive value is accepted, but
    not as branch targets (those use labels or word offsets).
    """
    resolved_symbols: dict[str, int] = {}
    if symbols is not None:
        for name, value in symbols.items():
            if not isinstance(name, str) or not _LABEL_RE.match(name):
                raise AssemblyError(f"invalid symbol name {name!r}")
            if isinstance(value, bool) or not isinstance(value, int):
                raise AssemblyError(
                    f"symbol {name!r} must have an integer value"
                )
            resolved_symbols[name] = value
    active_symbols = resolved_symbols if symbols is not None else None
    words: list[int] = []
    labels: dict[str, int] = {}
    patches: list[tuple[int, str, int, int]] = []
    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        tokens = line.replace(",", " ").split()
        if tokens[0].endswith(":"):
            label = tokens[0][:-1]
            if not _LABEL_RE.match(label):
                raise AssemblyError(f"invalid label {label!r}", line_no)
            if label in labels:
                raise AssemblyError(f"duplicate label {label!r}", line_no)
            labels[label] = len(words) * 4
            tokens = tokens[1:]
            if not tokens:
                continue
        _assemble_line(tokens, line_no, words, patches, active_symbols)

    conflicts = sorted(set(labels) & set(resolved_symbols))
    if conflicts:
        raise AssemblyError(
            f"symbol {conflicts[0]!r} conflicts with a label of the same name"
        )

    for index, operand, branch_address, line_no in patches:
        if operand in labels:
            delta = labels[operand] - (branch_address + 4)
            if delta % 4 != 0:
                raise AssemblyError(
                    f"branch target {operand!r} is not word-aligned", line_no
                )
            offset = delta // 4
        else:
            try:
                offset = int(operand, 0)
            except ValueError as exc:
                raise AssemblyError(
                    f"undefined label {operand!r}", line_no
                ) from exc
        if not -2048 <= offset <= 2047:
            raise AssemblyError(
                "branch offset out of 12-bit signed word range: " f"{offset}",
                line_no,
            )
        words[index] = encode(Opcode.BRA, imm=offset & 0xFFF)
    return words
