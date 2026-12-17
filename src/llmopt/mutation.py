"""First-order, one-token mutants of a Python source file, to measure checker strength.

A mutant changes one token (or, for a slice bound, one bound by one) and must still compile.
Operators:

- ``compare``: ``<``/``<=``/``>``/``>=`` to their neighbours (``<`` <-> ``<=``, ``<`` <-> ``>``, ...),
  ``==`` <-> ``!=``, ``is`` <-> ``is not`` is out of scope (two tokens);
- ``arith``: ``+`` <-> ``-``, ``*`` -> ``//``, ``//`` -> ``*``, ``/`` -> ``*``, ``%`` -> ``//``,
  ``**`` -> ``*``, ``&`` <-> ``|``, ``<<`` <-> ``>>`` and the augmented forms (``+=`` ...);
- ``boolean``: ``and`` <-> ``or``, ``True`` <-> ``False``;
- ``constant``: an integer literal +1 and -1;
- ``slice``: a non-literal slice bound +1 and -1 (literal bounds are covered by ``constant``);
- ``not``: drop a ``not`` (``not x`` -> ``x``, ``not in`` -> ``in``, ``is not`` -> ``is``).

Mutants are ordered by position and deduplicated by resulting source; ``limit`` samples a
subset deterministically from ``seed``. Equivalent mutants are possible (``x <= 0`` vs ``x < 0``
on positive inputs); the mutation-score tool classifies survivors separately.
"""
from __future__ import annotations

import ast
import io
import random
import tokenize
from dataclasses import dataclass

COMPARE = {
    "<": ("<=", ">"), "<=": ("<", ">="), ">": (">=", "<"), ">=": (">", "<="),
    "==": ("!=",), "!=": ("==",),
}
ARITH = {
    "+": ("-",), "-": ("+",), "*": ("//",), "//": ("*",), "/": ("*",), "%": ("//",), "**": ("*",),
    "&": ("|",), "|": ("&",), "<<": (">>",), ">>": ("<<",),
    "+=": ("-=",), "-=": ("+=",), "*=": ("//=",), "//=": ("*=",), "/=": ("*=",), "%=": ("//=",),
}
BOOLEAN = {"and": ("or",), "or": ("and",), "True": ("False",), "False": ("True",)}


@dataclass(frozen=True)
class Mutant:
    id: str
    operator: str
    line: int
    column: int
    original: str
    replacement: str
    source: str

    def describe(self) -> str:
        return f"line {self.line}: {self.original!r} -> {self.replacement!r} ({self.operator})"


def _offsets(source: str) -> list[int]:
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def _edits(source: str) -> list[tuple[str, int, int, int, int, str, str]]:
    """(operator, start, end, line, column, original, replacement) text edits, one per mutant."""
    starts = _offsets(source)
    edits: list[tuple[str, int, int, int, int, str, str]] = []
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    for index, token in enumerate(tokens):
        (row, col), (end_row, end_col) = token.start, token.end
        start, end = starts[row - 1] + col, starts[end_row - 1] + end_col
        text = token.string
        if token.type == tokenize.OP:
            for table, operator in ((COMPARE, "compare"), (ARITH, "arith")):
                for replacement in table.get(text, ()):
                    edits.append((operator, start, end, row, col, text, replacement))
        elif token.type == tokenize.NAME:
            for replacement in BOOLEAN.get(text, ()):
                edits.append(("boolean", start, end, row, col, text, replacement))
            if text == "not":
                following = tokens[index + 1] if index + 1 < len(tokens) else None
                stop = starts[following.start[0] - 1] + following.start[1] if following else end
                edits.append(("not", start, stop, row, col, source[start:stop], ""))
        elif token.type == tokenize.NUMBER:
            try:
                value = int(text, 0)
            except ValueError:
                continue
            for delta in (1, -1):
                replacement = str(value + delta)
                if value + delta < 0:
                    replacement = f"({replacement})"
                edits.append(("constant", start, end, row, col, text, replacement))
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return edits
    lines = source.splitlines(keepends=True)

    def column(line: int, byte_offset: int) -> int:
        """The character column of an AST (line, UTF-8 byte offset) position."""
        text = lines[line - 1] if line - 1 < len(lines) else ""
        return len(text.encode("utf-8")[:byte_offset].decode("utf-8", errors="ignore"))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Slice):
            continue
        for bound in (node.lower, node.upper):
            if bound is None or isinstance(bound, ast.Constant) or bound.end_lineno is None:
                continue
            if isinstance(bound, ast.UnaryOp) and isinstance(bound.operand, ast.Constant):
                continue
            # AST offsets count UTF-8 bytes; the edits are on the text (characters).
            first = column(bound.lineno, bound.col_offset)
            begin = starts[bound.lineno - 1] + first
            finish = starts[bound.end_lineno - 1] + column(bound.end_lineno, bound.end_col_offset or 0)
            text = source[begin:finish]
            for sign in ("+", "-"):
                edits.append(("slice", begin, finish, bound.lineno, first, text, f"({text} {sign} 1)"))
    return edits


def mutants(source: str, *, seed: int = 0, limit: int | None = None) -> list[Mutant]:
    """Every compiling first-order mutant of ``source`` (or a seeded sample of ``limit``)."""
    found: list[Mutant] = []
    seen = {source}
    for operator, start, end, line, column, original, replacement in sorted(
        _edits(source), key=lambda item: (item[1], item[2], item[0], item[6]),
    ):
        mutated = source[:start] + replacement + source[end:]
        if mutated in seen:
            continue
        try:
            compile(mutated, "<mutant>", "exec")
        except (SyntaxError, ValueError):
            continue
        seen.add(mutated)
        shown = replacement or "<removed>"
        found.append(Mutant(
            id=f"L{line}C{column}:{original.strip()}->{shown}", operator=operator, line=line, column=column,
            original=original, replacement=replacement, source=mutated,
        ))
    if limit is not None and limit < len(found):
        chosen = sorted(random.Random(seed).sample(range(len(found)), limit))
        found = [found[index] for index in chosen]
    return found
