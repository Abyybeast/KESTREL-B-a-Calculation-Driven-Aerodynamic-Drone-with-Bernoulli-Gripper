"""Minimal S-expression reader/writer for KiCad files (symbol libraries, footprints, schematics).

Lists are Python lists, quoted strings are ``Q`` (a ``str`` subclass), bare atoms are ``str``.
Pure Python, so it runs both in the project interpreter and in KiCad's own Python.
"""

from __future__ import annotations

import re
from typing import Iterator

_TOKEN = re.compile(r'\s*(?:(\()|(\))|"((?:[^"\\]|\\.)*)"|([^\s()"]+))', re.S)


class Q(str):
    """A quoted string atom."""


def _unescape(s: str) -> str:
    if "\\" not in s:
        return s
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), s)


def parse(text: str):
    """Parse one S-expression (the first one in ``text``)."""
    stack: list[list] = [[]]
    pos, n = 0, len(text)
    while pos < n:
        m = _TOKEN.match(text, pos)
        if not m:
            if text[pos:].strip() == "":
                break
            raise ValueError(f"cannot parse near {text[pos:pos + 40]!r}")
        pos = m.end()
        if m.group(1):
            stack.append([])
        elif m.group(2):
            done = stack.pop()
            stack[-1].append(done)
            if len(stack) == 1:
                break
        elif m.group(3) is not None:
            stack[-1].append(Q(_unescape(m.group(3))))
        else:
            stack[-1].append(m.group(4))
    return stack[0][0]


def _atom(a) -> str:
    if isinstance(a, Q):
        return '"' + a.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    if isinstance(a, bool):
        return "yes" if a else "no"
    if isinstance(a, float):
        s = f"{a:.6f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    return str(a)


def dumps(e, indent: int = 0) -> str:
    """Serialise; short lists stay on one line, long ones break before nested lists."""
    if not isinstance(e, list):
        return _atom(e)
    flat = "(" + " ".join(dumps(x) for x in e) + ")"
    if len(flat) <= 100 and "\n" not in flat:
        return flat
    pad = "\t" * (indent + 1)
    head = []
    rest = []
    for x in e:
        (rest if (isinstance(x, list) or rest) else head).append(x)
    out = "(" + " ".join(_atom(h) if not isinstance(h, list) else dumps(h) for h in head)
    for x in rest:
        out += "\n" + pad + dumps(x, indent + 1)
    return out + "\n" + "\t" * indent + ")"


def find(e: list, key: str) -> list | None:
    """First direct child list whose head is ``key``."""
    for x in e:
        if isinstance(x, list) and x and x[0] == key:
            return x
    return None


def find_all(e: list, key: str) -> Iterator[list]:
    for x in e:
        if isinstance(x, list) and x and x[0] == key:
            yield x


def walk(e) -> Iterator[list]:
    """Every list in the tree, depth first."""
    if isinstance(e, list):
        yield e
        for x in e:
            yield from walk(x)
