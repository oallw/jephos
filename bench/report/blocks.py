"""Generated blocks in a hand-written markdown page, and the checks run on the page's prose. No result files, no plotting.

A generated block is the text between `<!-- generated: NAME -->` and `<!-- /generated: NAME -->`, each marker on its own line with
one blank line between it and the block's text. Everything outside the markers is prose and is never rewritten. Splicing works on
the raw string, so the prose keeps its bytes, and a page with Windows line endings keeps them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass

MARKER = re.compile(r"<!-- (/?)generated: ([a-z0-9]+(?:-[a-z0-9]+)*) -->")
LOOSE_MARKER = re.compile(r"<!--\s*/?\s*generated\b[^>]*-->")  # anything that looks like a marker, well-formed or not
HEADING = re.compile(r"^(#{1,6}) (.+?)\s*$")
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.? ")
LINK = re.compile(r"!?\[([^\]]*)\]\(([^)\s]+)\)")
# "section 4.1", "sections 4.1 to 4.9", "sections 4.6, 4.7 and 4.8.7"
XREF = re.compile(r"\b[Ss]ections? (\d+(?:\.\d+)*)((?:(?:,| and|,? to) \d+(?:\.\d+)*)*)")
# A number standing on its own: not part of an identifier or a version (jev-1.14.0, d1.2-ultra, CLINC150, nDCG@10, SHA-256), with
# thousands separators, decimals, and an optional % or x ("16x fewer").
NUMBER = re.compile(
    r"(?<![\w.\-/@+−])[+\-−]?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?(?!\.\d)(?P<unit>%|x(?![A-Za-z]))?(?![\w.]\w|\w)"
)


class BlockError(ValueError):
    """The page's markers are malformed, or do not match the builders."""


@dataclass(frozen=True)
class Block:
    name: str
    start: int  # the block's text runs from just after the opening marker ...
    end: int  # ... to just before the closing one


def newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def parse(text: str) -> list[Block]:
    """The page's blocks in order; raises BlockError on a malformed, unclosed, nested, mismatched or repeated marker."""
    found = {m.start() for m in MARKER.finditer(text)}
    bad = [m for m in LOOSE_MARKER.finditer(text) if m.start() not in found]
    if bad:
        raise BlockError(f"malformed marker at line {line_of(text, bad[0].start())}: {bad[0][0]}")
    blocks: list[Block] = []
    open_: re.Match | None = None
    for m in MARKER.finditer(text):
        closing, name = m[1] == "/", m[2]
        if not closing:
            if open_:
                raise BlockError(f"block {open_[2]!r} (line {line_of(text, open_.start())}) is not closed before {name!r} opens")
            open_ = m
            continue
        if not open_:
            raise BlockError(f"closing marker for {name!r} at line {line_of(text, m.start())} has no opening marker")
        if open_[2] != name:
            raise BlockError(f"block {open_[2]!r} (line {line_of(text, open_.start())}) is closed as {name!r}")
        if any(b.name == name for b in blocks):
            raise BlockError(f"block {name!r} appears twice (again at line {line_of(text, open_.start())})")
        blocks.append(Block(name, open_.end(), m.start()))
        open_ = None
    if open_:
        raise BlockError(f"block {open_[2]!r} (line {line_of(text, open_.start())}) is never closed")
    return blocks


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def check_names(blocks: list[Block], names: set[str]) -> None:
    """Every marker has a builder and every builder a marker."""
    have = {b.name for b in blocks}
    problems = [f"marker with no builder: {n}" for n in sorted(have - names)]
    problems += [f"builder with no marker: {n}" for n in sorted(names - have)]
    if problems:
        raise BlockError("; ".join(problems))


def wrap(body: str, nl: str) -> str:
    """A block's text as it sits between its markers."""
    return nl * 2 + body.strip("\n").replace("\n", nl) + nl * 2


def inner(text: str, block: Block) -> str:
    """A block's body as the builders write it: without the blank lines next to the markers, with \\n line endings."""
    return text[block.start : block.end].replace("\r\n", "\n").strip("\n")


def inject(text: str, bodies: dict[str, str]) -> str:
    """The page with every block's text replaced by `bodies[name]`; the prose between blocks is copied unchanged."""
    blocks = parse(text)
    check_names(blocks, set(bodies))
    nl, out, pos = newline(text), [], 0
    for b in blocks:
        out += [text[pos : b.start], wrap(bodies[b.name], nl)]
        pos = b.end
    return "".join(out) + text[pos:]


# ---------------------------------------------------------------------------------------------------------------------------
# headings, contents and links


def anchor(heading: str) -> str:
    """GitHub's anchor for a heading: lowercase, punctuation other than hyphens and underscores dropped, spaces to hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def headings(text: str) -> list[tuple[int, str, str]]:
    """(level, title, anchor) for every heading outside code fences; a repeated anchor gets -1, -2, ... as on GitHub."""
    out, seen, fence = [], {}, False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        m = None if fence else HEADING.match(line)
        if not m:
            continue
        slug = anchor(m[2])
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        out.append((len(m[1]), m[2], slug if n == 0 else f"{slug}-{n}"))
    return out


def contents(text: str) -> str:
    """A nested list of links to every ##, ### and #### heading except the Contents heading itself."""
    return "\n".join(
        f"{'  ' * (level - 2)}- [{title.replace('`', '')}](#{slug})"
        for level, title, slug in headings(text)
        if 2 <= level <= 4 and title != "Contents"
    )


def section_numbers(text: str) -> set[str]:
    return {m[1] for _, title, _ in headings(text) if (m := NUMBERED.match(title))}


# ---------------------------------------------------------------------------------------------------------------------------
# walking the prose


def lines_with_heading(text: str) -> Iterator[tuple[str, str, bool]]:
    """(the heading a line is under, the line, whether it is prose): prose is outside blocks, code fences and markers."""
    spans = [(b.start, b.end) for b in parse(text)]
    heading, fence, pos = "(top)", False, 0
    for raw in text.splitlines(keepends=True):
        start, pos, line = pos, pos + len(raw), raw.rstrip("\r\n")
        in_block = any(a <= start < b for a, b in spans)
        if line.startswith("```"):
            fence = not fence
            continue
        m = None if fence else HEADING.match(line)
        if m:
            heading = m[2]
        yield heading, line, not (fence or in_block or MARKER.search(line) or m)


def strip_inline(line: str) -> str:
    """A prose line without inline code, link targets, HTML comments and section references."""
    line = re.sub(r"`[^`]*`", "", line)
    line = re.sub(r"<!--.*?-->", "", line)
    line = LINK.sub(lambda m: m[1], line)
    return XREF.sub("", line)


def prose_lines(text: str) -> Iterator[tuple[str, str]]:
    """(heading, line) for every prose line worth auditing: not an image, not the Sources list."""
    sources = False
    for heading, line, prose in lines_with_heading(text):
        if not prose:
            continue
        if line.strip() == "Sources:":
            sources = True
            continue
        if sources and (line.startswith("- ") or not line.strip()):
            continue
        sources = False
        if line.startswith("!["):
            continue
        yield heading, line


def links(text: str) -> Iterator[tuple[str, str]]:
    """(heading, target) for every link and image in the page, prose and blocks alike, outside code."""
    for heading, line, _ in lines_with_heading(text):
        for m in LINK.finditer(re.sub(r"`[^`]*`", "", line)):
            yield heading, m[2]


def xrefs(text: str) -> Iterator[tuple[str, str, str]]:
    """(heading, the reference as written, a section number it names) for every "section X" reference in the prose."""
    for heading, line in prose_lines(text):
        for m in XREF.finditer(re.sub(r"`[^`]*`", "", line)):
            for number in re.findall(r"\d+(?:\.\d+)*", m[0]):
                yield heading, m[0], number


def bad_xrefs(text: str) -> list[tuple[str, str, str]]:
    known = section_numbers(text)
    return [x for x in xrefs(text) if x[2] not in known]


# ---------------------------------------------------------------------------------------------------------------------------
# numbers in the prose


def numbers(line: str) -> list[re.Match]:
    return list(NUMBER.finditer(line))


def digits(m: re.Match) -> tuple[str, int]:
    """A number as written, without sign, separators or unit, and how many decimals it shows."""
    frac = m["frac"] or ""
    return m["int"].replace(",", "") + frac, max(len(frac) - 1, 0)


def number_pool(values: list[float], decimals: int = 4) -> tuple[set[str], set[str]]:
    """The ways a known value can appear in prose, as (plain, percentage) strings rounded to 0 to `decimals` places.

    A whole number matches a value only when the value is whole or at least 100 (a token count, not 15.6 rounded to 16), and a
    percentage only when the prose writes the % sign: otherwise almost any small integer would match some value."""
    plain, percent = set(), set()
    for v in (abs(v) for v in values if math.isfinite(v)):
        plain.update(f"{v:.{d}f}" for d in range(1, decimals + 1))
        if v == int(v) or v >= 100:
            plain.add(f"{v:.0f}")
        percent.update(f"{v * 100:.{d}f}" for d in range(decimals + 1))
    return plain, percent


def known(m: re.Match, pool: tuple[set[str], set[str]]) -> bool:
    value, places = digits(m)
    plain, percent = pool
    return value in plain or ((m["unit"] == "%" or places > 0) and value in percent)


def unmatched_numbers(text: str, pool: tuple[set[str], set[str]]) -> list[tuple[str, str, str]]:
    """(heading, number as written, its context) for every number in the prose not found in `pool`."""
    out = []
    for heading, line in prose_lines(text):
        clean = strip_inline(line)
        for m in numbers(clean):
            if not known(m, pool):
                a, b = max(m.start() - 50, 0), min(m.end() + 30, len(clean))
                out.append((heading, m[0].lstrip("+-−"), ("..." if a else "") + clean[a:b] + ("..." if b < len(clean) else "")))
    return out
