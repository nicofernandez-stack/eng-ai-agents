"""Page text for the model, read column by column, with every table number tagged by an id.

pdfplumber's extract_text reads a two-column page straight across, so the left and right columns
come out interleaved and two tables printed side by side are merged into one row per printed line.
Here each printed line is cut where a gap straddles the middle of the page and the text on the
right starts with a word. The left halves are read top to bottom, then the right halves. A line
that runs across the middle, such as a title or a full-width table row, ends the run and is read
where it is.

In a line that holds two or more numbers (a table row), every number gets an id such as [v12].
The model cites a table value by its page and that id, and the code knows the exact box of the
value, so a number that appears three times on a page is never confused with another.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER = re.compile(r"^[(\[]?[-+−]?\d{1,4}(?:[.,]\d+)?%?(?:±\d+(?:\.\d+)?)?[)\]*†‡]*$")
LINE_TOLERANCE = 2.5
PLUS_MINUS = ("±", "+-", "+/-")
ARROWS = ("↓", "↑", "Δ", "∆", "▲", "▼")


@dataclass
class Cell:
    """A number in a table row: its text as printed, and its box in PDF points (origin bottom left)."""

    page: int
    text: str
    bbox: list[float]


def _lines(words: list[dict]) -> list[list[dict]]:
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["bottom"], 1), w["x0"])):
        if lines and abs(w["bottom"] - lines[-1][0]["bottom"]) <= LINE_TOLERANCE:
            lines[-1].append(w)
        else:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: w["x0"])
    return lines


def _gap(a: dict, b: dict) -> float:
    return b["x0"] - a["x1"]


def _wide(a: dict, b: dict) -> bool:
    return _gap(a, b) > 1.5 * max(a.get("size", 9) or 9, b.get("size", 9) or 9)


def _split_at_middle(line: list[dict], middle: float) -> tuple[list[dict], list[dict]] | None:
    """(left, right) when the line is two columns side by side; None when it runs across the middle."""
    if line[-1]["x1"] <= middle + 2:
        return line, []
    if line[0]["x0"] >= middle - 2:
        return [], line
    for i, (a, b) in enumerate(zip(line, line[1:])):
        if a["x1"] <= middle + 2 and b["x0"] >= middle - 2 and _gap(a, b) > 4:
            right = line[i + 1:]
            if NUMBER.match(right[0]["text"]):
                return None  # a full-width table row whose middle cell is a number
            return line[: i + 1], right
    return None


def _render(line: list[dict], page_no: int, cells: dict[str, Cell], height: float) -> str:
    numbers = sum(1 for w in line if NUMBER.match(re.split(r"±", w["text"])[0] or "-"))
    tag = numbers >= 2
    parts: list[str] = []
    for i, w in enumerate(line):
        if i and _wide(line[i - 1], w):
            parts.append("|")
        text = w["text"]
        # The number after a ± is an error bar, not a result. pdfplumber may join the ± to either number.
        prev = line[i - 1]["text"] if i else ""
        after_pm = prev.endswith(PLUS_MINUS)
        # A number after an arrow or a delta is a drop or a gain against another number, not a result.
        after_arrow = prev.endswith(ARROWS) or text.startswith(ARROWS)
        # A short whole number joined to the word before it is part of a name, such as the 0 of "π 0".
        in_name = (i > 0 and not _wide(line[i - 1], w) and re.fullmatch(r"\d{1,2}", text) is not None
                   and not NUMBER.match(prev) and not prev.endswith(PLUS_MINUS + ARROWS))
        core = re.split(r"±|\+/-|\+-(?=\d)", text)[0] if not text.startswith(PLUS_MINUS) else text
        if tag and core and NUMBER.match(core) and not after_pm and not after_arrow and not in_name \
                and not text.startswith(PLUS_MINUS):
            vid = f"v{len(cells) + 1}"
            cells[f"{page_no}:{vid}"] = Cell(page_no, core, [round(w["x0"], 2), round(height - w["bottom"], 2),
                                                             round(w["x1"], 2), round(height - w["top"], 2)])
            text = f"{core}[{vid}]{text[len(core):]}"
        parts.append(text)
    return " ".join(parts)


def render_page(page, page_no: int) -> tuple[str, dict[str, Cell]]:
    """The page's text for the model, and the table numbers on it by '<page>:<id>'."""
    words = page.extract_words(extra_attrs=["size"], keep_blank_chars=False, use_text_flow=False)
    cells: dict[str, Cell] = {}
    if not words:
        return "", cells
    middle = page.width / 2
    out: list[list[dict]] = []
    left: list[list[dict]] = []
    right: list[list[dict]] = []

    def flush():
        out.extend(left)
        out.extend(right)
        left.clear()
        right.clear()

    for line in _lines(words):
        split = _split_at_middle(line, middle)
        if split is None:
            flush()
            out.append(line)
        else:
            if split[0]:
                left.append(split[0])
            if split[1]:
                right.append(split[1])
    flush()
    return "\n".join(_render(line, page_no, cells, page.height) for line in out), cells


REFERENCE_LINE = re.compile(r"\b(19|20)\d{2}\b|arXiv|Proceedings|Conference|pp\.|In [A-Z]")


def looks_like_references(text: str, after_heading: bool) -> bool:
    """A page of the bibliography, which holds nothing to extract."""
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines or not after_heading:
        return False
    hits = sum(1 for l in lines if REFERENCE_LINE.search(l))
    tables = sum(1 for l in lines if "[v" in l)
    return hits / len(lines) > 0.35 and tables < 3


def has_references_heading(text: str) -> bool:
    return any(l.strip().lower() in ("references", "bibliography", "r eferences") for l in text.splitlines())
