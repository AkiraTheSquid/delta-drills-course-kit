"""A pack's authored LESSONS (Concept.lesson) — pure: the plain text the Ask
prompt reads, and the authoring rules a lesson must meet (pack.problems runs
them). Split out of pack.py (2026-11-03) like proof_rules / staged_rules;
pack.py re-exports the public names, so callers keep `pack.lesson_problems` etc."""

from __future__ import annotations

import re


def lesson_text(c) -> str:   # c: pack.Concept (no import: pack imports this module)
    """An authored lesson (Concept.lesson) and its worked examples as plain text,
    for the Ask prompt: the chat under a lesson answers from what is on screen."""
    out = []
    for b in c.lesson:
        if b.kind == "list":
            out += ["- " + "".join(x.text for x in item) for item in b.items]
        else:
            t = "".join(x.text for x in b.parts)
            out.append(f"[Figure] {t}" if b.kind == "image" else t)
    for x in c.examples:
        if x.kind == "case":
            out.append(f"Worked example, {x.title}: {x.problem}\nQuestion: {x.question}\nAnswer: {x.answer}"
                       f"\nWhy: {x.why}\nContrast: {x.contrast}")
            continue
        steps = "\n".join(f"{s.text} (Why: {s.why})" for s in x.steps)
        out.append(f"Worked example, {x.title}: {x.problem}\nPlan: {x.plan}\n{steps}\nAnswer: {x.answer}")
    return "\n".join(out)


def _flat(s: str) -> str:
    """Whitespace collapsed and `**` dropped: a quote may cross a source's line
    break or bold, never change a word."""
    return " ".join(s.replace("**", "").split())


_BARE_MATHS = re.compile(r"\d\s*[-−+×*/÷]\s*\d|[=<>≤≥±]")
# Code is not maths: a fenced block (``` ... ```) or an inline `span` renders as code,
# and in a programming course its `=` and `<` are syntax (Seth, 2026-12-02, private_course).
# Stripped BEFORE the $...$ pass so a `$` inside code cannot open a maths span.
# Markdown's own delimiters: a fence opens on its own line (indent ≤ 3 spaces) with 3+
# backticks or tildes and closes on a line of at least as many of the same (so a ````
# fence may quote ```); an inline span opens on an unescaped run of backticks and closes
# on a run of the same length, across single line breaks but not a blank line. An unclosed fence or a `\`` stays text and is still checked.
_FENCE = re.compile(r"^ {0,3}(?:(`{3,})(?!`)[^`\n]*\n.*?^ {0,3}\1`*|(~{3,})(?!~)[^\n]*\n.*?^ {0,3}\2~*)[ \t]*$",
                    re.M | re.S)
_SPAN = re.compile(r"(?<![\\`])(`+)(?!`)(?:[^\n]|\n(?![ \t]*\n))+?(?<!`)\1(?!`)")


def _drop_code(s: str) -> str:
    # CRLF/CR → LF so fence closers and blank lines match. Code becomes a ¶ sentinel, not
    # nothing, so the words either side cannot join into maths ("2`x`+ 3" ≠ "2 + 3").
    # Known gaps (critic 2026-12-02, left as is): fences inside > blockquotes or list items
    # and a backtick after an even run of backslashes are not recognised as code.
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return _SPAN.sub(" ¶ ", _FENCE.sub("\n¶\n", s))


def bare_maths(s: str) -> bool:
    """Arithmetic or a relation written outside $...$ and outside code: it shows as
    plain text, not KaTeX (Seth, 2026-10-11: lessons and examples write their maths in LaTeX)."""
    return bool(_BARE_MATHS.search(re.sub(r"\$\$.+?\$\$|\$[^$]*\$", "", _drop_code(s), flags=re.S)))


def lesson_problems(p) -> list[str]:   # p: pack.Pack
    """An authored lesson (Concept.lesson): every quoted part is VERBATIM from its
    block's passage, that passage is one of the concept's own (the pill shows
    it), and an image is an https URL."""
    out: list[str] = []
    pas = {x.id: x for x in p.passages}
    for c in (c for c in p.concepts if c.lesson):
        for i, b in enumerate(c.lesson):
            where = f"{c.id}: lesson block {i}"
            parts = b.parts + [x for item in b.items for x in item]
            if b.passage and b.passage not in c.passages:
                out.append(f"{where}: passage {b.passage} is not one of the concept's passages")
                continue
            quoted = [x for x in parts if x.quote]
            if quoted and not b.passage:
                out.append(f"{where}: quotes without a passage")
                continue
            src = _flat(pas[b.passage].text) if b.passage in pas else ""
            out += [f"{where}: quote not verbatim in {b.passage}: {x.text[:60]!r}" for x in quoted
                    if _flat(x.text) not in src]
            if b.kind == "image" and not b.src.startswith("https://"):
                out.append(f"{where}: image src is not an https URL")
            if b.kind == "list" and (not b.items or b.parts):
                out.append(f"{where}: a list holds items only, and at least one")
            if b.kind != "list" and (not b.parts or b.items):
                out.append(f"{where}: no text, or items outside a list")
            if b.src and b.kind != "image":
                out.append(f"{where}: src outside an image")
            # A heading carries no pill: the block under it credits its quote.
            nxt = c.lesson[i + 1] if i + 1 < len(c.lesson) else None
            if b.kind == "heading" and quoted and (nxt is None or nxt.passage != b.passage):
                out.append(f"{where}: a quoted heading must share the next block's passage")
        glue = [x.text for b in c.lesson for x in b.parts + [y for it in b.items for y in it] if not x.quote]
        ex = [t for x in c.examples for t in (x.problem, x.plan, x.question, x.answer, x.why, x.contrast,
                                              *(f for st in x.steps for f in (st.text, st.why)))]
        out += [f"{c.id}: maths outside $...$: {t[:60]!r}" for t in glue + ex if bare_maths(t)]
    out += [f"{c.id}: worked examples without a lesson" for c in p.concepts if c.examples and not c.lesson]
    return out
