"""Authoring rules for STAGED questions (format "staged", staged.py). Kept apart
from staged.py so pack.validate can call them without an import cycle: this
module imports only proof_rules (a leaf, for proof/rubric parts) and takes the
question as data."""

from __future__ import annotations

import re
from types import SimpleNamespace

from app.concept_tutor import proof_rules

MARK = re.compile(r"\[\[([a-z0-9]{1,8})\]\]")   # an inline blank in a select step's text
# Seth 2026-11-02 (decision 2): before answering, a step names no method or place in the course.
TAG = re.compile(r"\b(section|lecture|chapter|lesson|theorem|law of|rule|formula|iterated expectations|bayes|substitut\w*|by parts)\b|§", re.I)
MAX_TESTS = 12   # what router.CodeRun accepts
DISPLAY = re.compile(r"\$\$\s*[^\s$].*?\$\$", re.S)   # a display block with maths in it


def _prose_words(text: str) -> int:
    """Words outside maths: the solution's 'why', not its algebra. A Chinese course
    (Course.language "zh") writes no spaces, so two Han characters count as a word."""
    prose = re.sub(r"\$\$.+?\$\$|\$[^$]*\$", " ", text, flags=re.S)
    return len(re.findall(r"[A-Za-z]{2,}", prose)) + len(re.findall(r"[\u4e00-\u9fff]", prose)) // 2


def problems(q, segments: dict, concepts: set) -> list[str]:
    """Authoring checks for a staged question; `segments` = {concept id: its
    segment ids}, `concepts` = every concept id in the pack."""
    out, ps = [], [p for p in q.parts if not isinstance(p, str)]
    if q.format != "staged":
        return [f"{q.id}: step objects in parts need format 'staged'"]
    # ONE step is a question only when it is CODE: a lone coding exercise (Seth
    # 2026-11-21). Any other single step is an ordinary free / mc question.
    lone = len(ps) == 1 and ps[0].kind == "code"
    if (len(ps) < 2 and not lone) or len(ps) != len(q.parts):
        out.append(f"{q.id}: a staged question needs >= 2 steps (or ONE code step), all of them step objects")
    if len(q.targets) != 1:
        out.append(f"{q.id}: a staged question is served on ONE concept (a part may measure another: Part.concept)")
    for i, p in enumerate(ps, 1):
        tag = f"{q.id} step {i}"
        cid = p.concept or (q.targets[0] if q.targets else "")
        if p.concept and p.concept not in concepts:
            out.append(f"{tag}: unknown concept {p.concept!r}")
        if TAG.search(p.text):
            out.append(f"{tag}: the step names a method or course section before the answer; keep only the quantity to find and the givens")
        if p.segment not in (segments.get(cid) or {""}):   # its solution links to that part of the lesson ("" = unsegmented)
            out.append(f"{tag}: segment {p.segment!r} is not a segment of the step's concept")
        if p.kind != "code" and (p.starter or p.setup or p.code or p.tests):
            out.append(f"{tag}: starter/setup/code/tests belong to a code step")
        if p.kind not in ("proof", "rubric") and p.routes:
            out.append(f"{tag}: routes belong to a proof or rubric step")
        if p.kind in ("proof", "rubric"):
            out += _marked(q, p, tag, cid, segments.get(cid) or set(), concepts)
            continue
        if p.kind == "code":
            out += _code(p, tag)
            continue
        if p.kind == "free":
            out += _free(p, tag)
            continue
        if not p.solution.strip():
            out.append(f"{tag}: no solution (every step shows a worked solution once it locks)")
        elif not DISPLAY.search(p.solution) or _prose_words(p.solution) < 8:
            out.append(f"{tag}: the solution must be FULL: why the method applies in words, then the moves in display LaTeX ($$…$$)")
        cells = [b.options for b in p.blanks] or [p.options]
        if any(not o.correct and not o.why.strip() for opts in cells for o in opts):
            out.append(f"{tag}: every wrong option needs its named mistake (`why`)")
        marks = MARK.findall(p.text)
        if p.kind == "select":
            ids = [b.id for b in p.blanks]
            if not ids or marks != ids or len(set(ids)) != len(ids) or p.options:
                out.append(f"{tag}: a select step's [[id]] marks must match its blanks, in order")
            for b in p.blanks:
                if len(b.options) < 2 or sum(o.correct for o in b.options) != 1:
                    out.append(f"{tag} blank {b.id}: needs >= 2 options and exactly one correct")
                if len({o.id for o in b.options}) != len(b.options):
                    out.append(f"{tag} blank {b.id}: duplicate option ids")
        else:
            if marks or p.blanks:
                out.append(f"{tag}: an mc step has no blanks")
            if len(p.options) < 3 or sum(o.correct for o in p.options) != 1:
                out.append(f"{tag}: an mc step needs >= 3 options and exactly one correct")
            if len({o.id for o in p.options}) != len(p.options):
                out.append(f"{tag}: duplicate option ids")
    return out


def _marked(q, p, tag: str, cid: str, segments: set, concepts: set) -> list[str]:
    """A proof or rubric step: the proof item's own rules (proof_rules) on its routes."""
    out = []
    if p.blanks or p.options or MARK.search(p.text):
        out.append(f"{tag}: a {p.kind} step has routes, not blanks or options")
    item = SimpleNamespace(id=tag, format="proof", routes=p.routes, targets=[cid], parts=[], options=[],
                           rubric=p.kind == "rubric")
    return out + proof_rules.problems(item, segments, concepts)


def _code(p, tag: str) -> list[str]:
    out = []
    if p.blanks or p.options or MARK.search(p.text):
        out.append(f"{tag}: a code step has tests, not blanks or options")
    if not p.starter.strip() or not p.code.strip():
        out.append(f"{tag}: a code step needs its starter and its model `code`")
    if not 1 <= len(p.tests) <= MAX_TESTS:
        out.append(f"{tag}: a code step needs 1..{MAX_TESTS} tests")
    if any(not t.call.strip() or not t.expect.strip() for t in p.tests):
        out.append(f"{tag}: every test needs its `call` and `expect`")
    if _prose_words(p.solution) < 8:
        out.append(f"{tag}: the solution says in words why the model code works (it shows once the step locks)")
    return out


def _free(p, tag: str) -> list[str]:
    """A free step: typed prose graded by Jev (staged_free.py) against its solution."""
    out = []
    if p.blanks or p.options or MARK.search(p.text):
        out.append(f"{tag}: a free step is a written answer, not blanks or options")
    if _prose_words(p.solution) < 8:
        out.append(f"{tag}: a free step's solution is the model answer Jev grades against: write it out in words")
    return out
