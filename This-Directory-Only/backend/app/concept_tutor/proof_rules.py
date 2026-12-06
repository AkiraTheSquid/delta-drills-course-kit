"""Authoring rules for PROOF questions (format "proof", proof.py). Kept apart from
proof.py so pack.validate can call them without an import cycle: this module
imports nothing from the tutor and takes the question as data."""

from __future__ import annotations

import re

# A line the learner has to read back from: a multi-line block or a long one
# must be cited by a short `says` (Seth 2026-11-02: refer to the line by its
# number AND state what it concluded, so nobody scrolls back to find it).
LONG = 90
# What router.ProofMarks accepts: a proof beyond these could be shown but never answered.
MAX_ROUTES, MAX_MARKS = 17, 64
MULTI = re.compile(r"\\\\|\\begin\{")


def quotable(tex: str) -> bool:
    return len(tex) <= LONG and not MULTI.search(tex)


def problems(q, segments: set, concepts: set) -> list[str]:
    """Authoring checks for a proof question; `segments` = its target's segment
    ids, `concepts` = every concept id in the pack."""
    out = []
    if q.format != "proof":
        return [f"{q.id}: routes need format 'proof'"]
    if not q.routes:
        out.append(f"{q.id}: a proof question needs at least one route (a model proof)")
    if len(q.targets) != 1:
        out.append(f"{q.id}: a proof question is one observation on ONE concept")
    if q.parts or q.options:
        out.append(f"{q.id}: a proof question has routes, not parts or options")
    if len(q.routes) > MAX_ROUTES:
        out.append(f"{q.id}: {len(q.routes)} routes, at most {MAX_ROUTES}")
    if q.rubric and len(q.routes) != 1:   # one set of points, all marked: no route to pick
        out.append(f"{q.id}: a rubric is ONE route, not {len(q.routes)}")
    for r, route in enumerate(q.routes, 1):
        tag = f"{q.id} route {r}"
        if not route.name.strip():
            out.append(f"{tag}: no name (the route's tab)")
        if not q.rubric and (not route.lines or not route.lines[0].given):
            out.append(f"{tag}: the first line is the Given row")
        if not 2 <= sum(not ln.given for ln in route.lines) <= MAX_MARKS:
            out.append(f"{tag}: needs 2..{MAX_MARKS} lines to mark")
        for n, ln in enumerate(route.lines, 1):
            lt = f"{tag} line {n}"
            if ln.given and n != 1:
                out.append(f"{lt}: only the first line is Given")
            if bool(ln.tex.strip()) == bool(ln.text.strip()):
                out.append(f"{lt}: a statement is `tex` (display maths) or `text` (prose), exactly one")
            if not q.rubric and not ln.reason.strip():
                out.append(f"{lt}: every proof line needs a reason (only a rubric point may go without)")
            if ln.segment and ln.segment not in segments:
                out.append(f"{lt}: segment {ln.segment!r} is not a segment of the item's concept")
            if ln.concept and (ln.concept not in concepts or ln.concept in q.targets):
                out.append(f"{lt}: concept {ln.concept!r} must be another concept of the pack (the target is graded already)")
            for u in ln.uses:
                if not 1 <= u.line < n:
                    out.append(f"{lt}: uses ({u.line}), not an earlier line")
                elif not u.says.strip() and not quotable(route.lines[u.line - 1].tex or route.lines[u.line - 1].text):
                    out.append(f"{lt}: uses ({u.line}) needs `says`: that line is too long to quote whole")
    return out
