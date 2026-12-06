"""A lesson taught one idea at a time (Concept.segments; Seth 2026-11-02,
Math Academy's shape, the drills' KP segments): segment 1's explanation and
worked example, then its questions easy then harder, then segment 2, ... and
after the last segment the concept's MIXED questions (no `segment`). One
concept, one mastery estimate: every answer is evidence on the concept, and
the segment only decides WHEN a question is asked.

Progress is read off the ledger, never stored: View.segments lists the lesson
turns that showed a segment, in order (model.build). A concept re-taught
walks its segments again, but (2026-11-16) a later pass opens on the first
segment still owed a right answer and never re-asks a question already
answered right since the lesson last opened on segment 1 (`_pass`); once
every question is right, a re-teach is a full pass again.
"""
from __future__ import annotations

from typing import Optional

from app.concept_tutor.pack import Concept, Pack, Question

PER_SEGMENT = 2   # questions right after each segment's lesson (easy, then harder)
MIXED = 2         # untagged questions after the last segment


def problems(p: Pack) -> list[str]:
    """A segmented lesson: unique segment ids, every block and example tagged in
    segment order, one worked example and >= PER_SEGMENT one-target questions per
    segment."""
    out: list[str] = []
    by_seg: dict[tuple[str, str], int] = {}
    for q in p.questions:
        if not q.segment:
            continue
        c = p._ix["concepts"].get(q.targets[0]) if len(q.targets) == 1 else None
        if c is None or q.segment not in {s.id for s in c.segments}:
            out.append(f"{q.id}: segment {q.segment!r} is not a segment of its one target")
            continue
        by_seg[(c.id, q.segment)] = by_seg.get((c.id, q.segment), 0) + 1
    for c in p.concepts:
        ids = [s.id for s in c.segments]
        tagged = [b.segment for b in c.lesson] + [x.segment for x in c.examples]
        if not ids:
            out += [f"{c.id}: tagged with a segment but has no segments" for t in tagged[:1] if any(tagged)]
            continue
        mixed = [q for q in p.questions_for(c.id) if not q.segment and q.kind in ("content", "evaluative")]
        if len(mixed) < MIXED:
            out.append(f"{c.id}: {len(mixed)} mixed (untagged) questions, needs {MIXED}")
        if len(set(ids)) != len(ids) or len(ids) < 2:
            out.append(f"{c.id}: segment ids must be unique, and at least two")
        bad = sorted({t for t in tagged if t not in ids})
        out += [f"{c.id}: block or example with unknown segment {t!r}" for t in bad]
        order = [ids.index(b.segment) for b in c.lesson if b.segment in ids]
        if order != sorted(order):
            out.append(f"{c.id}: lesson blocks are not in segment order")
        for s in ids:
            if not any(b.segment == s and b.kind != "heading" for b in c.lesson):
                out.append(f"{c.id}/{s}: no explanation")
            n = sum(1 for x in c.examples if x.segment == s)
            if n != 1:
                out.append(f"{c.id}/{s}: {n} worked examples, needs exactly one")
            if by_seg.get((c.id, s), 0) < PER_SEGMENT:
                out.append(f"{c.id}/{s}: {by_seg.get((c.id, s), 0)} questions, needs {PER_SEGMENT}")
    return out


def body(c: Concept, segment: str) -> dict:
    """The lesson body fields for one segment ("" = the whole lesson, e.g. a
    refresher after a miss or a lesson shown before segments existed)."""
    if not c.segments or not segment:
        return {}
    i = next((k for k, s in enumerate(c.segments) if s.id == segment), None)
    if i is None:
        return {}
    return {"lesson": [b.model_dump() for b in c.lesson if b.segment == segment],
            "examples": [x.model_dump() for x in c.examples if x.segment == segment],
            "intro": c.intro if i == 0 else "",
            "segment": {"id": segment, "title": c.segments[i].title, "n": i + 1, "of": len(c.segments)}}


def _right(pack: Pack, view, c: Concept, lo: float, hi: float) -> set[str]:
    """Question ids of `c` answered right between `lo` and `hi` (days)."""
    # Imported here, not at the top: `problems` (pack.problems) needs no learner
    # model, and the course kit's check ships without it.
    from app import memory_model as mm
    right = (mm.GOOD, mm.HARD)   # a question answered right (unaided) is not asked again in a later pass
    return {a.question_id for a in view.asked.get(c.id, [])
            if lo <= a.ts / 86400.0 < hi and a.grade in right}


def _owed(pack: Pack, c: Concept, right: set[str]) -> Optional[str]:
    """Where a new pass opens: the first segment with a question not yet
    answered right, else the last segment (only mixed questions are owed),
    else None (every question right: a full pass from segment 1, as before)."""
    qs = pack.questions_for(c.id)
    for s in c.segments:
        if any(q.segment == s.id and q.id not in right for q in qs):
            return s.id
    if any(not q.segment and q.kind in ("content", "evaluative") and q.id not in right for q in qs):
        return c.segments[-1].id
    return None


def _pass(pack: Pack, view, c: Concept, shown: list[tuple[str, float]]) -> tuple[int, float]:
    """(index of the current pass's first showing, start of the episode its
    right answers count from).

    2026-11-16: a learner's written questions on one concept kept failing, so
    every re-teach walked segments 1 and 2 again and re-asked the same four MC
    questions already answered right. A later pass now opens where a right
    answer is still owed (`_owed`) and skips questions already right since the
    episode began: the first showing, or a FULL pass (one opened on segment 1
    with every question already right). A showing starts a pass when it is
    the segment a new pass would have opened on at that moment."""
    first = c.segments[0].id
    start, anchor = 0, shown[0][1]
    for i, (s, t) in enumerate(shown):
        at = _owed(pack, c, _right(pack, view, c, anchor, t))
        if at is None and s == first:
            start, anchor = i, t
        elif s == (at or first):
            start = i
    return start, anchor


def opening(pack: Pack, view, c: Concept) -> str:
    """The segment a lesson on `c` opens on: the current one again while its
    questions are still owed (never skipped past), the next one once they are
    asked, the last while the mixed ones are owed, else a new pass: from the
    first segment still owed a right answer (`_owed`), segment 1 when none is."""
    if not c.segments:
        return ""
    nxt = step(pack, view, c)
    if nxt is None:
        shown = getattr(view, "segments", {}).get(c.id, [])
        if not shown:
            return c.segments[0].id
        anchor = _pass(pack, view, c, shown)[1]
        return _owed(pack, c, _right(pack, view, c, anchor, float("inf"))) or c.segments[0].id
    return nxt[1] or c.segments[-1].id


def step(pack: Pack, view, c: Concept) -> Optional[tuple[str, str, Optional[Question]]]:
    """What the current pass through `c` does next: ("quiz", segment, question)
    for the current segment's next question, ("lesson", next segment, None),
    ("quiz", "", question) for a mixed question, or None when the pass is done
    (or never started)."""
    shown = getattr(view, "segments", {}).get(c.id, [])
    if not c.segments or not shown:
        return None
    start, anchor = _pass(pack, view, c, shown)
    cur, right = shown[start:], _right(pack, view, c, anchor, shown[start][1])
    seg, since = cur[-1]
    asked = [a for a in view.asked.get(c.id, []) if a.ts / 86400.0 >= since]
    done = {a.question_id for a in asked} | right
    qs = pack.questions_for(c.id)
    tag = {q.id: q.segment for q in qs}
    if sum(1 for a in asked if tag.get(a.question_id) == seg) < PER_SEGMENT:
        q = next((q for q in qs if q.segment == seg and q.id not in done), None)
        if q:
            return "quiz", seg, q
    # A segment every question of which was answered right in an earlier pass is not taught again.
    proven = {s.id for s in c.segments if all(q.id in right for q in qs if q.segment == s.id)} if right else set()
    seen = {s for s, _ in cur} | proven
    nxt = next((s.id for s in c.segments if s.id not in seen), None)
    if nxt:
        return "lesson", nxt, None
    began = cur[0][1]
    mixed = [a for a in view.asked.get(c.id, []) if a.ts / 86400.0 >= began and tag.get(a.question_id) == ""]
    if len(mixed) < MIXED:
        q = next((q for q in qs if not q.segment and q.kind in ("content", "evaluative")
                  and q.id not in {a.question_id for a in mixed} | right), None)
        if q:
            return "quiz", "", q
    return None


def in_progress(pack: Pack, view, scope: Optional[set[str]]) -> Optional[tuple[Concept, tuple]]:
    """The segmented concept whose pass is open (its latest segment lesson the
    newest), in `scope`, with its next step."""
    open_ = sorted(((shown[-1][1], cid) for cid, shown in getattr(view, "segments", {}).items()
                    if shown and (scope is None or cid in scope) and cid in pack._ix["concepts"]), reverse=True)
    for _, cid in open_:
        c = pack.concept(cid)
        nxt = step(pack, view, c)
        if nxt:
            return c, nxt
    return None
