"""THE taught-before-used gate for every course, and one report over all of them.

Today two checkers enforce the same rule, one per side:
  * coding courses: scripts/audit_solution_prereqs.py `find` (a drill's solution,
    starter and prompt may use only what its concept or an ancestor's KP declares
    in `new_syntax`), ratchet scripts/solution_prereq_baseline.json;
  * pack courses: concept_tutor/term_prereqs.py `violations` over
    authoring/<course>.terms.json, ratchet <course>.terms-baseline.json.

`report()` runs both, unchanged, and puts every finding in ONE row shape:

    {"course", "concept", "symbol", "where", "known"}

`known` = already in that side's baseline. `parity` proves the union loses
nothing.

ONE GATE (pass 2, 2026-11-20). `gate_errors(target)` is the single entry every
path calls: a coding course id ("arena", "leetcode") or a `Pack` (+ its folder).
The two checkers stay as its ADAPTERS, one per detector (an AST symbol collector
over drill code; declared terms over pack prose), never called by a path
directly any more:
  * pack paths (check_pack, the recipe CLI / Oracle deploy, the pack watcher)
    call `term_prereqs.gate_errors`, which forwards here; pack side =
    `term_prereqs.pack_gate_errors`. contrib_merge.check (the server's publish,
    content-mcp study_check) calls `term_prereqs.contrib_gate_errors`, which
    forwards here as `gate_errors(pack, course=, terms=)` with the course's
    inline declarations, and a course folder's compile calls
    `gate_errors(pack, folder, course=)` (app/course_model/checks.py);
  * coding paths (scripts/watch.py, scripts/guard_checks.py and the lesson
    watchers that call it) call `code_new` / `gate_errors(<course id>)`.
Each course keeps its own shrink-only baseline file; a NEW finding fails.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# `course_registry` (the coding courses) is imported where the CODING side is
# checked, not here: the course kit's check passes a Pack and ships no registry.

ROOT = Path(__file__).resolve().parents[4]
_PACK_ROW = re.compile(r"^(.+?): (.+?) \(taught by (.+)\)$", re.S)


def _code_audit():
    sys.path.insert(0, str(ROOT / "scripts"))
    import audit_solution_prereqs as A
    return A


def code_rows() -> tuple[list[dict], dict[str, int]]:
    """The coding audit's findings as report rows, and its finding count per course."""
    from app import course_registry
    A = _code_audit()
    found = A.find(A.SURFACES)
    known = A.load_baseline() or set()
    # Every coding course is listed, LeetCode's 0 included (the audit skips its
    # lesson-less concepts: learners bring the language with them).
    rows, n = [], {c: 0 for c in course_registry.COURSE_IDS}
    for v in found:
        course = course_registry.course_of(v["kc"])
        n[course] = n.get(course, 0) + 1
        rows.append({"course": course, "concept": v["kc"], "symbol": v["symbol"],
                     "where": f"q{v['qid']} {v['surface']}", "known": A.key(v) in known})
    return rows, n


def _scope(found: list[dict], course: str | None, kc_prefix) -> list[dict]:
    if course:
        from app import course_registry
        found = [v for v in found if course_registry.course_of(v["kc"]) == course]
    pre = tuple(p.strip() for p in kc_prefix.split(",") if p.strip()) if isinstance(kc_prefix, str) else kc_prefix
    if pre:
        found = [v for v in found if (v.get("kc") or "").startswith(tuple(pre))]
    return found


def code_new(course: str | None = None, kc_prefix=None) -> list[str]:
    """Coding adapter: finding keys not in solution_prereq_baseline.json (sorted).
    Raises AssertionError when the baseline is missing: the ratchet cannot tell
    new debt from old, so it cannot pass."""
    A = _code_audit()
    known = A.load_baseline()
    if known is None:
        raise AssertionError(
            "solution_prereq_baseline.json is missing — the ratchet cannot tell new debt "
            "from old, so it cannot pass. Re-record it with audit_solution_prereqs.py --write-baseline")
    return sorted({A.key(v) for v in _scope(A.find(A.SURFACES), course, kc_prefix)} - known)


_FILE = object()   # `terms` default: read the course's sidecar file in `folder`


def gate_errors(target, folder: Path | None = None, *, course: str | None = None, terms=_FILE) -> list[str]:
    """THE gate. `target` = a coding course id, or a Pack (with its folder).
    Returns failures; empty = the course may ship.

    `course` alone: only that course of the pack. `course` + `terms`: that
    course with its declarations given inline (a contributor's course.json
    "terms"; None = it declares none) and not read from a sidecar file: the
    server's publish and content-mcp study_check (contrib_merge.check). No
    baseline there: a contributed course fixes its violations before it publishes."""
    if isinstance(target, str):
        from app import course_registry
        if target not in course_registry.COURSE_IDS:
            return [f"{target}: not a coding course id; pass the Pack itself"]
        try:
            new = code_new(course=target)
        except AssertionError as exc:
            return [f"{target}: {exc}"]
        return [f"{target}: {k} (used before any concept at or before it teaches it)" for k in new]
    from app.concept_tutor import term_prereqs
    if course is not None and terms is not _FILE:
        return term_prereqs.check(target, course, terms, None)[2]
    if folder is None:
        from app.concept_tutor import pack as P
        folder = P.PACKS_DIR / target.id
    if course is not None:
        return term_prereqs.course_gate(target, folder, course)
    return term_prereqs.pack_gate_errors(target, folder)


def _folders() -> list[Path]:
    from app.concept_tutor import pack as P
    DRAFTS = P.PACKS_DIR.parent / "course_drafts"
    return sorted({p.parent for p in P.PACKS_DIR.glob("*/pack.json")} | {p.parent for p in DRAFTS.glob("*/pack.json")})


def pack_rows() -> tuple[list[dict], dict[str, int], list[str]]:
    """Every pack course with a terms sidecar: its findings as report rows, plus
    notes = what the checker could not check (unreadable pack, sidecar errors, gate
    failures such as a stale baseline). Notes are not findings: parity ignores them."""
    from app.concept_tutor import term_prereqs
    rows, n, notes = [], {}, []
    for folder in _folders():
        try:
            pk = _read(folder)
        except Exception as exc:     # a broken draft is the pack watcher's business; reported, not counted
            notes.append(f"{folder.name}: pack unreadable ({type(exc).__name__}: {exc})")
            continue
        targets = {q.id: q.targets for q in pk.questions}
        for course, path in term_prereqs.sidecars(folder):
            found, errors, bad = term_prereqs.course_errors(pk, course, path)
            notes += [f"{pk.id}/{course}: {e}" for e in dict.fromkeys(errors + bad)]
            base = term_prereqs.read_baseline(path.with_name(f"{course}.terms-baseline.json")) or set()
            name = f"{pk.id}/{course}"
            n[name] = len(found)
            for v in found:
                m = _PACK_ROW.match(v)
                where, sym = (m.group(1), m.group(2)) if m else (v, "")
                concept = where[:-len(" lesson")] if where.endswith(" lesson") else (targets.get(where) or [""])[0]
                rows.append({"course": name, "concept": concept, "symbol": sym, "where": where, "known": v in base})
    return rows, n, notes


def _read(folder: Path):
    from app.concept_tutor import pack as P
    files = {k: json.loads((folder / f"{k}.json").read_text()) for k in ("concepts", "edges", "passages", "questions")
             if (folder / f"{k}.json").exists()}
    return P.Pack.model_validate({**json.loads((folder / "pack.json").read_text()), **files})


def report() -> tuple[list[dict], dict[str, int], list[str]]:
    """(every row, each source audit's own finding count per course, checker notes)."""
    a, na = code_rows()
    b, nb, notes = pack_rows()
    return a + b, {**na, **nb}, notes


def parity(rows: list[dict], audits: dict[str, int]) -> dict[str, tuple[int, int]]:
    """course -> (rows in the one report, findings the old audit gave): equal = nothing lost or invented."""
    per: dict[str, int] = {}
    for r in rows:
        per[r["course"]] = per.get(r["course"], 0) + 1
    return {c: (per.get(c, 0), audits.get(c, 0)) for c in sorted(set(per) | set(audits))}
