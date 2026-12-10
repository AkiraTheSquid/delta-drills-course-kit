"""Taught-before-used: no lesson, worked example or question may use a term,
code function or math operator before the concept that teaches it. ONE checker
for every course and every authoring path (SPEC_ONE_COURSE_MODEL.md P1): the
concept-pack twin of the coding bank's `new_syntax` + audit_solution_prereqs.py
(Seth, 2026-11-06), made a HARD requirement for math and coding courses with
automatic detection (Seth, 2026-11-07: "make it such that this rule is not
broken"). Callers: scripts/concept_packs/check_pack.py (local build and every
course builder), scripts/concept_packs/watch.py, contrib_merge.check (content-mcp
study_check, the course kit, the server's publish), the agent hook
(ops/vocab-guard/).

DECLARATIONS live in `authoring/<course>.terms.json` in the pack dir:

    {"<concept id>": [{"term": "M_1", "pattern": "M_1|M_\\{1\\}", "ignore_case": false}, ...]}

or the wrapped form, which also carries the options:

    {"min_prereq_weight": 0.5,               # only prereq links this heavy teach
     "auto": true,                           # existing course opting into detection
     "background": ["builtin.zip", "math.sum"],   # detected symbols the audience already has
     "terms": {"<concept id>": [...]}}

A row with a `pattern` (or a plain word) is a TERM, matched by regex. A row whose
`term` is a detected symbol key and has no pattern (`numpy.linalg.inv`,
`Tensor.T`, `math.Var`) declares that SYMBOL: vocab_symbols.py finds its uses.

AUTOMATIC (vocab_symbols.py), on for every course not in LEGACY_COURSES and for
a legacy course whose sidecar says "auto": true:
  * every code function / method in fences, inline code and code parts, and
    every math operator (\\operatorname{Var}, \\mathbb{E}, \\sum, \\nabla, Var(X))
    must be DECLARED by some concept or listed in `background`;
  * every concept's title and aliases are terms owned by that concept.

THE HARD RULE: a course that is not legacy and has a math concept, a code part,
or any detected code/math symbol must have a sidecar, and may not baseline
anything. Known violations of LEGACY courses live in
`authoring/<course>.terms-baseline.json`, shrink-only:

    This-Directory-Only/backend/.venv/bin/python3 \\
        This-Directory-Only/scripts/concept_packs/term_prereqs.py <pack id> [--report] [--rebaseline] [--suggest]
"""
from __future__ import annotations

import json
import re
from bisect import bisect_right
from pathlib import Path

from . import vocab_symbols as vs

# Courses that existed before the hard rule (2026-11-07). They keep the old
# opt-in behaviour; everything else is gated. 🔴 This list only SHRINKS: never
# add a course to it (watch.py caps its size). A new course passes by declaring
# what its concepts teach, not by joining this list.
LEGACY_COURSES = frozenset({
    "private_course", "private_course", "cyber-ai-control", "private_course",
    "private_course", "private_course", "private_course", "private_course",
    "bluedot-ai-governance", "private_course", "private_course",
    "private_course",   # dd-evidence merged into private_course 2026-12-08
    # contributed (study-courses/)
    "private_course", "private_course", "private_course",
})

# String fields that are ids or metadata, not learner-facing text
SKIP_KEYS = {"id", "targets", "kind", "demand", "segment", "passage", "passages", "source", "locator",
             "format", "concept", "section", "prereqs", "order", "rephrasings_of", "figures", "diagrams"}
_SYMBOL_KEY = re.compile(r"^[A-Za-z_]\w*(\.\w+)+$")


def _strings(x, key=""):
    if key in SKIP_KEYS:
        return
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _strings(v, k)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v, key)


def _dump(m) -> dict:
    return m.model_dump() if hasattr(m, "model_dump") else dict(m)


def sidecars(folder: Path) -> list[tuple[str, Path]]:
    return [(p.name[:-len(".terms.json")], p) for p in sorted((folder / "authoring").glob("*.terms.json"))]


def _options(sidecar: dict) -> tuple[dict, float, bool, set[str]]:
    """(owners, min_prereq_weight, auto opt-in, background) from either sidecar form."""
    if isinstance(sidecar.get("terms"), dict):
        return (sidecar["terms"], float(sidecar.get("min_prereq_weight", 0)),
                bool(sidecar.get("auto")), set(sidecar.get("background", [])))
    return sidecar, 0.0, False, set()


def _word(term: str) -> str:
    """A plain term as a whole word: 'mean' must not match 'meaning'. Only a
    word-character edge gets a boundary, so 'M_1' or 'p-value' still match."""
    lead = r"(?<!\w)" if term[:1].isalnum() or term[:1] == "_" else ""
    tail = r"(?!\w)" if term[-1:].isalnum() or term[-1:] == "_" else ""
    return lead + re.escape(term) + tail


def _is_symbol_row(r: dict) -> bool:
    return not r.get("pattern") and bool(_SYMBOL_KEY.match(r.get("term", "")))


def _code_of(q: dict) -> list[str]:
    """A question's code parts as chunks: setup + model code + test calls run as one."""
    out = []
    for p in q.get("parts", []):
        if isinstance(p, dict) and p.get("kind") == "code":
            calls = "\n".join(t.get("call", "") for t in p.get("tests", []))
            out.append("\n".join(x for x in (p.get("setup", ""), p.get("code", ""), calls) if x))
    return out


def _concept_text(d: dict) -> str:
    return "\n".join(_strings([d["definition"], d["intro"], d["lesson"], d["examples"]]))


def auto_on(course: str, sidecar: dict | None) -> bool:
    return course not in LEGACY_COURSES or bool(sidecar and _options(sidecar)[2])


def needs_vocab(pack, course: str) -> bool:
    """A math or coding course: a math concept, a code part, or any detected
    code/math symbol in its lessons or questions."""
    roster = pack.course_concepts(course)
    cs = [c for c in pack.concepts if c.id in roster]
    if any(c.kind == "math" for c in cs):
        return True
    if any(vs.detect(_concept_text(_dump(c))) for c in cs):
        return True
    for q in pack.questions:
        if set(q.targets) & roster:
            d = _dump(q)
            if _code_of(d) or vs.detect("\n".join(_strings(d))):
                return True
    return False


def violations(pack, sidecar: dict, course: str = "") -> tuple[list[str], list[str]]:
    """(violations as "<where>: <term> (taught by <owner>)", hard errors in the sidecar itself).
    Every concept of `course` is scanned, owner or not; without a course row, the sidecar's keys."""
    concepts = {c.id: c for c in pack.concepts}
    owners, min_w, _, background = _options(sidecar)
    auto = auto_on(course, sidecar)
    errors, terms = [], []
    known = {k.id for k in pack.courses}
    roster = pack.course_concepts(course) if course in known else set(owners)
    symbol_owner: dict[str, set[str]] = {}
    for cid, rows in owners.items():
        if cid not in concepts:
            errors.append(f"terms sidecar names unknown concept {cid}")
            continue
        for r in rows:
            if _is_symbol_row(r):
                symbol_owner.setdefault(r["term"], set()).add(cid)
                continue
            try:
                rx = re.compile(r.get("pattern") or _word(r["term"]), re.I if r.get("ignore_case", True) else 0)
            except re.error as exc:
                errors.append(f"term {r.get('term')!r} on {cid}: bad pattern ({exc})")
                continue
            terms.append((r["term"], rx, cid))
    names: list[tuple[str, str, list]] = []      # (label, owner, needles)
    if auto:        # naming a concept is using it: title + aliases, owned by the concept
        labels = {t for t, _, _ in terms}
        for cid in sorted(roster):
            c = concepts.get(cid)
            needles = c and vs.name_needles([c.title, *c.aliases])
            if needles and c.title not in labels:
                names.append((c.title, cid, needles))

    anc: dict[str, set[str]] = {}

    def ancestors(cid: str) -> set[str]:
        if cid not in anc:      # full closure per concept: a cycle cannot leave a partial cache
            seen, todo = {cid}, [cid]
            while todo:
                for p, w in concepts[todo.pop()].prereqs.items():
                    if w >= min_w and p in concepts and p not in seen:
                        seen.add(p)
                        todo.append(p)
            anc[cid] = seen
        return anc[cid]

    by_label: dict[str, list[tuple]] = {}      # one label declared twice: any one owner suffices
    for t, rx, o in terms:
        by_label.setdefault(t, []).append((rx, o))

    def owners_of(sym: str) -> set[str]:
        return set().union(*(symbol_owner.get(s, set()) for s in vs.spellings(sym)))

    units: list[tuple[str, set[str], str, list[str]]] = []     # (where, allowed owners, text, code)
    for cid in sorted(roster):
        c = concepts.get(cid)
        if c:
            units.append((f"{cid} lesson", ancestors(cid), _concept_text(_dump(c)), []))
    for q in pack.questions:
        tg = [t for t in q.targets if t in concepts]
        if not tg or not set(tg) & roster:
            continue
        d = _dump(q)
        units.append((q.id, set().union(*(ancestors(t) for t in tg)), "\n".join(_strings(d)), _code_of(d)))

    # Each term regex runs ONCE over all units joined (a big course has
    # hundreds of terms x thousands of units). After a hit the search jumps to
    # the next unit, and the hit is confirmed on its unit alone, so a match
    # that only exists across a seam never counts and never hides a real one.
    sep = "\n\x00\n"
    corpus = sep.join(u[2] for u in units)
    starts, pos = [], 0
    for u in units:
        starts.append(pos)
        pos += len(u[2]) + len(sep)

    def hits(rx) -> set[int]:
        found, at = set(), 0
        while at <= len(corpus) and (m := rx.search(corpus, at)):
            i = bisect_right(starts, m.start()) - 1
            if rx.search(units[i][2]):
                found.add(i)
            at = starts[i + 1] if i + 1 < len(starts) else len(corpus) + 1
        return found

    out = []
    for t, rows in by_label.items():
        own = {o for _, o in rows}
        for i in sorted(set().union(*(hits(rx) for rx, _ in rows))):
            if not own & units[i][1]:
                out.append(f"{units[i][0]}: {t} (taught by {' or '.join(sorted(own))})")
    if names:
        index = vs.NameIndex(corpus)
        for t, o, needles in names:
            seen = {bisect_right(starts, at) - 1 for n, cs in needles for at in index.find(n, cs)}
            out += [f"{units[i][0]}: {t} (taught by {o})" for i in sorted(seen) if o not in units[i][1]]
    if auto:
        for where, allowed, text, code in units:
            for sym in sorted(vs.detect(text, code)):
                if sym in background or vs.spellings(sym) & background:
                    continue
                own = owners_of(sym)
                if not own:
                    out.append(f"{where}: {sym} (taught by NO concept: declare it under its owner "
                               f"in terms.json, or list it in background)")
                elif not own & allowed:
                    out.append(f"{where}: {sym} (taught by {' or '.join(sorted(own))})")
    for term, rx, o in terms:      # the owner must actually teach what it claims
        if not rx.search(_concept_text(_dump(concepts[o]))):
            if term == concepts[o].title:
                continue            # an auto name row: a lesson need not say its own title
            errors.append(f"term {term!r} is claimed by {o}, whose lesson never shows it")
    for sym, own in sorted(symbol_owner.items()):
        for o in sorted(own):
            if not {sym} & set().union(*(vs.spellings(s) for s in vs.detect(_concept_text(_dump(concepts[o]))))):
                errors.append(f"symbol {sym!r} is claimed by {o}, whose lesson never shows it")
    return sorted(set(out)), errors


def suggest(pack, sidecar: dict, course: str) -> dict[str, list[str]]:
    """Undeclared symbols -> the FIRST concept (by order) whose lesson or questions use them:
    ARENA's `--suggest`, a starting point. Declaring one means that lesson teaches it."""
    found, _ = violations(pack, sidecar, course)
    first: dict[str, tuple[int, str]] = {}
    order = {c.id: c.order for c in pack.concepts}
    targets = {q.id: q.targets for q in pack.questions}
    for v in found:
        m = re.match(r"(.+?): (\S+) \(taught by NO concept", v)
        if not m:
            continue
        where, sym = m.groups()
        cids = [where[:-len(" lesson")]] if where.endswith(" lesson") else targets.get(where, [])
        for cid in cids:
            if cid in order and (sym not in first or order[cid] < first[sym][0]):
                first[sym] = (order[cid], cid)
    out: dict[str, list[str]] = {}
    for sym, (_, cid) in sorted(first.items()):
        out.setdefault(cid, []).append(sym)
    return out


def read_baseline(path: Path) -> set[str] | None:
    """None = no baseline file yet; raises ValueError on anything but a list of strings."""
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not all(isinstance(r, str) for r in rows):
        raise ValueError(f"{path.name} must be a JSON list of strings")
    return set(rows)


def check(pack, course: str, sidecar: dict | None, base: set[str] | None,
          legacy: bool | None = None) -> tuple[list[str], list[str], list[str]]:
    """(current violations, sidecar errors, gate failures) for one course, any path.
    `legacy` overrides the LEGACY_COURSES lookup (tests only: every caller uses the list)."""
    legacy = course in LEGACY_COURSES if legacy is None else legacy
    if sidecar is None:
        if not legacy and needs_vocab(pack, course):
            msg = (f"course {course}: math/coding course with no taught-before-used declarations "
                   f"(authoring/{course}.terms.json, or `introduces` on each concept via "
                   f"study_concept_add): every course must say which concept teaches each term, "
                   f"code function and math operator (term_prereqs.py --suggest)")
            return [], [msg], [msg]
        return [], [], []
    try:
        found, errors = violations(pack, sidecar, course)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        msg = f"terms sidecar unreadable ({type(exc).__name__}: {exc})"
        return [], [msg], [f"course {course}: {msg}"]
    base = base or set()
    bad = [f"course {course}: {e}" for e in errors]
    if base and not legacy:
        bad.append(f"course {course}: a new course may not baseline violations "
                   f"({len(base)} in {course}.terms-baseline.json): fix them")
        base = set()
    bad += [f"course {course}: uses a term before it is taught: {v}" for v in found if v not in base]
    bad += [f"course {course}: baseline entry fixed, remove it (term_prereqs.py --rebaseline): {v}"
            for v in sorted(base - set(found))]
    return found, errors, bad


def course_errors(pack, course: str, path: Path) -> tuple[list[str], list[str], list[str]]:
    """(current violations, sidecar errors, gate failures) for one course sidecar file."""
    try:
        sidecar = json.loads(path.read_text())
        base = read_baseline(path.with_name(f"{course}.terms-baseline.json"))
    except (OSError, ValueError) as exc:   # malformed JSON or shape
        msg = f"terms sidecar or baseline unreadable ({type(exc).__name__}: {exc})"
        return [], [msg], [f"course {course}: {msg}"]
    return check(pack, course, sidecar, base)


def course_gate(pack, folder: Path, course: str) -> list[str]:
    """Gate failures for one course of the pack in `folder` (installed or a draft)."""
    path = folder / "authoring" / f"{course}.terms.json"
    return course_errors(pack, course, path)[2] if path.exists() else check(pack, course, None, None)[2]


def gate_errors(pack, folder: Path) -> list[str]:
    """Every course of the pack, through THE one gate (app/course_model/gate.py,
    SPEC_ONE_COURSE_MODEL pass 2): every path that gates a pack calls this name
    and it forwards, so coding and pack courses share one entry point."""
    from app.course_model import gate
    return gate.gate_errors(pack, folder)


def contrib_gate_errors(pack, course: str, terms) -> list[str]:
    """One contributed course whose declarations arrive inline (course.json
    "terms", None = none), through THE one gate like `gate_errors`: the server's
    publish and content-mcp study_check (contrib_merge.check). No baseline."""
    from app.course_model import gate
    return gate.gate_errors(pack, course=course, terms=terms)


def pack_gate_errors(pack, folder: Path) -> list[str]:
    """Pack adapter of the one gate: every course of the pack, its sidecar
    checked, or its absence refused when required. Paths call `gate_errors`."""
    have = dict(sidecars(folder))
    bad = [b for course, path in have.items() for b in course_errors(pack, course, path)[2]]
    for c in pack.courses:
        if c.id not in have:
            bad += check(pack, c.id, None, None)[2]
    return bad
