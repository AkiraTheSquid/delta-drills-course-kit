"""One contributor Study course merged into a pack, and the rules it must pass.

A contributor course is the content MCP's `study-courses/<course>/` folder:
`course.json` (course, sections, sources, concepts, passages, questions,
diagrams, edges), its `sources/` (the text every passage quotes verbatim) and
its `images/` (the pictures its image-occlusion cards hide labels on).

Two callers, one rule set (moved here from scripts/study_course.py 2026-10-22):
  * scripts/study_course.py — `check` in the kit / private repo, `apply` into
    the private repo's live pack;
  * contrib.py — the server, when a contributor PUBLISHES a course live.

Every id a course writes is namespaced by it (`<course>.<id>`, diagrams
`<course>-<id>`), so merging replaces exactly what the course wrote before and
never a concept somebody else did.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.concept_tutor import question_quality, verbatim

PACK_FILES = ("concepts", "edges", "passages", "questions")
META_LISTS = ("courses", "sections", "sources", "diagrams")
MASK_FILL, MASK_LINE = "#FFEBA2", "#212121"   # Anki image occlusion's colours, as bio_label_questions


def owned(course: str, item_id: str) -> bool:
    return item_id == course or item_id.startswith(course + ".") or item_id.startswith(course + "-")


def owned_ids(files: dict, course: str) -> set:
    return ({x["id"] for name in PACK_FILES for x in files[name] if owned(course, x.get("id", ""))}
            | {x["id"] for key in META_LISTS for x in files["pack"].get(key, []) if owned(course, x["id"])})


def read_pack(folder: Path) -> dict:
    files = {"pack": json.loads((folder / "pack.json").read_text(encoding="utf-8"))}
    for name in PACK_FILES:
        f = folder / f"{name}.json"
        files[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    return files


def merge(files: dict, spec: dict) -> dict:
    """The pack with this course's previous copy removed and the spec added.
    `files` is not modified."""
    cid = spec["course"]["id"]
    meta = dict(files["pack"])
    # owned(), not ==: a spec with `courses` lists ids under its own prefix (course_rows)
    meta["courses"] = [k for k in meta.get("courses", []) if not owned(cid, k["id"])]
    for key in ("sections", "sources", "diagrams"):
        meta[key] = [x for x in meta.get(key, []) if not owned(cid, x["id"])]
    out = {name: [x for x in files[name] if not owned(cid, x.get("id", ""))] for name in PACK_FILES}
    out["edges"] = [e for e in files["edges"] if not (owned(cid, e["a"]) or owned(cid, e["b"]))]

    sections = spec.get("sections", [])
    meta["sections"] += sections
    meta["courses"] += course_rows(spec)
    meta["sources"] += spec.get("sources", [])
    meta["diagrams"] += [{kk: v for kk, v in d.items() if kk != "image"} for d in spec.get("diagrams", [])]
    top = max([c.get("order", 0) for c in out["concepts"]] or [0])
    out["concepts"] += [{**c, "order": top + 1 + i, "aliases": _free_aliases(c, cid, out["concepts"])}
                        for i, c in enumerate(spec.get("concepts", []))]
    out["passages"] += spec.get("passages", [])
    out["questions"] += spec.get("questions", [])
    out["edges"] += spec.get("edges", [])
    out["pack"] = meta
    return out


def course_rows(spec: dict) -> list[dict]:
    """The pack courses one spec lists. Default: ONE course, its id the spec's,
    over all its sections. With `courses` (2026-12-04, Fulda micro + macro
    economics: two graphs over one shared foundation section, mastery counted
    once): one course per entry {id, title, eyebrow?, sections}, each id under
    the spec's prefix and each section the spec's own (_foreign_ids /
    _borrowed). Every other setting (visibility, language, answer clock) is
    the spec course's, so the courses sharing a section agree (pack.problems)."""
    k = spec["course"]
    entries = spec.get("courses") or [{"id": k["id"], "title": k["title"], "eyebrow": k.get("eyebrow", ""),
                                       "sections": [s["id"] for s in spec.get("sections", [])]}]
    return [{kk: v for kk, v in {
        "id": e.get("id"), "title": e.get("title"), "eyebrow": e.get("eyebrow", ""),
        "sections": list(e.get("sections") or []), "public": bool(k.get("public", False)),
        "default_on": bool(k.get("default_on", False)), "language": k.get("language", ""),
        # private_to = ONLY these emails see it (access.sees), invites or not
        "private_to": [str(x) for x in k.get("private_to") or []],
        # Study's answer clock in seconds, {"mc": s, "free": s} (pack.Course.answer
        # validates it; study_meter.js reads it from /access). Seth 2026-10-26.
        "answer": k.get("answer") or {},   # as given: a non-mapping fails Course validation, not here
    }.items() if v not in ("", [], {})} for e in entries]


def _free_aliases(concept: dict, course: str, others: list) -> list:
    """An alias names ONE concept pack-wide (pack.problems), and a contributor
    cannot see the private courses: "Nucleus" is already AP Biology's. So an
    alias another concept owns is dropped here, at merge time — the kit's check
    and the server agree — and a concept left with none is called
    "<title> (<course>)"."""
    taken = {a.casefold() for c in others for a in c.get("aliases", [])}
    keep = [a for a in concept.get("aliases", []) if a.casefold() not in taken]
    return keep or [f"{concept['title']} ({course})"]


def model(files: dict):
    from app.concept_tutor.pack import Pack
    return Pack(**files["pack"], **{name: files[name] for name in PACK_FILES})


def source_file(course_dir: Path, cid: str, path: str) -> Path:
    """A source is a file in the course's OWN sources/ folder — the path
    study_source_add records — and nothing else (no '..', no other folder)."""
    prefix = f"study-courses/{cid}/sources/"
    name = path[len(prefix):] if path.startswith(prefix) else ""
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise FileNotFoundError(f"source path {path!r} must be {prefix}<file>")
    return course_dir / "sources" / name


def _foreign_ids(spec: dict, cid: str) -> list[str]:
    """Ids the spec writes OUTSIDE its own namespace. merge() only removes the
    course's own ids, so a foreign one would sit beside (or shadow) someone
    else's concept, question or section."""
    bad = [x.get("id", "?") for name in ("concepts", "passages", "questions", "sections", "sources", "diagrams")
           for x in spec.get(name, []) if not owned(cid, str(x.get("id", "")))]
    # The courses a spec lists (course_rows): merge() replaces exactly the ids under its prefix.
    bad += [str(x.get("id", "?")) if isinstance(x, dict) else repr(x) for x in spec.get("courses") or []
            if not (isinstance(x, dict) and owned(cid, str(x.get("id", ""))))]
    # BOTH ends: merge() drops every edge touching the course, so an edge to
    # another course would be erased whenever that course is merged again.
    bad += [f"edge {e.get('a')}→{e.get('b')}" for e in spec.get("edges", [])
            if not (owned(cid, str(e.get("a", ""))) and owned(cid, str(e.get("b", ""))))]
    return bad


def _borrowed(spec: dict, cid: str) -> list[str]:
    """What the course's own items point at OUTSIDE the course. An id under the
    course's prefix is not enough (`_foreign_ids`): which course a concept
    belongs to is its SECTION (pack.own_concepts), and a passage or a picture
    is shown to whoever studies the concept that lists it. So a concept filed
    under another course's section would join that course, and one listing
    another course's passage or diagram would show a private course's material.
    Every such reference must be to something this same spec defines."""
    have = {name: {str(x.get("id", "")) for x in spec.get(name, [])}
            for name in ("sections", "concepts", "passages", "sources", "diagrams")}
    bad = []
    # Each listed course is a set of THIS spec's sections only: a course that named
    # another course's section would show that course's concepts to its own learners.
    for k in spec.get("courses") or []:
        for s in (k.get("sections") or []) if isinstance(k, dict) else []:
            if s not in have["sections"]:
                bad.append(f"course {k.get('id')}: section {s!r} is not a section of course {cid!r}")
    for c in spec.get("concepts", []):
        if c.get("section") not in have["sections"]:
            bad.append(f"concept {c.get('id')}: section {c.get('section')!r} is not a section of course {cid!r}")
        for key, kind in (("prereqs", "concepts"), ("supporting", "concepts"), ("passages", "passages"), ("diagrams", "diagrams")):
            for ref in c.get(key) or []:
                if ref not in have[kind]:
                    bad.append(f"concept {c.get('id')}: {key} {ref!r} is not in course {cid!r}")
        # A contributed course cannot define a figure (merge copies none), so any
        # figure id it lists is the base pack's: another course's, shown in this lesson.
        if c.get("figures"):
            bad.append(f"concept {c.get('id')}: figures {c['figures']!r}: a contributed course has no figures of its own")
    for p in spec.get("passages", []):
        if p.get("source") not in have["sources"]:
            bad.append(f"passage {p.get('id')}: source {p.get('source')!r} is not a source of course {cid!r}")
    for q in spec.get("questions", []):
        if q.get("diagram") and q["diagram"] not in have["diagrams"]:
            bad.append(f"question {q.get('id')}: diagram {q['diagram']!r} is not in course {cid!r}")
        for ref in q.get("links") or []:       # a case's "study this next": a lesson of this course only
            if ref not in have["concepts"]:
                bad.append(f"question {q.get('id')}: link {ref!r} is not in course {cid!r}")
    # Taught-before-used declarations name the concept that teaches each term. The
    # gate then reads that concept's lesson, so the owner must be this course's own:
    # otherwise the errors would tell a contributor what another course's lesson says.
    try:
        from app.concept_tutor import term_prereqs
        owners = term_prereqs._options(spec["terms"])[0] if isinstance(spec.get("terms"), dict) else {}
    except (KeyError, TypeError, AttributeError, ValueError):
        owners = {}                            # unreadable: the gate reports it
    bad += [f"terms: {o!r} is not a concept of course {cid!r}" for o in sorted(owners) if o not in have["concepts"]]
    return bad


def check(spec: dict, course_dir: Path, base: dict, prior: set, strict: bool = False) -> dict:
    """The course merged into `base` against the pack's own rules. `prior` =
    ids under the course's prefix that `base` holds AS this course's (its last
    apply); any other id there belongs to someone else, and merging would
    delete it — so that is refused. `strict` (the server's publish): the Jev
    question rules must run, so a missing TypeSafe key refuses the course."""
    from pydantic import ValidationError
    from app.concept_tutor.pack import problems

    cid = spec["course"]["id"]
    taken = sorted(owned_ids(base, cid) - set(prior))
    if taken:
        return {"ok": False, "course": cid, "errors": [
            f"course id {cid!r} collides with content already in the pack ({', '.join(taken[:5])}"
            f"{' …' if len(taken) > 5 else ''}) — pick another course id"]}
    foreign = _foreign_ids(spec, cid)
    if foreign:
        return {"ok": False, "course": cid, "errors": [
            f"ids outside course {cid!r}: {', '.join(foreign[:5])}{' …' if len(foreign) > 5 else ''}"]}
    borrowed = _borrowed(spec, cid)
    if borrowed:                      # before the merge: nothing of another course is read or shown
        return {"ok": False, "course": cid, "errors": borrowed[:40]}
    mine = {str(c.get("id", "")) for c in spec.get("concepts", [])}
    errors: list[str] = []
    try:
        before = set(problems(model(base)))
    except ValidationError:
        before = set()
    merged = merge(base, spec)
    try:
        pack = model(merged)
    except ValidationError as exc:
        for e in exc.errors()[:40]:
            loc = e["loc"]
            # loc = (field, index, ...): name the course's own item, not a pack-wide index
            item = ""
            if len(loc) >= 2 and isinstance(loc[1], int) and loc[0] in PACK_FILES:
                item = merged[loc[0]][loc[1]].get("id", "")
            errors.append(f"{item or '.'.join(map(str, loc[:2]))}: {'.'.join(map(str, loc[2:]))} {e['msg']}")
        return {"ok": False, "course": cid, "errors": errors}
    errors += [p for p in problems(pack) if p not in before]
    # A course's questions grade only its own concepts: a target in another
    # course would move mastery in a course the contributor cannot see.
    for q in spec.get("questions", []):
        for t in q.get("targets", []):
            if t not in mine:
                errors.append(f"question {q['id']}: targets {t!r}, which is not in course {cid!r}")
        # The other places a question names a concept, same rule: `expected` /
        # `required` (the planner serves on them), a staged part's `concept`
        # (Part.concept), and a proof line's (ProofLine.concept, on the question's
        # own routes or a proof/rubric part's): each writes evidence on that concept.
        for key in ("expected", "required"):
            for t in q.get(key) or []:
                if t not in mine:
                    errors.append(f"question {q['id']}: {key} {t!r}, which is not in course {cid!r}")
        routed = [("", q.get("routes") or [])]
        for i, p in enumerate(q.get("parts") or [], 1):
            if not isinstance(p, dict):
                continue
            if p.get("concept") and p["concept"] not in mine:
                errors.append(f"question {q['id']} part {i}: measures {p['concept']!r}, which is not in course {cid!r}")
            routed.append((f" part {i}", p.get("routes") or []))
        for where, routes in routed:
            for r in routes:
                for ln in (r.get("lines") or []) if isinstance(r, dict) else []:
                    if isinstance(ln, dict) and ln.get("concept") and ln["concept"] not in mine:
                        errors.append(f"question {q['id']}{where}: a proof line names {ln['concept']!r}, which is not in course {cid!r}")
    # Every question rule (lead-in, no flashcards, expectations, the Jev
    # judgements) lives in question_rules.json; one judge for MCP, CLI and publish.
    quality = question_quality.judge(spec, strict=strict)
    errors += quality["errors"]
    # Taught before used (Seth 2026-11-07): a math/coding course declares which
    # concept teaches each term, code function and maths operator it uses, in
    # course.json "terms" (the shape of authoring/<course>.terms.json). No
    # baseline: a contributed course fixes its violations before it publishes.
    from app.concept_tutor import term_prereqs
    errors += term_prereqs.contrib_gate_errors(pack, cid, spec.get("terms"))   # forwards to the one gate
    # The course recipe (COURSE_RECIPE.md, Seth 2026-12-06): scope with
    # directness, candidate ledger, nodes, dependencies, evidence. Offline;
    # grandfathered courses exempt until they add a record (contrib_recipe.py).
    from app.concept_tutor import contrib_recipe
    recipe_errors, recipe_warnings = contrib_recipe.errors(spec, course_dir, pack)
    errors += recipe_errors

    ids = {x["id"] for x in spec.get("passages", [])}
    texts: dict[str, str] = {}
    for x in (x for x in pack.passages if x.id in ids):
        src = pack.source(x.source)
        n = len(x.text.split())
        if n > verbatim.MAX_WORDS:
            errors.append(f"passage {x.id}: {n} words (cap {verbatim.MAX_WORDS})")
        try:
            if src.path not in texts:
                f = source_file(course_dir, cid, src.path)
                if not f.is_file():
                    raise FileNotFoundError(f"source file missing: {src.path}")
                texts[src.path] = verbatim.norm(verbatim.text_of(f.read_text(encoding="utf-8", errors="replace"), f.suffix))
        except FileNotFoundError as exc:
            errors.append(f"passage {x.id}: {exc}")
            continue
        if not verbatim.contains(texts[src.path], x.text):
            errors.append(f"passage {x.id} is NOT verbatim in {src.path}: {verbatim.near(x.text, texts[src.path])}")
    used = {pid for c in spec.get("concepts", []) for pid in c.get("passages", [])}
    errors += [f"passage {pid} is used by no concept" for pid in sorted(ids - used)]

    from PIL import Image
    for d in spec.get("diagrams", []):
        f = image_file(course_dir, d)
        if f is None:
            errors.append(f"diagram {d['id']}: picture {d.get('image')} is missing")
            continue
        try:
            with Image.open(f) as img:
                size = img.size
        except Exception as exc:
            errors.append(f"diagram {d['id']}: picture {d.get('image')} is unreadable ({exc})")
            continue
        if size != (d["w"], d["h"]):
            errors.append(f"diagram {d['id']}: picture is {size}, boxes were drawn on {d['w']}x{d['h']}")
    by_format: dict[str, int] = {}
    for q in spec.get("questions", []):
        by_format[q.get("format", "free")] = by_format.get(q.get("format", "free"), 0) + 1
    # Not an error (a private course may hold the alias), but say so: a dropped
    # alias stops matching answers in this course.
    kept = {c["id"]: {a.casefold() for a in c["aliases"]} for c in merged["concepts"] if owned(cid, c["id"])}
    warnings = [f"concept {c['id']}: alias {a!r} is taken elsewhere in the pack and is dropped"
                for c in spec.get("concepts", []) for a in c.get("aliases", [])
                if a.casefold() not in kept.get(c["id"], set())] + quality["warnings"] + recipe_warnings
    return {"ok": not errors, "course": cid, "errors": errors, "warnings": warnings,
            "concepts": len(spec.get("concepts", [])), "questions": len(spec.get("questions", [])),
            "by_format": by_format, "quality": quality["scores"]}


def image_file(course_dir: Path, diagram: dict) -> Path | None:
    """A diagram's picture: `images/<file>` inside the course folder, nowhere else."""
    rel = str(diagram.get("image", ""))
    name = rel[len("images/"):] if rel.startswith("images/") else ""
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    f = course_dir / "images" / name
    return f if f.is_file() else None


def paint(spec: dict, course_dir: Path, out: Path) -> None:
    """`<id>.webp` and `<id>.masked.webp` (every box painted over) per diagram."""
    from PIL import Image, ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    for d in spec.get("diagrams", []):
        with Image.open(image_file(course_dir, d)) as src:
            img = src.convert("RGB")
        masked = img.copy()
        draw = ImageDraw.Draw(masked)
        for b in d["boxes"]:
            draw.rectangle(b, fill=MASK_FILL, outline=MASK_LINE, width=1)
        img.save(out / f"{d['id']}.webp", quality=88, method=6)
        masked.save(out / f"{d['id']}.masked.webp", quality=88, method=6)
