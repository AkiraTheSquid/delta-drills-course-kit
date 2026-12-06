"""Versioned course-design records and offline gates. See COURSE_RECIPE.md.

Authoring metadata lives beside the pack, outside the learner-facing schema.
Existing courses are explicitly grandfathered; a first sighting never approves
a new course. This module makes no network or model calls.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VERSION = "course-recipe-1"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InputSource(Record):
    id: Text
    path: Text
    include: Text
    exclude: Text


class Background(Record):
    claim: Text
    status: Literal["assumed", "reported", "checked"]
    basis: Text
    probe: Text


class Scope(Record):
    focus_question: Text
    audience: Text
    outcomes: list[Text] = Field(min_length=1)
    inputs: list[InputSource] = Field(min_length=1)
    background: list[Background]
    exclusions: Text
    elicitation: Literal["source-analysis", "expert-interview"]
    elicitation_notes: Text
    elicitation_record: str = ""


class Candidate(Record):
    id: Text
    decision: Literal["keep", "split", "merge", "defer", "assume"]
    inputs: list[Text] = []
    outputs: list[Text] = []
    reason: Text
    source_notes: Text


class Evidence(Record):
    question: Text
    role: Literal["direct", "transfer", "integrated"]
    observes: Text
    warrant: Text
    rival: Text


class Node(Record):
    id: Text
    mastery_claim: Text
    split_test: Text
    diagnostic_error: Text
    instructional_response: Text
    evidence: list[Evidence] = []


class Dependency(Record):
    prerequisite: Text
    target: Text
    reason: Text
    counterfactual: Text
    task: Text
    provenance: Literal["source-supported", "author-hypothesis"]
    passages: list[Text] = []


class SemanticLink(Record):
    a: Text
    b: Text
    type: Literal["contrasts", "is-a", "causes", "mitigates", "evidence-for", "example-of", "explains"]
    reason: Text


class Revision(Record):
    status: Literal["unpiloted", "piloted"]
    notes: Text
    record: str = ""
    triggers: list[Text] = Field(min_length=1)


class Design(Record):
    version: Literal[1] = 1
    course: Text
    scope: Scope
    candidates: list[Candidate] = []
    nodes: list[Node] = []
    dependencies: list[Dependency] = []
    semantic_links: list[SemanticLink] = []
    revision: Revision


def read_pack(folder: Path):
    from app.concept_tutor.pack import Pack
    meta = json.loads((folder / "pack.json").read_text())
    return Pack.model_validate({**meta, **{k: json.loads((folder / f"{k}.json").read_text())
                                        for k in ("concepts", "passages", "questions", "edges")}})


def paths(folder: Path, course: str) -> dict[str, Path]:
    # Course ids are untrusted file-name inputs, even in an offline CLI.
    if not course or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in course) or course in {".", ".."}:
        raise ValueError("course id must be a file-name-safe identifier")
    base = folder / "authoring"
    return {k: base / f"{course}.{k}.json" for k in ("design", "scope", "graph", "validation")}


def load_design(folder: Path, course: str) -> Design:
    d = Design.model_validate_json(paths(folder, course)["design"].read_text())
    if d.course != course:
        raise ValueError(f"design names {d.course}, expected {course}")
    return d


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


PART = "#"


def is_staged(q: dict) -> bool:
    return q.get("format") == "staged" or any(not isinstance(p, str) for p in q.get("parts", []))


def units(q: dict) -> dict[str, list[str]]:
    """The evidence units of one question (its JSON dump): {unit id: concepts it measures}.

    A staged question is an exam question with lettered parts, and each PART
    measures its own concept (Part.concept, else the question's one target), so
    each part is a unit "<qid>#<n>", n counted from 1. The whole staged question
    stays a unit too, on every concept its parts measure: the integrated case.
    Any other question is one unit on its targets."""
    if not is_staged(q):
        return {q["id"]: q["targets"]}
    parts = {f"{q['id']}{PART}{n}": [p.get("concept") or q["targets"][0]]
             for n, p in enumerate(q["parts"], 1) if not isinstance(p, str)}
    return {q["id"]: sorted({c for cs in parts.values() for c in cs}), **parts}


def split_unit(unit: str) -> tuple[str, int | None]:
    """"<qid>#<n>" -> (qid, n); a whole-question unit -> (qid, None)."""
    if PART not in unit:
        return unit, None
    qid, n = unit.rsplit(PART, 1)
    if not n.isdigit():
        raise ValueError(f"unknown question part {unit}")
    return qid, int(n)


def part_of(question, unit: str):
    """The pack Part a "<qid>#<n>" unit names, or None for a whole-question unit."""
    n = split_unit(unit)[1]
    if n is None:
        return None
    if n < 1 or n > len(question.parts) or isinstance(question.parts[n - 1], str):
        raise ValueError(f"unknown question part {unit}")
    return question.parts[n - 1]


def part_concepts(q) -> set[str]:
    return {p.concept for p in q.parts if not isinstance(p, str) and p.concept}


def course_spec(pack, course: str) -> dict:
    """Exact course content plus prerequisite closure; unrelated courses do not invalidate it."""
    row = next(k for k in pack.courses if k.id == course)
    own = pack.own_concepts(course)
    ids = set(own)
    questions = [q for q in pack.questions if (set(q.targets) | part_concepts(q)) & own or q.id in row.cases]
    for q in questions:
        ids.update(q.targets + q.expected + q.required + q.links + sorted(part_concepts(q)))
    todo = list(ids)
    while todo:
        for parent in pack.concept(todo.pop()).prereqs:
            if parent not in ids:
                ids.add(parent)
                todo.append(parent)
    concepts = [c for c in pack.concepts if c.id in ids]
    pids = {p for c in concepts for p in c.passages}
    passages = [p for p in pack.passages if p.id in pids]
    sids = {p.source for p in passages}
    figures = {f for c in concepts for f in c.figures}
    diagrams = {d for c in concepts for d in c.diagrams} | {q.diagram for q in questions if q.diagram}
    return {"course": row.model_dump(mode="json"), "own": sorted(own),
            "concepts": [c.model_dump(mode="json") for c in concepts],
            "questions": [q.model_dump(mode="json") for q in questions],
            "passages": [p.model_dump(mode="json") for p in passages],
            "sources": [s.model_dump(mode="json") for s in pack.sources if s.id in sids],
            "figures": [f.model_dump(mode="json") for f in pack.figures if f.id in figures],
            "diagrams": [d.model_dump(mode="json") for d in pack.diagrams if d.id in diagrams],
            "edges": [e.model_dump(mode="json") for e in pack.edges if {e.a, e.b} & own]}


def stage_hash(design: Design, stage: str, pack=None) -> str:
    scope = design.scope.model_dump(mode="json")
    inputs = {s.path: file_hash(s.path) for s in design.scope.inputs}
    if design.scope.elicitation_record:
        inputs[design.scope.elicitation_record] = file_hash(design.scope.elicitation_record)
    value = {"version": VERSION, "course": design.course, "scope": scope, "inputs": inputs}
    if stage != "scope":
        spec = course_spec(pack, design.course)
        value.update(design=design.model_dump(mode="json"), spec=spec,
                     sources={s["path"]: file_hash(s["path"]) for s in spec["sources"]})
        if design.revision.record:
            value["pilot"] = file_hash(design.revision.record)
        if stage == "graph":
            # Questions/lessons can be authored AFTER the graph checkpoint.
            value["design"] = {k: v for k, v in value["design"].items() if k != "revision"}
            for n in value["design"]["nodes"]:
                n.pop("evidence")
            for c in spec["concepts"]:
                for k in ("lesson", "examples"):
                    c.pop(k, None)
            spec.pop("questions")
    return digest(value)


def checkpoint_errors(folder: Path, design: Design, stage: str, pack=None) -> list[str]:
    try:
        got = json.loads(paths(folder, design.course)[stage].read_text())
        if got != {"version": VERSION, "hash": stage_hash(design, stage, pack)}:
            return [f"{stage} checkpoint stale; rerun course_recipe_cli.py check --stage {stage}"]
    except (OSError, ValueError):
        return [f"{stage} checkpoint missing; run course_recipe_cli.py check --stage {stage}"]
    return []


def static_errors(design: Design, pack=None, stage: str = "assessment") -> list[str]:
    """Structural evidence, not a claim that prose is true or diagnosis is calibrated."""
    out = []
    for key, seq in (("input", design.scope.inputs), ("candidate", design.candidates), ("node", design.nodes)):
        out += [f"duplicate {key} {i}" for i, n in Counter(x.id for x in seq).items() if n > 1]
    for s in design.scope.inputs:
        if not (ROOT / s.path).is_file():
            out.append(f"source input {s.id}: file missing: {s.path}")
    for kind, required, path in (("expert interview", design.scope.elicitation == "expert-interview", design.scope.elicitation_record),
                                 ("learner pilot", design.revision.status == "piloted", design.revision.record)):
        if required and (not path or not (ROOT / path).is_file()):
            out.append(f"{kind}: actual evidence record required; do not invent one")
    if stage == "scope":
        return out
    if pack is None:
        return out + ["graph/assessment needs a draft pack"]
    own = pack.own_concepts(design.course)
    if not own:
        out.append("course has no owned concepts")
    nodes = {n.id for n in design.nodes}
    if nodes != own:
        out.append(f"design node coverage differs: missing={sorted(own - nodes)}, extra={sorted(nodes - own)}")
    outputs = []
    for c in design.candidates:
        outputs += c.outputs
        if ((c.decision in {"keep", "merge"} and len(c.outputs) != 1)
                or (c.decision == "split" and len(c.outputs) < 2)
                or (c.decision in {"defer", "assume"} and c.outputs)
                or (c.decision == "merge" and len(c.inputs) < 2)):
            out.append(f"candidate {c.id}: decision/inputs/outputs disagree")
    if Counter(outputs) != Counter(own):
        out.append("candidate ledger must account for every selected node exactly once")
    spec = course_spec(pack, design.course)
    declared = {s.id: (ROOT / s.path).resolve() for s in design.scope.inputs}
    for s in spec["sources"]:
        if declared.get(s["id"]) != (ROOT / s["path"]).resolve():
            out.append(f"source {s['id']}: not declared at its actual path in scope inputs")
    actual_deps = {(p, c.id) for c in pack.concepts if c.id in own for p in c.prereqs}
    written_deps = [(d.prerequisite, d.target) for d in design.dependencies]
    if Counter(written_deps) != Counter(actual_deps):
        out.append("dependency ledger must match actual prerequisites exactly (including cross-course prerequisites)")
    for d in design.dependencies:
        if d.provenance == "source-supported" and not d.passages:
            out.append(f"dependency {d.prerequisite} -> {d.target}: source-supported requires cited passages")
        for pid in d.passages:
            if pid not in {p.id for p in pack.passages}:
                out.append(f"dependency: unknown passage {pid}")
    actual_links = {(e.a, e.b, e.type) for e in pack.edges if {e.a, e.b} & own and e.type != "depends-on"}
    if Counter((e.a, e.b, e.type) for e in design.semantic_links) != Counter(actual_links):
        out.append("semantic-link ledger must match typed edges; do not turn every relation into a prerequisite")
    for e in pack.edges:
        if {e.a, e.b} & own and e.type == "depends-on" and (e.b, e.a) not in actual_deps:
            out.append(f"depends-on edge {e.a} -> {e.b} has no matching prerequisite")
    # A disconnected graph is legitimate. Inventing dependencies to join it is not.
    remaining = {c["id"]: set(c["prereqs"]) for c in spec["concepts"]}
    while remaining:
        roots = {i for i, ps in remaining.items() if not ps & remaining.keys()}
        if not roots:
            out.append("prerequisite cycle")
            break
        remaining = {i: ps for i, ps in remaining.items() if i not in roots}
    if stage == "graph":
        return out
    # Evidence is per UNIT: a whole question, or one part of a staged question.
    # Direct evidence counts distinct QUESTIONS: two parts of one case share its
    # scenario, so one misreading would sink both.
    unit, base, needed = {}, {}, set()
    for q in spec["questions"]:
        for u, cs in units(q).items():
            unit[u], base[u] = cs, q["id"]
            if not (is_staged(q) and u == q["id"]):   # a whole case is optional integrated evidence
                needed.add(u)
    for node in design.nodes:
        mapped = {e.question for e in node.evidence}
        if len(mapped) != len(node.evidence):
            out.append(f"{node.id}: duplicate evidence question")
        direct = {base[e.question] for e in node.evidence
                  if e.role == "direct" and unit.get(e.question) == [node.id]}
        if len(direct) < 2:
            out.append(f"{node.id}: needs two distinct single-target diagnostic tasks (parts of one question count once)")
        if not any(e.role == "transfer" for e in node.evidence):
            out.append(f"{node.id}: needs a transfer task with its own evidence argument")
        for e in node.evidence:
            cs = unit.get(e.question)
            if not cs or node.id not in cs:
                out.append(f"{node.id}: evidence {e.question} does not target this node")
            elif (e.role == "direct" and len(cs) != 1) or (e.role == "integrated" and len(cs) < 2):
                out.append(f"{node.id}: evidence role disagrees with {e.question}'s targets")
        unmapped = {u for u in needed if node.id in unit[u]} - mapped
        if unmapped:
            out.append(f"{node.id}: questions without evidence arguments: {sorted(unmapped)}")
    for d in design.dependencies:
        if d.task not in unit or d.target not in unit[d.task]:
            out.append(f"dependency {d.prerequisite} -> {d.target}: task must target downstream concept")
    return out


def required_courses(pack, folder: Path) -> list[str]:
    legacy = json.loads((HERE / "course_recipe_legacy.json").read_text()).get(pack.id, [])
    return [c.id for c in pack.courses if c.id not in legacy or paths(folder, c.id)["design"].exists()]


def content_errors(pack, design: Design) -> list[str]:
    from app.concept_tutor.pack import problems
    from app.concept_tutor.verbatim import MAX_WORDS, contains
    from pack_sources import norm_source
    out = list(problems(pack))
    spec = course_spec(pack, design.course)
    sources = {s["id"]: s for s in spec["sources"]}
    for p in spec["passages"]:
        if len(p["text"].split()) > MAX_WORDS:
            out.append(f"passage {p['id']}: exceeds {MAX_WORDS} words")
        try:
            if not contains(norm_source(sources[p["source"]]["path"]), p["text"]):
                out.append(f"passage {p['id']}: not verbatim in its source")
        except (OSError, RuntimeError) as exc:
            out.append(f"passage {p['id']}: {exc}")
    # A course with lessons teaches every concept: an authored lesson and a worked
    # example each, checked offline (private_course reached live Jev with neither, 2026-11-08).
    course = next((k for k in pack.courses if k.id == design.course), None)
    if course is not None and course.lessons:
        for n in design.nodes:
            c = pack.concept(n.id)
            missing = [w for w, ok in (("lesson", c.lesson), ("worked example", c.examples)) if not ok]
            if missing:
                out.append(f"concept {n.id}: no authored {' or '.join(missing)} (course has lessons)")
    return out
