"""The course recipe (scripts/concept_packs/COURSE_RECIPE.md) for contributed Study courses.

A course built through the content MCP keeps its recipe record in its own
course.json, beside the content:

    "design"      the recipe's Design record (course_recipe.py: scope,
                  candidate ledger, nodes with split tests and evidence,
                  dependencies, semantic links, revision), ids namespaced
                  by the course;
    "directness"  the end task's demands, counted by frequency, and which
                  demands each concept serves (Seth 2026-11-21: scope from
                  the end task backward; leave out what nothing demands).

contrib_merge.check runs `errors` on every course, so the MCP's study_check,
study_apply and the server's publish refuse the same things. The MCP also
calls `scope_errors` before it lets a concept be written. Offline only: the
recipe's Jev validation needs keys a contributor does not have.

Courses contributed before 2026-12-06 are grandfathered
(contrib_recipe_legacy.json) until they add a design or directness record.
A new course id never is.

The schema and the structural checks are course_recipe.py's own, loaded from
its file (the backend image and the course kit both ship it); this module only
adapts them to a contributed course, whose sources live in its own folder.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

HERE = Path(__file__).resolve().parent
RECIPE_FILE = HERE.parents[2] / "scripts" / "concept_packs" / "course_recipe.py"
LEGACY_FILE = HERE / "contrib_recipe_legacy.json"

NO_SCOPE = ("no recipe scope yet: call study_design_guide, then study_design_set section='scope' "
            "(focus question, audience, outcomes, the sources in scope, background, exclusions, elicitation)")
NO_DIRECTNESS = ("no directness record yet: study_design_set section='directness' (the end task, what was "
                 "counted, and its demands with how often each occurs)")

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _R(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Demand(_R):
    id: Text
    demand: Text
    count: int = Field(ge=1)


class Directness(_R):
    end_task: Text
    basis: Literal["target-code", "task-analysis"]
    counted: Text
    demands: list[Demand] = Field(min_length=1)
    serves: dict[str, list[Text]] = {}


_recipe = None


def recipe():
    """course_recipe.py, the one schema and structural check. Loaded from its
    file: the backend image has no scripts/ on sys.path."""
    global _recipe
    if _recipe is None:
        mod = sys.modules.get("course_recipe")
        if mod is not None and Path(getattr(mod, "__file__", "") or "").resolve() == RECIPE_FILE.resolve():
            _recipe = mod
        else:
            spec = importlib.util.spec_from_file_location("_contrib_course_recipe", RECIPE_FILE)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"course recipe missing: {RECIPE_FILE}")
            mod = importlib.util.module_from_spec(spec)
            # registered BEFORE it runs: pydantic resolves the module's postponed
            # annotations (`Text`) through sys.modules[cls.__module__]
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            _recipe = mod
    return _recipe


def legacy() -> set[str]:
    return set(json.loads(LEGACY_FILE.read_text(encoding="utf-8")).get("courses", []))


def required(spec: dict) -> bool:
    """A grandfathered course without any recipe record is exempt; adding one opts it in."""
    return "design" in spec or "directness" in spec or spec["course"]["id"] not in legacy()


def _pyd(where: str, exc: ValidationError, skip: tuple = ()) -> list[str]:
    out = []
    for e in exc.errors()[:30]:
        if e["loc"] and e["loc"][0] in skip:
            continue
        loc = ".".join(str(x) for x in e["loc"])
        out.append(f"{where}{'.' + loc if loc else ''}: {e['msg']}")
    return out


def _own_source(spec: dict, path: str) -> bool:
    return any(s.get("path") == path for s in spec.get("sources", []))


def _file_errors(spec: dict, course_dir: Path, what: str, path: str) -> list[str]:
    """A record file (expert interview, learner pilot) must be one of the course's own sources."""
    from app.concept_tutor.contrib_merge import source_file
    if not path:
        return [f"{what}: actual evidence record required; do not invent one"]
    if not _own_source(spec, path):
        return [f"{what}: {path} is not one of this course's sources (add the record with study_source_add)"]
    try:
        if not source_file(course_dir, spec["course"]["id"], path).is_file():
            return [f"{what}: file missing: {path}"]
    except FileNotFoundError as exc:
        return [f"{what}: {exc}"]
    return []


def _scope_input_errors(scope, spec: dict, course_dir: Path) -> list[str]:
    from app.concept_tutor.contrib_merge import source_file
    out = []
    cid = spec["course"]["id"]
    own = {s["id"]: s.get("path", "") for s in spec.get("sources", [])}
    for s in scope.inputs:
        if s.id in own:
            if own[s.id] != s.path:
                out.append(f"scope input {s.id}: path must be its source's path {own[s.id]}")
                continue
            try:
                if not source_file(course_dir, cid, s.path).is_file():
                    out.append(f"scope input {s.id}: file missing: {s.path}")
            except FileNotFoundError as exc:
                out.append(f"scope input {s.id}: {exc}")
        elif s.id.startswith(cid + "."):
            out.append(f"scope input {s.id}: no such source in this course (add it with study_source_add)")
        # Another course's source (a cross-course prerequisite): the full check
        # matches it against the pack's own path.
    if scope.elicitation == "expert-interview":
        out += _file_errors(spec, course_dir, "expert interview", scope.elicitation_record)
    return out


def _directness(spec: dict) -> tuple[Directness | None, list[str]]:
    if "directness" not in spec:
        return None, [NO_DIRECTNESS]
    try:
        d = Directness.model_validate(spec["directness"])
    except ValidationError as exc:
        return None, _pyd("directness", exc)
    seen, out = set(), []
    for x in d.demands:
        if x.id in seen:
            out.append(f"directness: duplicate demand {x.id}")
        seen.add(x.id)
    return d, out


def scope_errors(spec: dict, course_dir: Path) -> list[str]:
    """Recipe step 1 (scope before extraction, with directness). The MCP refuses
    to write a concept until this is empty."""
    if not required(spec):
        return []
    R = recipe()
    out = []
    raw = (spec.get("design") or {}).get("scope")
    if raw is None:
        out.append(NO_SCOPE)
    else:
        try:
            out += _scope_input_errors(R.Scope.model_validate(raw), spec, course_dir)
        except ValidationError as exc:
            out += _pyd("design.scope", exc)
    out += _directness(spec)[1]
    return out


# course_recipe.static_errors checks record FILES under the repo root; a
# contributed course's files live in its own folder (and on the server, in
# storage), so those findings are replaced by _scope_input_errors / _file_errors.
def _root_file_finding(e: str) -> bool:
    return ((e.startswith("source input ") and ": file missing: " in e)
            or e.startswith(("expert interview:", "learner pilot:")))


def _for_course(R, design, pack, course: str):
    """The part of a multi-course spec's design record that one listed course owns."""
    own = pack.own_concepts(course)
    d = design.model_dump()
    d["course"] = course
    d["nodes"] = [n for n in d["nodes"] if n["id"] in own]
    d["candidates"] = [c for c in d["candidates"] if all(o in own for o in c["outputs"])]
    d["dependencies"] = [x for x in d["dependencies"] if x["target"] in own]
    d["semantic_links"] = [x for x in d["semantic_links"] if {x["a"], x["b"]} & own]
    return R.Design.model_validate(d)


def errors(spec: dict, course_dir: Path, pack) -> tuple[list[str], list[str]]:
    """(errors, warnings): the whole offline recipe on a course merged into `pack`."""
    if not required(spec):
        return [], []
    from app.concept_tutor.contrib_merge import course_rows
    R = recipe()
    cid = spec["course"]["id"]
    out = scope_errors(spec, course_dir)
    warnings: list[str] = []
    try:
        design = R.Design.model_validate({**(spec.get("design") or {}), "course": cid})
    except ValidationError as exc:
        # scope_errors already named what is wrong with the scope
        return out + _pyd("design", exc, skip=("scope",)), warnings
    if design.revision.status == "piloted":
        out += _file_errors(spec, course_dir, "learner pilot", design.revision.record)
    # A spec may list several pack courses over shared sections (contrib_merge.course_rows,
    # 2026-12-04): there is no pack course with the spec's own id then, so the one design
    # record is checked once per listed course, restricted to that course's own concepts
    # (a shared foundation concept is checked in each). One course: unchanged.
    rows = [r["id"] for r in course_rows(spec)]
    found: list[str] = []
    for row in rows:
        found += R.static_errors(design if rows == [cid] else _for_course(R, design, pack, row), pack, "assessment")
    out += [e for e in dict.fromkeys(found) if not _root_file_finding(e)]
    d, _ = _directness(spec)
    if d is not None:
        own = set().union(*(pack.own_concepts(r) for r in rows))
        ids = {x.id for x in d.demands}
        for c in sorted(own):
            got = d.serves.get(c) or []
            if not got:
                out.append(f"directness: concept {c} serves no demand of the end task; leave it out, "
                           "or name the demand it serves in directness.serves")
            out += [f"directness: concept {c} serves unknown demand {x}" for x in got if x not in ids]
        out += [f"directness: serves names {c}, which is not a concept of this course"
                for c in sorted(set(d.serves) - own)]
        used = {x for v in d.serves.values() for x in v}
        warnings += [f"directness: demand {x.id} ({x.count}x) is served by no concept; teach it, or record "
                     "in scope.background that learners already have it"
                     for x in d.demands if x.id not in used]
    return out, warnings
