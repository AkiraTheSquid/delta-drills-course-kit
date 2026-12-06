"""The course recipe for a Study course built through the MCP (Seth 2026-12-06).

The recipe (This-Directory-Only/scripts/concept_packs/COURSE_RECIPE.md) is how
every Delta Drills course is designed: scope with directness first, then a
decision for every candidate idea, nodes with split tests, prerequisites kept
apart from other relations, and evidence for every question. A contributed
course keeps that record in its own course.json ("design" and "directness");
the backend's contrib_recipe.py checks it, so study_check, study_apply and the
server's publish all refuse a course that skipped it.

This module writes the record (ids namespaced like every other MCP write) and
holds the guards the MCP applies BEFORE content is written:

    study_concept_add   refused until the scope and directness pass, and until the
                        concept is the output of a candidate decision and serves a demand;
    study_question_add  refused until every concept it measures has its node record.

Courses grandfathered in contrib_recipe_legacy.json skip the guards until they
add a record. Stdlib only, like the rest of the MCP; the pydantic checks run
in the content python through scripts/study_course.py.
"""

from __future__ import annotations

import json

from . import paths, study

LEGACY = paths.THIS_ONLY / "backend" / "app" / "concept_tutor" / "contrib_recipe_legacy.json"
OBJECT_SECTIONS = ("scope", "directness", "revision")
LIST_SECTIONS = ("candidates", "nodes", "evidence", "dependencies", "semantic_links")
SECTIONS = OBJECT_SECTIONS + LIST_SECTIONS
LINK_TYPES = ("contrasts", "is-a", "causes", "mitigates", "evidence-for", "example-of", "explains")

GUIDE = {
    "why": "Every Delta Drills course follows the course recipe. study_concept_add is refused until the "
           "scope and directness records pass; study_question_add until each concept it measures has its "
           "node record; study_check and study_publish (the server re-checks) until the whole record is "
           "complete. Record real decisions: never invent an interview, a pilot or a rejected candidate.",
    "order": [
        "1 SCOPE: study_source_add every source first, then study_design_set section='scope'.",
        "2 DIRECTNESS: study_design_set section='directness'. Scope from the END TASK backward, not from the "
        "source's headings: list what the target performance demands and how often each demand occurs; leave "
        "out every concept with no demand behind it; order the concepts by that frequency. Coding course: "
        "write or obtain the target code FIRST and count its functions (basis 'target-code'), and say whose "
        "code was counted.",
        "3 CANDIDATES: one decision per candidate idea from the sources (keep / split / merge / defer / "
        "assume), section='candidates'. Every concept you will write is the output of exactly one keep, "
        "split or merge.",
        "4 NODES: per concept, section='nodes': mastery_claim, split_test, diagnostic_error, "
        "instructional_response. Granularity follows the learners: one idea per concept for novices on "
        "tightly linked material; bigger concepts for experts; exam prep = simple child concepts plus an "
        "integrated parent whose skill is telling the cases apart. Show the user the concept list with its "
        "prerequisites before writing concepts.",
        "5 CONCEPTS: put each concept in directness `serves` (the demands it meets), then "
        "study_concept_add, prerequisites first, in order of how often their demands occur.",
        "6 LINKS: section='dependencies' for every prerequisite (exactly the concepts' prereqs), "
        "section='semantic_links' for contrast / cause / evidence relations, which are NOT prerequisites "
        "(they become the course's typed edges). Never add an edge just to connect the graph.",
        "7 QUESTIONS: per concept at least two 'direct' questions that target it alone (two different "
        "questions; parts of one staged question count once) plus one 'transfer' question on a changed "
        "situation. Each question that measures a concept needs an evidence record on it, "
        "section='evidence'. A dependency's `task` is a question (or 'q7#2' part) on the target concept.",
        "8 REVISION: section='revision', status 'unpiloted' until a real learner study exists.",
        "9 study_check until ok (it lists every recipe gap), then study_publish.",
    ],
    "sections": {
        "scope": {"focus_question": "a learner performance in an unfamiliar situation",
                  "audience": "who it is for", "outcomes": ["what they can do at the end"],
                  "inputs": [{"source": "a source id from study_source_add", "include": "the part in scope",
                              "exclude": "what is left out of it"}],
                  "background": [{"claim": "what learners already know", "status": "assumed|reported|checked",
                                  "basis": "why we think so", "probe": "a question that would reveal it missing"}],
                  "exclusions": "what the course deliberately leaves out",
                  "elicitation": "source-analysis (default) | expert-interview (needs a real record)",
                  "elicitation_notes": "how the ideas were drawn out, and the limits of that",
                  "elicitation_record": "only for expert-interview: the source id holding the interview"},
        "directness": {"end_task": "the target performance", "basis": "target-code | task-analysis",
                       "counted": "what was counted and whose (e.g. 'the reference solution in X, 412 lines')",
                       "demands": [{"id": "short-id", "demand": "what the task needs", "count": 14}],
                       "serves": {"<concept id>": ["demand ids"]}},
        "candidates": [{"id": "idea-id", "decision": "keep|split|merge|defer|assume",
                        "inputs": ["merged candidate ids (merge needs 2+)"], "outputs": ["concept ids"],
                        "reason": "why", "source_notes": "where in the sources"}],
        "nodes": [{"id": "concept id", "mastery_claim": "what exactly they can do",
                   "split_test": "a concrete way to succeed on one part and fail another, and why keeping or "
                                 "splitting changes the teaching",
                   "diagnostic_error": "the error this node lets us tell apart",
                   "instructional_response": "the different teaching that error calls for"}],
        "evidence": [{"node": "concept id", "question": "q3, or q7#2 for part 2 of a staged question",
                      "role": "direct|transfer|integrated", "observes": "the response feature observed",
                      "warrant": "why it bears on the mastery claim",
                      "rival": "another explanation for success or failure"}],
        "dependencies": [{"prerequisite": "concept id", "target": "concept id", "reason": "why",
                          "counterfactual": "what the learner cannot do on the task without it",
                          "task": "question id on the target", "provenance": "author-hypothesis|source-supported",
                          "passages": ["passage ids (required for source-supported)"]}],
        "semantic_links": [{"a": "concept id", "b": "concept id", "type": "|".join(LINK_TYPES),
                            "reason": "the relation, read as a sentence"}],
        "revision": {"status": "unpiloted|piloted", "notes": "what to watch for",
                     "triggers": ["concrete signals that would make you revise (error clusters, wording "
                                  "sensitivity, ...)"], "record": "only when piloted: the source id of the study"},
    },
    "writing": "Ids are short (this course's) or full '<course>.<id>'. A list section upserts its items "
               "(same key = rewritten); replace=true rewrites the whole section, which is how an item is removed.",
}


def legacy() -> set[str]:
    return set(json.loads(LEGACY.read_text(encoding="utf-8")).get("courses", []))


def required(spec: dict) -> bool:
    """Same rule as the backend's contrib_recipe.required."""
    return "design" in spec or "directness" in spec or spec["course"]["id"] not in legacy()


def _qref(course: str, ref) -> str:
    """'q3' / 'q7#2' (a staged part) -> '<course>.q3' / '<course>.q7#2'."""
    qid, sep, n = str(ref or "").strip().partition("#")
    if sep and not n.isdigit():
        raise ValueError(f"question part '{ref}': write it as '<question>#<part number>', e.g. 'q7#2'.")
    return study.pid(course, qid) + (f"#{n}" if sep else "")


def _source_path(spec: dict, course: str, ref: str) -> str:
    """A record file named by source id (or given as its path) -> the source's path."""
    ref = str(ref or "").strip()
    if not ref:
        return ""
    for s in spec.get("sources", []):
        if ref in (s["id"], s.get("path")) or (("." not in ref) and s["id"] == study.pid(course, ref)):
            return s["path"]
    raise ValueError(f"'{ref}' is not a source of this course: add the record with study_source_add first.")


def _need(item: dict, keys: tuple, what: str) -> None:
    lost = [k for k in keys if k not in item]
    if lost:
        raise ValueError(f"{what} needs {', '.join(lost)} (study_design_guide shows every field).")


def _scope(course: str, spec: dict, v: dict) -> dict:
    v = dict(v)
    inputs = []
    for x in v.get("inputs") or []:
        x = dict(x)
        if "source" in x:
            sid = study.pid(course, x.pop("source"))
            src = next((s for s in spec.get("sources", []) if s["id"] == sid), None)
            if src is None:
                raise ValueError(f"scope input: no source '{sid}' — add it with study_source_add first.")
            x = {"id": sid, "path": src["path"], **x}
        inputs.append(x)
    v["inputs"] = inputs
    if v.get("elicitation_record"):
        v["elicitation_record"] = _source_path(spec, course, v["elicitation_record"])
    return v


def _directness(course: str, v: dict) -> dict:
    v = dict(v)
    if "serves" in v:
        v["serves"] = {study._ref(course, k): list(ds) for k, ds in (v["serves"] or {}).items()}
    return v


def _revision(course: str, spec: dict, v: dict) -> dict:
    v = dict(v)
    if v.get("record"):
        v["record"] = _source_path(spec, course, v["record"])
    return v


def _candidate(course: str, x: dict) -> dict:
    _need(x, ("id", "decision"), "a candidate")
    return {**x, "outputs": [study._ref(course, o) for o in x.get("outputs") or []]}


def _evidence(course: str, x: dict) -> dict:
    _need(x, ("question", "role"), "an evidence record")
    return {**{k: v for k, v in x.items() if k != "node"}, "question": _qref(course, x["question"])}


def _node(course: str, x: dict) -> dict:
    _need(x, ("id",), "a node")
    out = {**x, "id": study._ref(course, x["id"])}
    if "evidence" in x:
        out["evidence"] = [_evidence(course, e) for e in x["evidence"] or []]
    return out


def _dependency(course: str, x: dict) -> dict:
    _need(x, ("prerequisite", "target"), "a dependency")
    out = {**x, "prerequisite": study._ref(course, x["prerequisite"]), "target": study._ref(course, x["target"])}
    if x.get("task"):
        out["task"] = _qref(course, x["task"])
    if "passages" in x:
        out["passages"] = [study.pid(course, p) for p in x["passages"] or []]
    return out


def _link(course: str, x: dict) -> dict:
    _need(x, ("a", "b", "type"), "a semantic link")
    if x["type"] not in LINK_TYPES:
        raise ValueError(f"semantic link type must be one of {LINK_TYPES} (a prerequisite is a dependency).")
    return {**x, "a": study._ref(course, x["a"]), "b": study._ref(course, x["b"])}


KEYS = {
    "candidates": lambda x: x["id"],
    "nodes": lambda x: x["id"],
    "dependencies": lambda x: (x["prerequisite"], x["target"]),
    "semantic_links": lambda x: (x["a"], x["b"], x["type"]),
}


def _upsert(items: list, new: list, key) -> list:
    out = list(items)
    for x in new:
        i = next((i for i, old in enumerate(out) if key(old) == key(x)), None)
        if i is None:
            out.append(x)
        else:
            out[i] = x
    return out


def _sync_edges(spec: dict) -> None:
    """The semantic links ARE the course's typed edges (the recipe checks they match)."""
    links = spec["design"].get("semantic_links") or []
    spec["edges"] = [e for e in spec.get("edges", []) if e.get("type") == "depends-on"] + [
        {"a": x["a"], "b": x["b"], "type": x["type"], "note": x.get("reason", "")} for x in links]


def design_set(course: str, section: str, value, replace: bool = False) -> dict:
    if section not in SECTIONS:
        raise ValueError(f"section must be one of {SECTIONS}")
    if isinstance(value, str):      # the CLI passes --value as JSON text
        value = json.loads(value)
    spec = study.load(course)
    design = spec.setdefault("design", {})
    if section in OBJECT_SECTIONS:
        if not isinstance(value, dict):
            raise ValueError(f"section '{section}' is one object (study_design_guide shows its fields).")
        if section == "scope":
            design["scope"] = _scope(course, spec, value)
        elif section == "revision":
            design["revision"] = _revision(course, spec, value)
        else:
            spec["directness"] = _directness(course, value)
    else:
        if not isinstance(value, list):
            raise ValueError(f"section '{section}' is a list of items (study_design_guide shows their fields).")
        if section == "evidence":
            nodes = {n["id"]: n for n in design.get("nodes", [])}
            records = []
            for x in value:
                _need(x, ("node",), "an evidence record")
                nid = study._ref(course, x["node"])
                if nid not in nodes:
                    raise ValueError(f"no node record for {nid}: add it with section='nodes' first.")
                records.append((nid, _evidence(course, x)))
            if replace:      # rewrites the evidence of each node named here, no other
                for nid in {n for n, _ in records}:
                    nodes[nid]["evidence"] = []
            for nid, ev in records:
                nodes[nid]["evidence"] = _upsert(nodes[nid].get("evidence", []), [ev], lambda e: e["question"])
        else:
            norm = {"candidates": _candidate, "nodes": _node, "dependencies": _dependency,
                    "semantic_links": _link}[section]
            items = [norm(course, dict(x)) for x in value]
            if section == "nodes" and not replace:
                # a node rewritten without `evidence` keeps the evidence it had
                old = {n["id"]: n for n in design.get("nodes", [])}
                items = [x if "evidence" in x or x["id"] not in old
                         else {**x, "evidence": old[x["id"]].get("evidence", [])} for x in items]
            design[section] = items if replace else _upsert(design.get(section, []), items, KEYS[section])
            if section == "semantic_links":
                _sync_edges(spec)
    study.save(course, spec)
    return {"course": course, "section": section, "saved": True,
            "next_step": "study_design_read shows what the recipe still needs; study_check lists every gap."}


def scope_check(course: str) -> dict:
    """The backend's scope check (pydantic: the content python)."""
    from .study_images import _helper
    return _helper("scope", str(study.folder(course)))


def design_read(course: str) -> dict:
    spec = study.load(course)
    out = {"course": course, "recipe_required": required(spec), "design": spec.get("design") or {},
           "directness": spec.get("directness")}
    if out["recipe_required"]:
        out["scope_check"] = scope_check(course)
        out["next_step"] = ("Scope passes: write candidates and nodes, then concepts." if out["scope_check"].get("ok")
                            else "Fix the scope errors first; study_concept_add is refused until they are gone.")
    else:
        out["note"] = "Grandfathered course with no recipe record: exempt until a design or directness record is added."
    return out


def guard_concept(course: str, spec: dict, cid: str) -> None:
    """Recipe steps 1-3 before a concept is written."""
    if not required(spec):
        return
    scope = scope_check(course)
    if not scope.get("ok"):
        raise ValueError("Course recipe first (study_design_guide). Scope not ready:\n- "
                         + "\n- ".join(scope.get("errors", [])))
    design = spec.get("design") or {}
    if not any(cid in (c.get("outputs") or []) for c in design.get("candidates", [])
               if c.get("decision") in ("keep", "split", "merge")):
        raise ValueError(f"{cid} is not the output of a keep/split/merge candidate decision: record why this "
                         "concept exists first (study_design_set section='candidates').")
    if not ((spec.get("directness") or {}).get("serves") or {}).get(cid):
        raise ValueError(f"{cid} serves no demand of the end task: name the demand(s) in study_design_set "
                         "section='directness' serves, or leave the concept out (directness).")
    if cid not in {n.get("id") for n in design.get("nodes", [])}:
        raise ValueError(f"{cid} has no node record (mastery claim, split test, diagnostic error, instructional "
                         "response): study_design_set section='nodes' first.")


def guard_questions(course: str, spec: dict, questions: list) -> None:
    """Recipe step 4: a question measures concepts whose node records exist."""
    if not required(spec):
        return
    nodes = {n.get("id") for n in (spec.get("design") or {}).get("nodes", [])}
    own = {c["id"] for c in spec.get("concepts", [])}
    for q in questions:
        measured = {study._ref(course, t) for t in q.get("targets") or []}
        measured |= {study._ref(course, p["concept"]) for p in q.get("parts") or []
                     if isinstance(p, dict) and p.get("concept")}
        missing = sorted(c for c in measured if c in own and c not in nodes)
        if missing:
            raise ValueError(f"no node record for {', '.join(missing)}: study_design_set section='nodes' before "
                             "writing questions on it. After writing, record each question's evidence "
                             "(section='evidence').")
