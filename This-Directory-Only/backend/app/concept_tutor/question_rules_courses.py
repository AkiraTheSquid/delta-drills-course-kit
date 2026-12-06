"""Where a question rule stands per COURSE (C2026-11-08-1, Seth 2026-11-08):
`question_rules_courses.json` beside question_rules.json.

    {"exempt":   {rule id: {course id: why}},     a whole course is not held to the rule
     "baseline": {rule id: {course id: [question ids]}}}   known failures, SHRINK-ONLY

Course-level only: no per-question waivers. An exemption names its reason (the
board-exam courses are multiple choice because the real exam is). A baseline
holds the questions that failed the rule when it landed, so a course is not
broken by a new rule overnight; it never grows:

  * a baselined question that still fails is a warning, not an error;
  * one that now PASSES, or has left the course, is an error until its entry is
    removed (`question_rules_audit.py <pack> --rebaseline` only ever removes);
  * test_question_quality.py refuses a baseline that is not a subset of HEAD's.

Read by question_quality.judge (study_check, publish, the course watch.py, the
recipe) and by scripts/concept_packs/question_rules_audit.py (the legacy pack
courses no other gate judges). Not shipped in the public course kit (it names
private courses): there, nothing is exempt and nothing is baselined.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

FILE = Path(__file__).with_name("question_rules_courses.json")


def load(path: Optional[Path] = None) -> dict:
    path = path or FILE
    if not path.exists():
        return {"exempt": {}, "baseline": {}}
    d = json.loads(path.read_text(encoding="utf-8"))
    for key in ("exempt", "baseline"):
        if not isinstance(d.get(key, {}), dict):
            raise ValueError(f"{path.name}: {key} must be an object keyed by rule id")
    for key in ("exempt", "baseline"):
        for rule, courses in d.get(key, {}).items():
            if not isinstance(courses, dict):
                raise ValueError(f"{path.name}: {key} {rule} must be an object keyed by course id")
    for rule, courses in d.get("exempt", {}).items():
        if not all(isinstance(why, str) and why.strip() for why in courses.values()):
            raise ValueError(f"{path.name}: every exemption of {rule} needs a written reason")
    for rule, courses in d.get("baseline", {}).items():
        if not all(isinstance(ids, list) and all(isinstance(i, str) for i in ids) for ids in courses.values()):
            raise ValueError(f"{path.name}: baseline {rule} must map course id -> list of question ids")
    return {"exempt": d.get("exempt", {}), "baseline": d.get("baseline", {})}


def exempt(rule_id: str, course: Optional[str], data: Optional[dict] = None) -> bool:
    data = load() if data is None else data
    return bool(course) and course in data["exempt"].get(rule_id, {})


def baselined(course: Optional[str], rules: dict, judged: list[dict], present: list[dict],
              scores: dict, errors: list[str], fails: Callable[[dict, float], bool],
              data: Optional[dict] = None,
              applies: Optional[Callable[[dict, dict], bool]] = None,
              scope: Optional[set] = None) -> tuple[list[str], list[str]]:
    """(errors, warnings) after the course's baseline: a baselined question's
    failure of that rule becomes a warning; a baselined question that passes or
    is gone, or that the rule no longer reaches (`applies`, e.g. an MC rewritten as
    free answer under its old id), becomes an error. `rules` = the Jev rules that
    ran, by id. `scope` = the question ids judged (judge's `only`): entries outside
    it are not this run's business, so a partial judge never trips on them; a
    whole-course run (scope None) checks every entry."""
    data = load() if data is None else data
    warnings: list[str] = []
    if not course:
        return errors, warnings
    judged_ids = {q.get("id") for q in judged}
    present_by = {q.get("id"): q for q in present}
    for rule_id, rule in rules.items():
        base = data["baseline"].get(rule_id, {}).get(course, [])
        for qid in base:
            if scope is not None and qid not in scope:
                continue
            prefix = f"question {qid}: [{rule_id}] p="
            if qid not in present_by:
                errors.append(f"question {qid}: [{rule_id}] baseline entry for a question no longer in "
                              f"{course}: remove it (question_rules_audit.py --rebaseline)")
                continue
            if applies and not applies(rule, present_by[qid]):
                errors.append(f"question {qid}: [{rule_id}] baseline entry for a question the rule no longer "
                              f"judges: remove it (question_rules_audit.py --rebaseline)")
                continue
            if qid not in judged_ids:
                continue
            p = scores.get(qid, {}).get(rule_id)
            if p is None:
                continue   # did not run: run_jev's own error stands
            if fails(rule, p):
                hit = [e for e in errors if e.startswith(prefix)]
                errors = [e for e in errors if not e.startswith(prefix)]
                warnings += [f"{e} [baselined in {course}: shrink-only]" for e in hit]
            else:
                errors.append(f"question {qid}: [{rule_id}] p={p:.2f} now passes: remove its baseline "
                              f"entry (question_rules_audit.py --rebaseline)")
    return errors, warnings
