"""Question-quality rules for contributed Study courses, partly judged by Jev (2026-10-26).

Seth, 2026-10-26: private_course shipped flashcards ("that's dumb as hell")
and questions answerable by paraphrasing one sentence of the paper. The fix is
not "remember to write better questions" but a check that refuses them, so
the rules live in ONE file, `question_rules.json`, and three gates load it:
`contrib_merge.check` (= the MCP/CLI `study_check` AND the server's publish)
and the course `watch.py`. A rule is either code (format, demand, expectation
count, lead-in; or course-scope: `no-template` and `scaffold-before-parts` judge
a question against the rest of its course, 2026-11-04) or a Jev noul asked once
per question. Item design follows
AutoTutor (3-6 expectation propositions per question), Graesser & Person's
deep-reasoning questions, Kintsch's textbase vs situation model, and
Carpenter's moderate cues (the reading Seth pasted 2026-10-26).

Stdlib only: the public course kit ships this file next to contrib_merge and
has no backend, so the Jev call is plain urllib (same wire format as
grade/jev.py) and the backend settings are optional.

The key: TYPESAFE_API_KEY env, else the backend setting, else
This-Directory-Only/typesafe_difficulty/.env (local). With NO key the Jev rules
are skipped with a warning (a kit contributor's check), except under
`strict` (the server's publish), where a missing key is an ERROR. With a key,
a Jev failure is an ERROR: a rule that could not run never passes a question.
The first unreachable call opens a breaker so the rest fail at once instead of
each waiting out its own timeout.

Answers are cached by fingerprint (DD_QQ_CACHE, default ~/.cache/dd-question-
quality): only the raw p is stored, so a threshold change re-decides from the
cache without asking again.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from app.concept_tutor import question_shape, staged_rules

RULES_FILE = Path(__file__).with_name("question_rules.json")
URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-1.13.0"
_LOCAL_ENV = Path(__file__).resolve().parents[3] / "typesafe_difficulty" / ".env"
WORKERS = 8

# ask(state, questions) -> {name: p_true}; tests swap in a fake.
Ask = Callable[[dict, dict], dict]


_override: Optional[Ask] = None


def set_ask(fn: Optional[Ask]) -> None:
    """Swap the Jev call (tests use a scripted fake; None = the real one)."""
    global _override
    _override = fn


def rules() -> list[dict]:
    return json.loads(RULES_FILE.read_text(encoding="utf-8"))["rules"]


def _settings():
    try:
        from app.config import settings
        return settings
    except Exception:  # the kit has no app.config
        return None


def api_key() -> str:
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    s = _settings()
    if not key and s is not None:
        key = (getattr(s, "typesafe_api_key", "") or "").strip()
    if not key and _LOCAL_ENV.exists():
        for line in _LOCAL_ENV.read_text(encoding="utf-8").splitlines():
            if line.startswith("TYPESAFE_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    return key


def _model() -> str:
    s = _settings()
    return os.environ.get("TYPESAFE_MODEL") or (getattr(s, "typesafe_model", "") if s else "") or DEFAULT_MODEL


def _post(url: str, key: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {key}"} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def http_ask(key: str) -> Ask:
    """Jev, falling back to Kev (settings.kev_base_url) like grade/jev.py."""
    model = _model()
    s = _settings()
    kev = (getattr(s, "kev_base_url", "") or "").rstrip("/") if s else ""

    def ask(state: dict, questions: dict) -> dict:
        payload = {"model": model, "state": state, "questions": questions}
        try:
            body = _post(URL, key, payload, 30)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if not kev:
                raise RuntimeError(f"Jev unavailable: {exc}") from exc
            body = _post(kev + "/v1/systemone", getattr(s, "kev_api_key", ""), payload, 60)
        answers = body.get("answers") or {}
        return {n: float(a["noul"]) for n, a in answers.items() if isinstance(a, dict) and "noul" in a}
    return ask


def _cache_dir() -> Path:
    return Path(os.environ.get("DD_QQ_CACHE") or Path.home() / ".cache" / "dd-question-quality")


def _cached(ask: Ask, model: str) -> Ask:
    def wrapped(state: dict, questions: dict) -> dict:
        blob = json.dumps({"m": model, "s": state, "q": questions}, sort_keys=True, ensure_ascii=False)
        f = _cache_dir() / (hashlib.sha1(blob.encode("utf-8")).hexdigest() + ".json")
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        got = ask(state, questions)
        if set(got) >= set(questions):  # never cache a partial answer
            try:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(got), encoding="utf-8")
            except OSError:
                pass
        return got
    return wrapped


# --- code rules ---------------------------------------------------------------

def _fmt(q: dict) -> str:
    return q.get("format", "free")


def _code(rule: dict, q: dict) -> str:
    """Why `q` breaks a code rule ("" = it does not)."""
    check = rule["check"]
    if check == "format":
        return f"format {_fmt(q)!r}" if _fmt(q) in rule["refused"] else ""
    if check == "demand":
        return f"demand {q.get('demand')!r}" if q.get("demand") in rule["refused"] else ""
    if check == "expectations":
        n = len([e for e in q.get("expectations", []) if str(e).strip()])
        return f"{n} expectations" if not rule["min"] <= n <= rule["max"] else ""
    if check == "bare":
        return question_shape.bare(q.get("prompt", ""))
    if check == "staged":
        # staged_rules on the pack's own model (lazy: pack imports nothing from here, and
        # the stdlib-only course kit never reaches this branch); each step's segment is
        # checked against its concept's segments in pack.problems.
        from app.concept_tutor.pack import Question
        try:
            m = Question.model_validate(q)
        except ValueError as e:
            return f"not a valid staged question ({str(e).splitlines()[0]})"
        # No pack here: each concept's segments are the ones its parts name, the concepts the
        # ones they name, so only the item's shape is checked (pack.problems checks the rest).
        segs: dict[str, set] = {}
        cids = set(m.targets)
        for p in (x for x in m.parts if not isinstance(x, str)):
            cid = p.concept or (m.targets[0] if m.targets else "")
            cids.add(cid)
            own = segs.setdefault(cid, {""})
            own.add(p.segment)
            for ln in (ln for r in p.routes for ln in r.lines):
                own.add(ln.segment)   # proof_rules checks a line's segment against its PART's concept
                cids.add(ln.concept)
        return "; ".join(staged_rules.problems(m, segs, cids))
    if check in _COURSE:   # course-scope: judge() hands these the whole course
        return ""
    raise ValueError(f"question_rules.json: rule {rule['id']} has unknown check {check!r}")


def _applies(rule: dict, q: dict) -> bool:
    if rule.get("parts") and not _string_parts(q):
        return False   # a rule about sub-questions judges only questions that have them
    if rule.get("skip_parts") and _string_parts(q):
        return False   # its own fix is `parts` (asked one per turn), so a question that has them passes
    return "formats" not in rule or _fmt(q) in rule["formats"]


def _string_parts(q: dict) -> list[str]:
    parts = q.get("parts")
    return [p for p in parts if isinstance(p, str)] if isinstance(parts, list) else []


# --- course-scope code rules (a question judged against its course) -----------
# Seth, 2026-11-04: a contributed course shipped seven ablation "chains" stamped
# from one template: the same sentences, the same three generic expectations and
# five identical parts on every concept. Each question passed every per-question
# rule; only the course as a whole shows the stamp.

_PUNCT = re.compile(r"[\s，。；;,.!?！？：:、“”\"'‘’（）()「」【】\[\]—-]+")


def _norm(text) -> str:
    return _PUNCT.sub("", str(text)).lower()


# Not the prompt: a case set (one vignette, several asks) legitimately repeats its
# scenario; the stamp shows in an answer key or steps that fit any question.
_FIELDS = (("expectations", lambda x: [e for e in x.get("expectations", []) if str(e).strip()]),
           ("parts", _string_parts))


def _grams(text) -> frozenset:
    t = _norm(text)
    return frozenset(t[i:i + 3] for i in range(max(len(t) - 2, 1)))


class Course:
    """The course a question is judged against: its questions, and for each
    field the questions each normalised piece of text appears in (built once).
    Parts are also kept as trigram sets: a template that swaps the concept's
    name into the same sentence is still the same step."""

    def __init__(self, qs: list[dict]):
        self.qs = qs
        self.pos = {id(x): i for i, x in enumerate(qs)}
        self.seen: dict[str, dict[str, set]] = {}
        for name, items in _FIELDS:
            index = self.seen[name] = {}
            for i, other in enumerate(qs):
                for it in items(other):
                    index.setdefault(_norm(it), set()).add(i)
        self.part_grams = [(i, _grams(x)) for i, other in enumerate(qs) for x in _string_parts(other)]
        self.by_target: dict[str, list[int]] = {}   # questions WITHOUT parts, by concept
        for i, other in enumerate(qs):
            if not other.get("parts"):
                for t in other.get("targets", []):
                    self.by_target.setdefault(t, []).append(i)

    def near(self, part: str, me: int, alike: float) -> set:
        """Questions other than `me` with a part at least `alike` similar (trigram Jaccard)."""
        g = _grams(part)
        return {i for i, h in self.part_grams if i != me and len(g & h) >= alike * len(g | h)}


def _template(rule: dict, q: dict, course: Course) -> str:
    """Why `q` is mostly text it shares verbatim with `min_questions`+ questions of its
    course ("" = it is not): its expectations or its parts, by count, each held to
    `max_shared`."""
    n, cap = rule["min_questions"], rule["max_shared"]
    out = []
    for name, items in _FIELDS:
        mine = items(q)
        if not mine:
            continue
        seen = course.seen[name]
        if name == "parts":
            me = course.pos.get(id(q), -1)
            shared = [it for it in mine if len(course.near(it, me, rule["alike"]) | {me}) >= n]
        else:
            shared = [it for it in mine if len(seen.get(_norm(it), ())) >= n]
        share = len(shared) / len(mine)
        if share > cap:
            out.append(f"{share:.0%} of its {name} repeated in {n}+ questions of the course (e.g. {str(shared[0])[:60]!r})")
    return "; ".join(out)


def _scaffold(rule: dict, q: dict, course: Course) -> str:
    """Why multi-part `q` has no smaller question under it ("" = it has one): some
    question of the course without parts must share one of its targets."""
    if len(_string_parts(q)) < rule["min_parts"]:
        return ""
    targets = set(q.get("targets", []))
    if any(course.by_target.get(t) for t in targets):
        return ""
    return f"{len(_string_parts(q))}-part question with no single-step question on {sorted(targets) or 'its concept'}"


_COURSE = {"template": _template, "scaffold": _scaffold}


# --- Jev rules ----------------------------------------------------------------

def _state(q: dict, spec: dict, passages: bool, parts: bool = False) -> dict:
    state = {"course_language": spec.get("course", {}).get("language") or "en",
             "question_format": _fmt(q), "demand": q.get("demand", ""),
             "prompt": q.get("prompt", ""), "reference_answer": q.get("reference", ""),
             "expectations": q.get("expectations", [])}
    if _fmt(q) == "mc":
        state["options"] = [{"text": o.get("text", ""), "correct": bool(o.get("correct"))} for o in q.get("options", [])]
    if parts:
        state["parts"] = _string_parts(q)
    if passages:
        texts = {p["id"]: p["text"] for p in spec.get("passages", [])}
        concepts = {c["id"]: c for c in spec.get("concepts", [])}
        pids = [pid for t in q.get("targets", []) for pid in concepts.get(t, {}).get("passages", [])]
        # every passage of every target: a cut would judge textbase without the passage it paraphrases
        state["source_passages"] = [texts[p] for p in dict.fromkeys(pids) if p in texts]
    return state


def step_states(q: dict, spec: dict, passages: bool = False) -> list[tuple[int, dict]]:
    """(step number, state) per step of a staged question, in the fields its rules name:
    the scenario, the step prompt the learner sees, and the step's answer (a code
    step's model code when it has no solution text). `passages` = with the item's
    source passages, as _state gives a whole question."""
    src = _state(q, spec, True)["source_passages"] if passages else None
    out = []
    for i, p in enumerate((p for p in q.get("parts", []) if isinstance(p, dict)), 1):
        blanks = [{"blank": b.get("id", ""), "answer": next((o.get("text", "") for o in b.get("options", [])
                                                             if o.get("correct")), "")} for b in p.get("blanks", [])]
        out.append((i, {"course_language": spec.get("course", {}).get("language") or "en",
                        "question_format": "staged", "step_kind": p.get("kind", "select"),
                        "scenario": q.get("prompt", ""), "step_prompt": p.get("text", ""),
                        "answer": blanks or [o.get("text", "") for o in p.get("options", []) if o.get("correct")]
                        or p.get("solution", "") or p.get("code", "")}
                    | ({"source_passages": src} if passages else {})))
    return out


def _noul(rule: dict) -> dict:
    return {"type": "noul", "instructions": rule["ask"], "criteria": {"true": rule["true"], "false": rule["false"]}}


def _fails(rule: dict, p: float) -> bool:
    return p >= rule["threshold"] if rule["fail_if"] == "true" else p < rule["threshold"]


def judge(spec: dict, ask: Optional[Ask] = None, only: Optional[set] = None,
          strict: bool = False, rules_only: Optional[set] = None) -> dict:
    """{"errors": [...], "warnings": [...], "scores": {qid: {rule: p}}} for the
    course's questions (`only` = these question ids, `rules_only` = these rule
    ids). `strict` = no key is an error, not a warning (publish: the server must
    never skip the Jev rules). A course's exemptions and shrink-only baseline:
    question_rules_courses.py (absent in the public kit: none apply there)."""
    try:
        from app.concept_tutor import question_rules_courses as RC
        standing = RC.load()
    except ImportError:
        RC = standing = None
    cid = (spec.get("course") or {}).get("id")
    all_rules = [r for r in rules() if (rules_only is None or r["id"] in rules_only)
                 and not (RC and RC.exempt(r["id"], cid, standing))]
    qs = [q for q in spec.get("questions", []) if only is None or q.get("id") in only]
    errors: list[str] = []
    course = Course(spec.get("questions", []))   # course-scope rules compare against all of them
    for q in qs:
        for r in (r for r in all_rules if r["kind"] == "code" and _applies(r, q)):
            why = _COURSE[r["check"]](r, q, course) if r["check"] in _COURSE else _code(r, q)
            if why:
                errors.append(f"question {q.get('id')}: [{r['id']}] {why}: {r['message']}")

    jev_rules = [r for r in all_rules if r["kind"] == "jev"]
    # One Jev request per (question, passages-or-not, parts-or-not) state; every rule
    # names its own judgement in its instructions (the positional trap, grade/jev.py).
    # Only rules marked `parts` see the sub-questions, so adding them changes no other
    # rule's state (nor its cached answer).
    jobs = []
    for q in qs:
        for with_passages, with_parts in ((False, False), (True, False), (False, True), (True, True)):
            group = {r["id"]: _noul(r) for r in jev_rules if _applies(r, q)
                     and bool(r.get("passages")) == with_passages and bool(r.get("parts")) == with_parts}
            if group and _fmt(q) == "staged":   # the staged rules judge ONE step: each step is its own state
                jobs += [(f"{q.get('id')} step {i}", st, group) for i, st in step_states(q, spec, with_passages)]
            elif group:
                jobs.append((q.get("id"), _state(q, spec, with_passages, with_parts), group))

    got = run_jev(jobs, {r["id"]: r for r in jev_rules}, "question", ask=ask, strict=strict)
    errors, warnings = errors + got["errors"], list(got["warnings"])
    if RC:
        errors, known = RC.baselined(cid, {r["id"]: r for r in jev_rules}, qs, spec.get("questions", []),
                                     got["scores"], errors, _fails, standing, _applies,
                                     set(only) if only is not None else None)
        warnings += known
    return {"errors": errors, "warnings": warnings, "scores": got["scores"]}


def run_jev(jobs: list, by_id: dict, what: str, ask: Optional[Ask] = None,
            strict: bool = False) -> dict:
    """Ask Jev every (item id, state, {rule id: noul}) job; one request per job.
    Shared by question_quality.judge and lesson_quality.judge (one gate, one
    failure policy): no key = warning (error under `strict`), an unanswered or
    non-probability rule = error, a failed rule = error naming `what` + item id."""
    errors: list[str] = []
    scores: dict[str, dict[str, float]] = {}
    ask = ask or _override
    if ask is None and jobs:
        key = api_key()
        if not key:
            names = ", ".join(dict.fromkeys(n for _, _, group in jobs for n in group))
            why = f"Jev {what}-quality rules ({names}) did not run: no TypeSafe key here."
            if strict:
                return {"errors": [why + " Publish refuses a course whose rules did not run."],
                        "scores": scores, "warnings": []}
            return {"errors": [], "scores": scores, "warnings": [why + " The server runs them on publish."]}
        ask = _cached(http_ask(key), _model())

    down = threading.Event()  # breaker: once Jev is unreachable, skip the wait

    def run(job):
        item, state, group = job
        if down.is_set():
            return item, group, {}, "Jev unreachable earlier in this check"
        try:
            return item, group, ask(state, group), ""
        except Exception as exc:
            down.set()
            return item, group, {}, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for item, group, got, err in pool.map(run, jobs):
            for name in group:
                if name not in got:
                    errors.append(f"{what} {item}: [{name}] Jev did not answer ({err or 'missing'}); "
                                  f"a rule that did not run never passes a {what}")
                    continue
                p = got[name]
                if not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
                    errors.append(f"{what} {item}: [{name}] Jev answered {p!r}, not a probability; "
                                  f"a rule that did not run never passes a {what}")
                    continue
                scores.setdefault(item, {})[name] = round(p, 3)
                if _fails(by_id[name], p):
                    errors.append(f"{what} {item}: [{name}] p={p:.2f}: {by_id[name]['message']}")
    return {"errors": errors, "warnings": [], "scores": scores}
