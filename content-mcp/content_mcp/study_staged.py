"""Multi-part (staged) Study questions: the parts `study_question_add` writes.

A staged question (backend pack.Question format "staged", SPEC_STAGED_ITEMS.md)
is one scenario answered a PART at a time; each part is its own answer type:

    select  a value to solve for: inline dropdowns `[[id]]` in the text (blanks)
    mc      a statement or method to judge: one of >= 3 options
    code    a function the learner writes and runs against tests
    free    a written answer, graded against the part's solution
    proof / rubric   written on paper, then marked line by line (routes)

The author writes the content; the ids the pack model demands are filled in
here (option ids a, b, c…; a part's concept gets the course prefix). The rules
themselves are the backend's (staged_rules via study_check), never restated
here: this module only shapes the data and refuses what is not a part at all.
"""

from __future__ import annotations

KINDS = ("select", "mc", "code", "free", "proof", "rubric")


def _options(opts, where: str) -> list[dict]:
    if not isinstance(opts, list) or not all(isinstance(o, dict) and str(o.get("text", "")).strip() for o in opts):
        raise ValueError(f"{where}: options = [{{text, correct, why}}], each with its text.")
    if any(not isinstance(o.get("correct", False), bool) for o in opts):
        raise ValueError(f"{where}: `correct` is true or false (a JSON boolean, not a string).")
    taken = {str(o["id"]) for o in opts if o.get("id")}      # an author's own ids are kept; the rest fill around them
    free = (c for c in "abcdefghijklmnopqrstuvwxyz" if c not in taken)
    out = []
    for o in opts:
        row = {"id": str(o.get("id") or next(free)), "text": o["text"], "correct": o.get("correct", False),
               "why": o.get("why") or ("Correct." if o.get("correct") else "")}
        for key in ("misconception", "images"):
            if o.get(key):
                row[key] = o[key]
        out.append(row)
    return out


# What belongs to which kind: a field on the wrong kind is refused by name here,
# never dropped (dropping it would hide the mistake from study_check).
OWN = {"blanks": ("select",), "options": ("mc",), "routes": ("proof", "rubric"),
       "starter": ("code",), "setup": ("code",), "code": ("code",), "tests": ("code",)}
MAX_PARTS, MAX_BLANKS = 20, 16   # the answer API takes 16 picks a step; 20 parts is already an hour


def _routes(routes, ref) -> list:
    """Proof / rubric routes as written, a line's `concept` given the course prefix like a part's."""
    out = []
    for r in routes:
        r = dict(r) if isinstance(r, dict) else r
        if isinstance(r, dict) and isinstance(r.get("lines"), list):
            r["lines"] = [{**ln, "concept": ref(ln["concept"])} if isinstance(ln, dict) and ln.get("concept") else ln
                          for ln in r["lines"]]
        out.append(r)
    return out


def part(raw, n: int, ref) -> dict:
    """One authored part → a pack.Part dict. `ref` = study._ref bound to the course."""
    where = f"part {n}"
    if not isinstance(raw, dict) or not str(raw.get("text") or "").strip():
        raise ValueError(f"{where}: a staged part is an object with its `text` (the ask) and `kind`.")
    kind = raw.get("kind", "select")
    if kind not in KINDS:
        raise ValueError(f"{where}: kind must be one of {KINDS}")
    for key, kinds in OWN.items():
        if raw.get(key) and kind not in kinds:
            raise ValueError(f"{where}: `{key}` belongs to a {' / '.join(kinds)} part, not a {kind} part.")
    out = {"text": raw["text"], "kind": kind, "solution": raw.get("solution") or ""}
    if kind == "select":
        blanks = raw.get("blanks")
        if not isinstance(blanks, list) or not blanks or not all(isinstance(b, dict) and b.get("id") for b in blanks):
            raise ValueError(f"{where}: a select part needs blanks = [{{id, options}}], one per [[id]] in its text.")
        if len(blanks) > MAX_BLANKS:
            raise ValueError(f"{where}: {len(blanks)} blanks; a part takes {MAX_BLANKS} at most. Split it.")
        out["blanks"] = [{"id": str(b["id"]), "options": _options(b.get("options"), f"{where} blank {b['id']}")}
                         for b in blanks]
    elif kind == "mc":
        out["options"] = _options(raw.get("options"), where)
    elif kind == "code":
        tests = raw.get("tests")
        if not isinstance(tests, list) or not all(isinstance(t, dict) for t in tests):
            raise ValueError(f"{where}: a code part needs tests = [{{call, expect, mistakes?}}].")
        out.update(starter=raw.get("starter") or "", setup=raw.get("setup") or "", code=raw.get("code") or "",
                   tests=[{"call": str(t.get("call", "")), "expect": str(t.get("expect", "")),
                           **({"mistakes": t["mistakes"]} if t.get("mistakes") else {})} for t in tests])
    elif kind in ("proof", "rubric"):
        if not isinstance(raw.get("routes"), list) or not raw["routes"]:
            raise ValueError(f"{where}: a {kind} part needs routes = [{{name, lines: [{{tex | text, reason, given?}}]}}].")
        out["routes"] = _routes(raw["routes"], ref)
    if raw.get("concept"):
        out["concept"] = ref(raw["concept"])
    for key in ("segment", "facet"):
        if raw.get(key):
            out[key] = raw[key]
    return out


def parts(raw, ref) -> list[dict]:
    # One part is a question only when it is CODE: a lone coding exercise. Any other
    # single part is an ordinary free / mc question and is written as one.
    lone = isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict) and raw[0].get("kind") == "code"
    if not isinstance(raw, list) or (len(raw) < 2 and not lone):
        raise ValueError("A staged question needs `parts`: a list of 2 or more part objects, or ONE code part "
                         "(study_staged_guide).")
    if len(raw) > MAX_PARTS:
        raise ValueError(f"{len(raw)} parts; a staged question takes {MAX_PARTS} at most. Split it into two questions.")
    return [part(p, i, ref) for i, p in enumerate(raw, 1)]


def reference(ps: list[dict]) -> str:
    """The whole worked chain, when the author gave none: the parts' solutions in order."""
    return "\n\n".join(f"({i}) {p['solution']}" for i, p in enumerate(ps, 1) if p.get("solution"))


EXAMPLE = {
    "format": "staged", "kind": "content", "demand": "apply", "targets": ["sample-mean"],
    "prompt": "A shop records how many coffees it sold on four mornings: 12, 15, 9 and 16. "
              "Work through the parts in order; each one uses the same four numbers.",
    "parts": [
        {"kind": "select", "text": "The total number of coffees sold over the four mornings $= $ [[t]]",
         "blanks": [{"id": "t", "options": [
             {"text": "52", "correct": True},
             {"text": "43", "why": "One morning (the 9) was left out: all four values are added."},
             {"text": "13", "why": "That is the average, not the total."}]}],
         "solution": "The total adds every morning once, because each morning is one observation. "
                     "$$12 + 15 + 9 + 16 = 52$$"},
        {"kind": "mc", "text": "A fifth morning sells 13 coffees. What happens to the average?",
         "options": [
             {"text": "It stays the same", "correct": True},
             {"text": "It rises", "why": "A value equal to the average pulls it nowhere; only a larger one raises it."},
             {"text": "It falls", "why": "A value equal to the average pulls it nowhere; only a smaller one lowers it."}],
         "solution": "The average of the four mornings is 13, and adding a value equal to the average "
                     "leaves it where it was. $$\\frac{52 + 13}{5} = 13$$"},
        {"kind": "code", "text": "Write `mean(xs)`: the average of a list of numbers.",
         "starter": "def mean(xs):\n    ...\n",
         "code": "def mean(xs):\n    return sum(xs) / len(xs)\n",
         "tests": [
             {"call": "mean([12, 15, 9, 16])", "expect": "13",
              "mistakes": {"52": "That is the total: divide it by how many values there are."}},
             {"call": "mean([2, 3])", "expect": "2.5"}],
         "solution": "The total of the list divided by how many values it holds gives the average, "
                     "so one sum and one length are all the function needs."},
        {"kind": "free", "facet": "explain",
         "text": "One morning's count is replaced by 60 because of a street festival. Explain why the "
                 "average no longer describes a usual morning.",
         "solution": "Every value has equal weight in the average, so one very large value drags the total "
                     "up and the average with it. Three of the four mornings now sit well below the average, "
                     "so it describes none of them."},
    ],
}

GUIDE = {
    "what": "A multi-part (staged) question: one scenario in `prompt`, answered one part at a time. "
            "Add it with study_question_add, format 'staged', exactly one target concept.",
    "part_fields": {
        "kind": "select (default) | mc | code | free | proof | rubric",
        "text": "the part's ask. Before it is answered a part shows ONLY the quantity to find and the givens: "
                "no method name, formula, intermediate result or section tag.",
        "blanks": "select: [{id, options}]; the text holds one [[id]] per blank, in the same order.",
        "options": "mc and each blank: [{text, correct, why}]; exactly one correct; every wrong one names "
                   "its mistake in `why`. mc needs 3 or more.",
        "starter / setup / code / tests": "code: the editor's starting text; code run first (data, imports); "
                                          "the MODEL answer; 1-12 tests {call, expect, mistakes?}. `expect` is a "
                                          "Python expression written as the learner will see it (floats to 3 "
                                          "decimals). `mistakes` maps a wrong shown value to its named mistake.",
        "solution": "every part: shown once the part locks. select/mc: why the method applies in words (8+), "
                    "then each move in display LaTeX ($$...$$). code: 8+ words on why the model code works. "
                    "free: the model answer the grader compares against, 8+ words.",
        "concept": "optional: another concept of THIS course the part measures (default: the question's target). "
                   "A short id is this course's.",
        "facet": "optional: do | explain, when the part measures the other one than its kind's default.",
        "segment": "the lesson segment (its id inside the part's concept) the solution links to. Required when "
                   "that concept's lesson has segments; leave it out when it has none.",
        "routes": "proof: [{name, lines: [{tex or text, reason, given?}]}], one route per way to prove it, line 1 "
                  "the Given row. rubric: exactly ONE route whose lines are the points a written answer must "
                  "make (text only; no Given row or reasons needed).",
        "option fields": "id is filled in (a, b, c…) unless given; `correct` is a JSON boolean; `misconception` = "
                         "the full id of a misconception of the measured concept (e.g. '<course>.<concept>.m1').",
        "a lone coding exercise": "format 'code' on study_question_add = ONE code part and nothing else: "
                                  "{format: 'code', prompt (the task, with what the function takes and returns), "
                                  "targets: [one concept], starter, code, tests, setup?, solution?}. It is stored "
                                  "as a staged question with a single code part and checked the same way.",
        "limits": "2-20 parts (or 1 code part); 16 blanks a part; 1-12 tests a code part; a code part must finish in 20 s.",
    },
    "choosing_a_kind": [
        "A part that solves for a value is a select (dropdown in the equation); a part that judges a "
        "statement or method is mc.",
        "A part that asks for reasoning in words is free, never mc.",
        "A code part only where writing the function IS the skill; study_check runs its model code against "
        "its own tests and refuses a starter that already passes. It runs with the content python's own "
        "packages: a setup that imports numpy needs numpy installed there.",
        "proof and rubric parts are self-marked by the learner. Use proof for proofs; prefer a free part to a "
        "rubric part wherever the answer can be typed, since a free part is graded.",
        "Each part is one ask. Order them so understanding comes before judgement.",
    ],
    "example": EXAMPLE,
    "then": "study_check: the staged rules, the question rules (study_rules) and the code parts all run there.",
}
