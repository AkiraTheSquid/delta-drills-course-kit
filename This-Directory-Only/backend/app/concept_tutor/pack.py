"""Content packs: the concepts, verbatim passages and banked questions the tutor teaches.

A pack is a folder under `app/data/concept_packs/<pack_id>/` (server-only, because
it holds reference answers):

    pack.json        {id, title, version, vetted, course, sources: [Source], sections: [Section]}
    concepts.json    [Concept]
    edges.json       [Edge]
    passages.json    [Passage]
    questions.json   [Question]

Two kinds of concept node share one graph:
  * `conceptual`: free-text questions, graded by Jev (grade/).
  * `math`: multiple-choice questions, graded deterministically; Jev is never
    called for them.

A `label` question is an image-occlusion card (Anki's "hide all, guess one"):
a pack `Diagram` with every label painted over and one box highlighted; the
learner types what it hides, graded deterministically against `reference` +
`answers` (grade/label.py), never by Jev. The images are server-only files in
`<pack>/diagrams/` (`<id>.webp`, and `<id>.masked.webp` with every box painted).

Concept ids that also exist in `lessons/kc_registry.json` (the Delta Drills
course's `deltadrills.*` chain) are the SAME concept: the pack extends that
graph instead of forking it. The procedural pipeline never reads a pack, so a
pack-only concept cannot leak into the frontier, XP or course mix
(docs/spec-conceptual-tutor.md §5).

Passages are verbatim. The runtime trusts the pack; the offline gate
`scripts/concept_packs/check_pack.py` proves each passage is an exact
substring of its source file before a pack is marked vetted.
"""

from __future__ import annotations

import math
import json
import re
import threading
from collections import Counter
from pathlib import Path
from typing import ClassVar, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_serializer, model_validator

from app.concept_tutor import proof_rules, staged_rules
from app.concept_tutor.lesson_rules import bare_maths, lesson_problems, lesson_text  # noqa: F401 (re-exported)

PACKS_DIR = Path(__file__).resolve().parent.parent / "data" / "concept_packs"
# Broad diagnostic questions (Seth, 2026-10-06: "a lot of the concepts at once");
# explore.ranked scores every right/wrong outcome, 2^6 = 64 at most.
MAX_COMBINED = 6
# A CASE (a combined question with its own clock, `Question.seconds`): one
# clinical case written up in full, graded on every concept it touches
# (Seth, 2026-10-10: the CCS cases, "one question connects to a crap ton of
# different concepts"). explore.ranked samples its outcomes past MAX_COMBINED.
MAX_CASE = 40

# predict + diagnose (2026-10-26): Graesser & Person's causal-consequence questions
# and "diagnose a flawed explanation" (question_quality.py, question_rules.json).
Demand = Literal["recall", "explain", "contrast", "apply", "evaluate", "relate", "predict", "diagnose"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Late(_M):
    """A model that gained fields after course receipts were stamped
    (SPEC_ONE_COURSE_MODEL pass 1, 2026-11-19). A `late_fields` field is
    dumped only when it differs from its default, so every existing pack
    dumps byte-identically: Jev's recipe requests stay the same bytes and
    their receipts are re-stamped by reuse, not re-asked."""
    late_fields: ClassVar[frozenset] = frozenset()

    @model_serializer(mode="wrap")
    def _omit_unused_late_fields(self, handler):
        out = handler(self)
        if isinstance(out, dict):
            for name in self.late_fields:
                if name in out and getattr(self, name) == type(self).model_fields[name].default:
                    del out[name]
        return out


class Source(_M):
    id: str
    title: str
    authors: str
    year: int
    venue: str = ""
    url: Optional[str] = None
    # Repo-relative file the passages are checked against (PDF, HTML, .py, .md).
    path: str
    kind: Literal["paper", "post", "app-source", "doc"] = "paper"
    license: str = ""     # reuse terms, shown with the citation (a public course must say)


class Section(_Late):
    """A colour-coded part of the course. Concepts name theirs in `section`;
    the Courses tab, the Study cards and the course graph all paint by it.
    `topic` / `subtopic_key`: a coding lesson's (ma-00, np-1 ...) bank topic and
    subtopic key, which the drill picker and BKT still key on."""
    late_fields: ClassVar[frozenset] = frozenset({"topic", "subtopic_key"})
    id: str
    title: str
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    topic: str = ""
    subtopic_key: str = ""


class Unit(_M):
    """A part of a course, switched on or off for practice on its own
    (planner.active_concepts; Seth, 2026-10-07: the biology course's class unit
    and its DAT unit). A set of the course's sections; the graph and what the
    learner may see stay the whole course."""
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    title: str
    eyebrow: str = ""
    sections: list[str] = Field(min_length=1)


class Course(_M):
    """A course the Courses tab lists: a set of the pack's sections. A pack may
    hold several (Seth, 2026-10-04), each enabled for practice on its own.
    `private_to` non-empty = ONLY those emails may see it, invites or not
    (access.py); empty = the owner and the invite list."""
    id: str
    title: str
    eyebrow: str = ""
    sections: list[str] = Field(min_length=1)
    private_to: list[str] = []
    public: bool = False  # True = every signed-in learner sees it, no invite (access.py)
    # False = off for a learner who never chose their courses: they switch it
    # on, and then it is the only one on (access_router.set_course).
    default_on: bool = True
    # A page of its own: deltadrills.com/<link> opens this course alone
    # (Local_Deployed_Shared/focus-route.js). The page finds its course by this
    # slug through /access, so no static file names a private course.
    link: str = Field(default="", pattern=r"^([a-z0-9]+(-[a-z0-9]+)*)?$", max_length=60)
    # Study's review clock: seconds to read the feedback before the next
    # question, by format ({"mc": 60, "free": 120}); empty = page defaults. In the
    # pack, not the page, so no static file names a private course (study_meter.js).
    review: dict[Literal["mc", "free"], int] = {}
    # Study's ANSWER clock: seconds to answer a question, by format; empty = the
    # page's default (study_meter.js ALLOW, MC 120 s). A case keeps its own (Question.seconds).
    answer: dict[Literal["mc", "free"], int] = {}
    # Parts switched on or off for practice on their own (Unit); [] = one whole.
    units: list[Unit] = []
    # CRAM mode (cram.py, Seth 2026-10-08: an exam tomorrow, two hours tonight):
    # its sections most important first, and the clocks while a learner crams,
    # {"answer": {"mc": s, "free": s}, "review": {...}}. Empty = no cram order.
    cram_order: list[str] = []
    cram_clock: dict[Literal["answer", "review"], dict[Literal["mc", "free"], int]] = {}
    # QUESTION BANK mode (qbank.py; Seth 2026-10-10, the Step 3 MVP):
    # each concept is an AREA, the item scheduler picks bank MC questions:
    # area by weight x weakness and the question nearest qbank.TARGET correct.
    # `area_weights` = concept id -> exam relevance (AMBOSS's % per system).
    # Model-selected lesson support is added by bank_support.py (2026-10-12).
    mode: Literal["tutor", "qbank"] = "tutor"
    area_weights: dict[str, float] = {}
    # EXAM WEIGHTS of a graph course (Seth 2026-10-23, Step 3 all systems: source
    # order taught cardiology and neurology for twelve days and never reached GI or
    # renal): section id -> its share of the exam. planner._new then teaches the
    # ready concept worth the most exam points not yet known first. Empty = source order.
    exam_weights: dict[str, float] = {}
    # CASES of another course this one asks too (Seth 2026-10-11: the cardiology
    # CCS cases are part of the Step 3 course, and still the CCS course's on
    # /step3): their targets join course_concepts, so its Study plans them and
    # its graph shows them. Their sections stay the owner's (own_concepts), so
    # a learner who may not see the owner never sees them (seen_concepts).
    cases: list[str] = []
    # False = NO LESSONS (Seth, 2026-10-12, the AISC proposal course: "just the
    # question and free answer"): a new concept opens with its question, and
    # being asked counts as taught, so its FSRS reviews still come (model.build).
    lessons: bool = True
    # Opt-in prerequisite policy: lesson display and propagated beliefs alone
    # cannot unlock dependent lessons. Existing courses retain their policy.
    prerequisite_evidence: Literal["taught", "direct"] = "taught"
    # True = answers are SPOKEN and marked for delivery (oral.py, Seth
    # 2026-10-21, a learner's QI rotation): a dictation mic in the answer box,
    # a verbatim transcript, amber marks for wordy / tangent / vague / repeat.
    oral: bool = False
    # The language the course is WRITTEN in (Seth 2026-10-24: a course in
    # Mandarin): "zh" = Simplified Chinese prompts, feedback and Ask replies;
    # quoted passages stay in their source's own language (verbatim).
    language: Literal["en", "zh"] = "en"

    @model_validator(mode="before")
    @classmethod
    def _no_diagnostic_mode(cls, data):
        """`diagnostic` ("walk" | "ranked") is no longer an option (Seth 2026-10-30:
        the ranked diagnostic only, diagnosis.py); packs and contributor courses
        written before still carry the key, so it is dropped, not refused."""
        if isinstance(data, dict) and "diagnostic" in data:
            data = {k: v for k, v in data.items() if k != "diagnostic"}
        return data


class Misconception(_M):
    id: str
    label: str            # short, shown in feedback
    description: str      # the wrong belief, fed to Jev


class Constraint(_M):
    id: str
    text: str             # what a correct account must respect
    demand: Demand = "explain"
    required: bool = False   # True = the core; a violation caps the grade


class LessonPart(_M):
    """A run of lesson text. `quote` = the source's own words, VERBATIM from the
    block's passage (problems() checks it); the rest is written to join them."""
    text: str = Field(min_length=1)
    quote: bool = False


class LessonBlock(_Late):
    """One block of an authored lesson (Seth, 2026-10-11): mostly the source's
    words, joined by connecting text so it reads as one lesson, not quotes.
    `passage` = the passage the quoted parts come from; the lesson shows it as
    a source pill that opens the original text.

    kind "markdown" (2026-11-19, SPEC_ONE_COURSE_MODEL pass 1): one run of
    markdown in `parts[0]`, LaTeX and code fences inside, the way a coding
    lesson's KP page is written; `role` "watch_out" marks its Watch out run."""
    late_fields: ClassVar[frozenset] = frozenset({"role"})
    kind: Literal["heading", "para", "list", "image", "markdown"]
    parts: list[LessonPart] = []          # heading, para, markdown, and an image's caption
    items: list[list[LessonPart]] = []    # list: one bullet each
    passage: str = ""
    src: str = ""                         # image: an https URL
    segment: str = ""                     # the Concept.segments id it explains ("" = no segments)
    role: Literal["", "watch_out"] = ""


class ExampleStep(_M):
    """One move in a worked example and the reason it is the right move."""
    text: str = Field(min_length=1)
    why: str = Field(min_length=1)


class WorkedExample(_Late):
    """A worked example after the lesson: a problem, the plan (which idea applies
    and why), each step with its reason, the answer. A bare answer teaches nothing
    (Seth, 2026-10-11), so plan and every why are required.

    kind "case" (Seth, 2026-11-09) is for a conceptual idea, where a step table
    is fake sequence (nothing is computed, so step 2 never depends on step 1):
    the case in `problem`, the `question` it asks, the `answer`, `why` it holds
    (naming the idea), and a `contrast` case that changes one feature and says
    what that does to the verdict. A case example has no plan or steps.

    kind "markdown" (2026-11-19, a coding lesson's worked example): the whole
    example as markdown in `problem` and `code` the runnable cell it opens in
    the editor; no plan, steps, case fields or answer."""
    late_fields: ClassVar[frozenset] = frozenset({"code"})
    title: str
    problem: str
    kind: Literal["steps", "case", "markdown"] = "steps"
    plan: str = ""
    steps: list[ExampleStep] = []
    question: str = ""
    why: str = ""
    contrast: str = ""
    answer: str
    segment: str = ""     # the Concept.segments id it works ("" = no segments)
    code: str = ""        # markdown kind only: the example's runnable cell

    @model_validator(mode="after")
    def _shape(self):
        if self.kind == "markdown":
            if self.plan or self.steps or self.question or self.why or self.contrast or self.answer:
                raise ValueError(f"markdown example {self.title!r}: the markdown is the example; "
                                 "no plan, steps, case fields or answer")
            return self
        if self.code:
            raise ValueError(f"worked example {self.title!r}: `code` belongs to a markdown example")
        if self.kind == "case":
            missing = [k for k in ("question", "why", "contrast", "answer") if not getattr(self, k).strip()]
            if missing or self.plan or self.steps:
                raise ValueError(f"case example {self.title!r}: needs question, why, contrast and answer, "
                                 f"and no plan or steps (missing {missing})")
        elif not self.plan.strip() or not self.steps or self.question or self.why or self.contrast:
            raise ValueError(f"worked example {self.title!r}: needs a plan and at least one step, "
                             "and no case fields (question/why/contrast)")
        return self


class Segment(_M):
    """One idea of a lesson, taught on its own (Seth 2026-11-02, Math Academy's
    shape; the drills' KP segments): its explanation blocks, its ONE worked
    example and its >= 2 questions (easy, then harder) carry this id in their
    `segment`. Study shows one segment per lesson turn, asks its questions,
    then the next; the concept's untagged questions are the mixed ones after
    the last segment (lesson_segments.py). One concept, one mastery estimate."""
    id: str
    title: str


class Introduces(_M):
    """A term, code function or maths operator a concept TEACHES (taught-before-used,
    term_prereqs.py). A detected symbol key (`Tensor.shape`) needs no pattern."""
    term: str = Field(min_length=1)
    pattern: str = ""


class Concept(_Late):
    late_fields: ClassVar[frozenset] = frozenset({"introduces", "supporting"})
    id: str
    title: str
    # "code": a coding course's concept (app/course_model/code.py); its drills are format "code".
    kind: Literal["conceptual", "math", "code"] = "conceptual"
    aliases: list[str] = Field(min_length=1)
    definition: str
    intro: str            # 1-2 sentences shown above the lesson's passages
    constraints: list[Constraint] = []
    misconceptions: list[Misconception] = []
    # Non-empty in a pack that declares sources (Pack._passages_when_sourced); a
    # course with no sources, like the coding courses, quotes none (Seth 2026-11-14).
    passages: list[str] = []
    prereqs: dict[str, float] = {}
    order: int
    procedural_kcs: list[str] = []
    section: str = ""     # a Pack.sections id; "" only in a pack with no sections
    figures: list[str] = []   # Pack.figures ids, shown in the lesson above the passages
    diagrams: list[str] = []  # Pack.diagrams ids: the labelled picture, shown in the lesson
    # An authored lesson (LessonBlock): when present it is the lesson, and the
    # passages are its sources (shown from its pills, not as cards).
    lesson: list[LessonBlock] = []
    examples: list[WorkedExample] = []    # shown after the lesson
    segments: list[Segment] = []          # [] = the whole lesson at once
    introduces: list[Introduces] = []     # what it teaches (a coding KP's `new_syntax`)
    supporting: list[str] = []            # concepts its lesson leans on with no prereq edge (KP `supporting_kcs`)


class Edge(_M):
    a: str
    b: str
    type: Literal["contrasts", "is-a", "causes", "mitigates", "evidence-for",
                  "example-of", "explains", "depends-on"]
    relation_constraints: list[str] = []
    note: str = ""


class Passage(_M):
    id: str
    source: str
    locator: str          # "§General Discussion, ¶1"
    text: str             # VERBATIM, ≤ ~220 words


class Option(_M):
    id: str
    text: str
    correct: bool = False
    why: str              # shown after the answer
    misconception: Optional[str] = None
    images: list[str] = []  # a bank option's explanation pictures (https), shown with `why` after the answer


class CaseRow(_M):
    """One line of a case's answer key as the CCS review shows it (Seth 2026-10-11,
    "that format"): its section, level and kind. DISPLAY ONLY: grade/case.py and
    case_key read `reference`; voice.case_feedback colours these by the grade."""
    section: Literal["diagnostic", "treatment", "preventive"]
    kind: Literal["order", "avoid", "optional"]
    level: Literal["Critical", "High", "Moderate", "Low", "Minor", ""] = ""
    order: str
    reason: str
    target: str = ""    # kind "order": the target it grades


class SettingStep(_M):
    at: str = ""        # the key's simulated time, "0 Days, 06 Hours, 00 Minutes"
    places: str         # "Intensive Care Unit or Inpatient Unit"
    reason: str = ""


class CaseSetting(_M):
    """Where a case's patient belongs: where it opens, the key's correct
    location(s) at each graded time, and its sequencing advice. Display only."""
    start: str = ""
    steps: list[SettingStep] = []
    sequence: list[str] = []


class Blank(_M):
    """An inline dropdown `[[id]]` in a staged Part's text (staged.py)."""
    id: str = Field(pattern=r"^[a-z0-9]{1,8}$")
    options: list[Option]


class CodeTest(_M):
    """One test of a staged code part: `call` is evaluated after the learner's
    code and shown as written; it passes when it equals `expect` (a Python
    expression, floats compared with a tolerance). `mistakes` names the mistake
    behind a known wrong result, keyed by the result as shown."""
    call: str
    expect: str
    mistakes: dict[str, str] = {}


class Part(_M):
    """One PART of a STAGED question (staged.py, SPEC_STAGED_ITEMS.md): "select"
    fills `blanks`, "mc" picks one of `options`, "proof"/"rubric" are written on
    paper and self-marked against `routes` (proof.py), "code" runs the learner's
    function against `tests` in the browser, "free" is a written answer graded by
    Jev against `solution` (its reference; staged_free.py). `solution` shows once it locks.
    `concept`/`facet`: what this part measures, when it is not the question's
    target / the kind's default facet (facets.part_facet); one ledger row per
    (concept, facet) the parts measure (staged.groups)."""
    text: str
    kind: Literal["select", "mc", "proof", "rubric", "code", "free"] = "select"
    blanks: list[Blank] = []
    options: list[Option] = []
    solution: str = ""
    segment: str = ""
    concept: str = ""
    facet: Optional[Literal["do", "explain"]] = None
    routes: list["ProofRoute"] = []   # proof / rubric parts: the model proof(s), or ONE route of rubric points
    starter: str = ""   # code: the editor's starting text
    setup: str = ""     # code: Python run first, in the learner's namespace (the data, imports)
    code: str = ""      # code: the model solution, shown once the part locks
    tests: list[CodeTest] = []


class ProofUse(_M):
    """An earlier line a proof line rests on, cited by its NUMBER and what it
    concluded (`says`, LaTeX-in-text; "" = the line's own statement, when short)."""
    line: int = Field(ge=1)
    says: str = ""


class ProofLine(_M):
    """One row of a model proof's Statement | Reason table (proof.py). `tex` is
    display LaTeX without $$, `text` a prose statement (inline $..$ allowed; a
    rubric point): exactly one of them. Line 1 is the Given row."""
    tex: str = ""
    text: str = ""
    reason: str = ""
    why: str = ""
    given: bool = False
    uses: list[ProofUse] = []
    segment: str = ""   # the target's lesson section this line is taught in
    concept: str = ""   # another course concept the step uses: a missed line is a misuse of it (proof.assess)


class ProofRoute(_M):
    """One model proof (a tab): `lines`, the Given row first. Provenance, audited by
    node_rules.py: `lean` = the dd-lean theorem verifying it, `source` = the textbook proof it reproduces."""
    name: str
    lines: list[ProofLine]
    lean: str = ""
    source: str = ""


Part.model_rebuild()


class CodeCase(_M):
    """One test of a coding drill, as app/practice/grading.py runs it: `setup_code`,
    then `call`, compared with `expected_expr`; `assert_code`, when present, is an
    extra check on the result (every bank case has an `expected_expr`)."""
    setup_code: str = ""
    call: str
    expected_expr: str
    assert_code: Optional[str] = None
    expected_setup_code: Optional[str] = None


class CodeWrong(_M):
    """An authored near miss shown under a drill's prompt (no `call` = the example's own)."""
    call: Optional[str] = None
    output: str
    why: str


class CodeChoice(_M):
    """A math MC drill's option: `value` is what the grader compares (None = by key)."""
    key: str
    text: str
    value: Optional[str] = None


class CodeRung(_M):
    """A drill's place on its concept's KP ladder: which item list holds it, at
    what position, and what that list says about it (lessons_structured.json).
    `segment` = the segment whose own faded list repeats it ("" = none)."""
    rung: Literal["faded", "guided", "solo", "integrated", "independent"]
    at: int = Field(ge=0)
    segment: str = ""
    segment_at: int = -1
    prompt: Optional[str] = None
    starter_code: Optional[str] = None
    solution: Optional[str] = None
    hints_markdown: Optional[str] = None
    worked_example_code: Optional[str] = None


class CodeItem(_M):
    """Format "code" (2026-11-19, SPEC_ONE_COURSE_MODEL pass 1): a Delta Drills
    bank drill, graded by the practice grader (`code_runner`, or the key compare
    of a math MC row), never by a copy. The Question carries the prompt
    (`question_text`), the reference (`answer_code`, or a math row's
    `solution_md`), the difficulty and the answer clock; this carries the rest."""
    topic: str
    subtopic: str
    subtopic_key: str
    difficulty_label: str
    language: str
    primary_library: str
    task_type: str
    submission_mode: str
    function_name: Optional[str] = None
    starter_code: str = ""
    expected_output: str = ""
    expected_artifact_type: str = "stdout"
    supports_visual_output: bool = False
    test_cases: list[CodeCase] = []
    wrong_examples: list[CodeWrong] = []
    provenance: Optional[dict] = None
    source_type: str = ""
    source_path: str = ""
    # math MC rows (submission_mode "mc") only
    hint: Optional[str] = None
    choices: list[CodeChoice] = []
    correct_choice: Optional[str] = None
    math_kind: Optional[str] = None
    verify: Optional[dict] = None
    rungs: list[CodeRung] = []


class Question(_Late):
    late_fields: ClassVar[frozenset] = frozenset({"code"})
    id: str
    kind: Literal["content", "evaluative", "relation", "check", "combined"]  # combined: explore probes only
    format: Literal["free", "mc", "label", "card", "staged", "proof", "code"] = "free"
    demand: Demand
    # The facet an answer measures (facets.py), when the default from kind/demand/format is
    # wrong: an MC asking which of two methods fits a case is "explain"; a mechanical proof "do".
    facet: Optional[Literal["do", "explain"]] = None
    targets: list[str] = Field(min_length=1)
    expected: list[str] = []
    required: list[str] = []
    prompt: str
    reference: str
    # The question's OWN hidden answer key (AutoTutor, 2026-10-26): 3-6 short
    # propositions a complete answer contains, and the wrong ideas it expects.
    # Contributed free questions must carry them (question_rules.json).
    expectations: list[str] = []
    misconceptions: list[str] = []
    rephrasings: list[str] = []
    options: list[Option] = []
    # Combined only. listed = separable sub-questions bundled together (a testlet);
    # integrated = a full answer must RELATE the targets (explore.py weights,
    # gates and grades the two differently; scripts/concept_packs/combined_integration.py).
    integration: Optional[Literal["listed", "integrated"]] = None
    # Free only: an author-written question ASKED ONE PART PER TURN (broad_steps.py),
    # each part a single ask, understanding before opinion (Seth, 2026-10-18, the
    # BlueDot governance assignments: avoid "multiple independent questions within
    # a single question"). The prompt lists them after its colon, for the grader.
    # Staged only (format "staged"): the steps, each a Part with its own key;
    # the prompt is the scenario, `reference` the whole worked chain.
    parts: list[Union[str, Part]] = []
    # Proof only (format "proof", proof.py): the model proofs, one per route.
    routes: list[ProofRoute] = []
    rubric: bool = False   # a proof-format item whose rows are RUBRIC POINTS for a written answer (proof.py)
    # Label only: the Pack.diagrams id, which of its boxes is asked, and the other
    # spellings accepted besides `reference` ("Rough ER").
    # Card (a typed flashcard, grade/card.py): `answers` likewise; `diagram`
    # and `box` (optional) = the picture its FEEDBACK shows, never the question;
    # `group` = cards easily mixed up (the four scientists): typing another
    # card's answer of the group is wrong without asking Jev.
    diagram: str = ""
    box: int = -1
    answers: list[str] = []
    group: str = ""
    # > 0 = this many seconds on the answer clock instead of the format's default
    # (study_meter.js reads it off the body). On a combined question it makes it
    # a CASE (is_case, up to MAX_CASE targets): a CCS case's own 10 or 20 minutes.
    # A CCS node's own short questions carry their case's clock too (Seth,
    # 2026-10-12: "10 or 20 depending on whether ccscases.com marked it").
    seconds: int = Field(default=0, ge=0)
    # Case only, display only: the answer key line by line and the setting.
    key_rows: list[CaseRow] = []
    setting: Optional[CaseSetting] = None
    # Case only: the course concepts it applies (a CCS cardiology case -> the
    # Step 3 cardiology concepts); a case that missed orders teaches their
    # lessons first (planner._case_lessons).
    links: list[str] = []
    # A question-bank item (Course.mode "qbank"): where it comes from, the share
    # of that bank's users who answered it right (its difficulty for qbank.py;
    # None = unknown) and pictures shown under the prompt (https URLs).
    bank: str = ""
    peer_correct: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    # The drills' difficulty scale (1..100, the concept's hardest question =
    # 100), rated by the same Jev pairwise rater
    # (scripts/typesafe_difficulty/rate_pack.py); merged from the pack's
    # difficulty.json overlay at load. None = not rated yet.
    difficulty_score: Optional[int] = Field(default=None, ge=1, le=100)
    images: list[str] = []
    # The stem's video (AMBOSS "Cardiac examination is shown": heart sounds on
    # YouTube), played under the prompt; https://www.youtube.com/watch?v=<id> only.
    videos: list[str] = []
    # Oral course only (Course.oral): the target speaking time, [lo, hi]
    # seconds, shown beside how long the answer took. [] = no target.
    say_in: list[int] = Field(default=[], max_length=2)
    # The target concept's Concept.segments id this question drills right after
    # that segment's lesson ("" = asked after every segment, or no segments).
    segment: str = ""
    # Format "code" only: the drill (CodeItem). A format "code" question with no
    # drill is the ranked diagnostic's stand-in for one (coding_course.pack).
    code: Optional[CodeItem] = None

    @model_validator(mode="after")
    def _code_only_on_format_code(self):
        if self.code is not None and self.format != "code":
            raise ValueError(f"question {self.id}: a `code` drill needs format 'code'")
        return self


def is_case(q: Question) -> bool:
    """A case question: combined, on its own clock (Question.seconds)."""
    return q.kind == "combined" and q.seconds > 0


def case_key(q: Question) -> list[tuple[str, str]]:
    """A case reference's answer-key lines, one per target in target order:
    "- <order> — <reason>" -> (order, reason). "- Do not order" lines are not
    targets. pack.problems checks there is one per target."""
    rows = [x[2:] for x in q.reference.split("\n") if x.startswith("- ") and not x.startswith("- Do not order")]
    return [tuple(x.split(" — ", 1)) if " — " in x else (x, "") for x in rows]


class Figure(_M):
    """An interactive figure a lesson embeds: a vendored widget (`demo`, rendered
    with `props` by the figure host in a sandboxed iframe), with its title and
    caption in the words of the course it comes from, and a credit link."""
    id: str
    demo: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9]*$")
    props: dict = {}
    title: str = ""
    caption: str = ""
    credit: str
    url: str


class Diagram(_M):
    """A labelled picture for image-occlusion cards. `boxes` are pixel boxes
    [x0, y0, x1, y1] on the w x h image, one per label; the files are
    `<pack>/diagrams/<id>.webp` and `<id>.masked.webp` (Pack.diagram_file)."""
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    title: str
    w: int = Field(gt=0)
    h: int = Field(gt=0)
    boxes: list[tuple[int, int, int, int]] = Field(min_length=1)
    labels: list[str] = []   # what each box hides: grading refuses another box's label


class Pack(_M):
    id: str
    title: str
    version: str
    vetted: bool = False
    course: str = ""
    sources: list[Source]
    sections: list[Section] = []
    courses: list[Course] = []
    concepts: list[Concept]
    edges: list[Edge] = []
    passages: list[Passage]
    questions: list[Question]
    figures: list[Figure] = []
    diagrams: list[Diagram] = []
    _ix: dict = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _passages_when_sourced(self):
        """A pack that declares sources teaches from them: each of its concepts
        quotes at least one passage. A pack with none (a coding course) quotes
        nothing (Seth 2026-11-14, SPEC_ONE_COURSE_MODEL decision 1)."""
        bare = [c.id for c in self.concepts if not c.passages]
        if self.sources and bare:
            raise ValueError(f"pack {self.id} declares sources, so every concept needs a passage; "
                             f"none on {', '.join(bare[:5])}{' ...' if len(bare) > 5 else ''}")
        return self

    def model_post_init(self, _ctx) -> None:
        self._ix.update(
            concepts={c.id: c for c in self.concepts},
            passages={x.id: x for x in self.passages},
            questions={q.id: q for q in self.questions},
            sources={s.id: s for s in self.sources},
            figures={f.id: f for f in self.figures},
            diagrams={d.id: d for d in self.diagrams},
        )

    def concept(self, cid: str) -> Concept:
        return self._ix["concepts"][cid]

    def passage(self, pid: str) -> Passage:
        return self._ix["passages"][pid]

    def question(self, qid: str) -> Question:
        return self._ix["questions"][qid]

    def source(self, sid: str) -> Source:
        return self._ix["sources"][sid]

    def figure(self, fid: str) -> Figure:
        return self._ix["figures"][fid]

    def diagram(self, did: str) -> Diagram:
        return self._ix["diagrams"][did]

    def diagram_file(self, did: str, masked: bool) -> Path:
        from app.concept_tutor import contrib   # a live-published course's pictures are on the volume
        return (contrib.diagram_file(self.id, did, masked)
                or PACKS_DIR / self.id / "diagrams" / f"{did}{'.masked' if masked else ''}.webp")

    def questions_for(self, cid: str) -> list[Question]:
        # Indexed by target, once per questions LIST: a voice pack (speech.py)
        # is a model_copy with its own list but this same _ix, and must see
        # only its own questions. A linear scan here made problems() and every
        # cold load() O(concepts x questions), which jammed prod on 2026-10-11.
        by = self._ix.setdefault("by_target", {})
        hit = by.get(id(self.questions))
        if hit is None or hit[0] is not self.questions:
            ix: dict[str, list[Question]] = {}
            for q in self.questions:
                for t in dict.fromkeys(q.targets):
                    ix.setdefault(t, []).append(q)
            hit = by[id(self.questions)] = (self.questions, ix)
        return list(hit[1].get(cid, ()))

    def ordered(self) -> list[Concept]:
        return sorted(self.concepts, key=lambda c: c.order)

    def _course_sets(self, course_id: str) -> tuple[frozenset, frozenset]:
        """(own, all): the concepts of a course's sections, and those plus the
        targets of the cases it borrows (Course.cases)."""
        memo = self._ix.setdefault("course_concepts", {})   # shared with model_copy()s, so keyed by list identity too
        hit = memo.get(course_id)
        if hit is None or hit[0] is not self.concepts or hit[1] is not self.courses or hit[2] is not self.questions:
            k = next((k for k in self.courses if k.id == course_id), None)
            secs = set(k.sections) if k else set()
            own = frozenset(c.id for c in self.concepts if c.section in secs)
            qs = {q.id: q for q in self.questions} if k and k.cases else {}
            more = {t for x in (k.cases if k else []) if x in qs for t in qs[x].targets}
            hit = memo[course_id] = (self.concepts, self.courses, self.questions, own, own | more)
        return hit[3], hit[4]

    def course_concepts(self, course_id: str) -> set[str]:
        """The concept ids of one course, its borrowed cases' targets included;
        the whole pack for a pack with no courses."""
        if not self.courses:
            return {c.id for c in self.concepts}
        return set(self._course_sets(course_id)[1])

    def own_concepts(self, course_id: str) -> set[str]:
        """The concept ids of one course's own sections: who may SEE a concept,
        and which course it belongs to (a borrowed case's stay its owner's)."""
        if not self.courses:
            return {c.id for c in self.concepts}
        return set(self._course_sets(course_id)[0])

    def lessonless(self, cid: str) -> bool:
        """`cid` belongs to a course with no lessons (Course.lessons False)."""
        return any(not k.lessons and cid in self._course_sets(k.id)[0] for k in self.courses)

    def language(self, cids) -> str:
        """The language of the course that owns the first of `cids` ("en" when none does)."""
        for cid in cids:
            k = next((k for k in self.courses if cid in self._course_sets(k.id)[0]), None)
            if k:
                return k.language
        return "en"



YOUTUBE = re.compile(r"https://www\.youtube\.com/watch\?v=[A-Za-z0-9_-]{11}")


def _SHARED_KEY(k: Course) -> tuple:
    """What courses sharing a section must agree on (problems)."""
    return (k.mode, k.lessons, k.oral, k.language, k.prerequisite_evidence)


def problems(p: Pack) -> list[str]:
    """Structural faults a pack must not ship with. Empty = loadable. The
    verbatim-source check is offline (check_pack.py): it needs the source files."""
    out: list[str] = []
    # Lookups index by id and keep the LAST duplicate while lists keep all, so a
    # duplicate id would resolve to different content than the planner iterates.
    for kind, ids in (("concept", [c.id for c in p.concepts]), ("passage", [x.id for x in p.passages]),
                      ("question", [q.id for q in p.questions]), ("source", [s.id for s in p.sources])):
        # Counter, not ids.count per id: quadratic over ~12k questions cost 43 s of a cold load on
        # one shared CPU (2026-10-11, pack 0.17.0)
        out += [f"duplicate {kind} id {i}" for i, n in sorted(Counter(ids).items()) if n > 1]
    concepts = {c.id for c in p.concepts}
    section_ids = [s.id for s in p.sections]
    out += [f"duplicate section id {i}" for i in sorted({i for i in section_ids if section_ids.count(i) > 1})]
    if p.sections:
        out += [f"{c.id}: unknown section {c.section!r}" for c in p.concepts if c.section not in section_ids]
    course_ids = [k.id for k in p.courses]
    out += [f"duplicate course id {i}" for i in sorted({i for i in course_ids if course_ids.count(i) > 1})]
    if p.courses:
        owned = [s for k in p.courses for s in k.sections]
        out += [f"section {s} is in no course" for s in section_ids if s not in owned]
        # A SHARED section (2026-12-04: one economics foundation under both the
        # micro and the macro course, credit counted once): allowed, but only
        # between courses that agree on everything the engine resolves through
        # "the first course holding this concept" (language, lessonless, oral
        # course_of, qbank course_for, the evidence policy). Differing courses
        # would make a shared concept's behaviour depend on course order.
        out += [f"course {k.id}: section {s} listed {k.sections.count(s)} times"
                for k in p.courses for s in sorted(set(k.sections)) if k.sections.count(s) > 1]
        for s in sorted({s for s in owned if owned.count(s) > 1}):
            holders = [k for k in p.courses if s in k.sections]
            if len({_SHARED_KEY(k) for k in holders}) > 1:
                out += [f"section {s} is in {len(holders)} courses ({', '.join(k.id for k in holders)}) "
                        f"that differ in mode/lessons/oral/language/prerequisite_evidence"]
        out += [f"course section {s} is unknown" for s in sorted(set(owned)) if s not in section_ids]
    passages = {x.id for x in p.passages}
    sources = {s.id for s in p.sources}
    fig_ids = [f.id for f in p.figures]
    out += [f"duplicate figure id {i}" for i in sorted({i for i in fig_ids if fig_ids.count(i) > 1})]
    out += [f"{c.id}: unknown figure {f}" for c in p.concepts for f in c.figures if f not in set(fig_ids)]
    out += [f"course {k.id}: public and private_to at once" for k in p.courses if k.public and k.private_to]
    dia = {d.id: d for d in p.diagrams}
    dia_ids = [d.id for d in p.diagrams]
    out += [f"duplicate diagram id {i}" for i in sorted({i for i in dia_ids if dia_ids.count(i) > 1})]
    out += [f"{c.id}: unknown diagram {d}" for c in p.concepts for d in c.diagrams if d not in dia]
    out += [f"diagram {d.id}: {len(d.labels)} labels for {len(d.boxes)} boxes" for d in p.diagrams
            if len(d.labels) != len(d.boxes)]
    out += [f"diagram {d.id}: box {b} is outside the {d.w}x{d.h} image" for d in p.diagrams for b in d.boxes
            if not (0 <= b[0] < b[2] <= d.w and 0 <= b[1] < b[3] <= d.h)]
    for k in p.courses:
        uids = [u.id for u in k.units]
        out += [f"course {k.id}: duplicate unit id {i}" for i in sorted({i for i in uids if uids.count(i) > 1})]
        owned = [s for u in k.units for s in u.sections]
        out += [f"course {k.id}, unit {u.id}: section {s} is not the course's" for u in k.units
                for s in u.sections if s not in k.sections]
        out += [f"course {k.id}: section {s} in two units" for s in sorted({s for s in owned if owned.count(s) > 1})]
        if k.units:   # a section in no unit could never be switched off
            out += [f"course {k.id}: section {s} in no unit" for s in k.sections if s not in owned]
    for k in (k for k in p.courses if k.exam_weights):
        out += [f"course {k.id}: exam weight on section {s}, not the course's" for s in k.exam_weights if s not in k.sections]
        out += [f"course {k.id}: exam weight {s}={w} is not a finite number >= 0" for s, w in k.exam_weights.items()
                if not (math.isfinite(w) and w >= 0)]
    for k in (k for k in p.courses if k.mode == "qbank"):
        areas = p.course_concepts(k.id)
        out += [f"course {k.id}: area weight on unknown area {a}" for a in k.area_weights if a not in areas]
        out += [f"course {k.id}: area {a} is not a math (MC) concept" for a in sorted(areas)
                if p.concept(a).kind != "math"]
        out += [f"course {k.id}: area weight {a}={w} is not a finite number >= 0" for a, w in k.area_weights.items()
                if not (math.isfinite(w) and w >= 0)]
        out += [f"{q.id}: a bank question must be one-target MC with its bank named" for q in p.questions
                if set(q.targets) & areas and (q.format != "mc" or len(q.targets) != 1 or q.kind != "content" or not q.bank)]
    out += [f"{q.id}: image {u!r} is not an https URL" for q in p.questions
            for u in q.images + [u for o in q.options for u in o.images] if not u.startswith("https://")]
    out += [f"{q.id}: video {u!r} is not a YouTube watch URL" for q in p.questions for u in q.videos
            if not YOUTUBE.fullmatch(u)]
    out += lesson_problems(p)
    from app.concept_tutor import lesson_segments
    out += lesson_segments.problems(p)
    for k in p.courses:   # Course.cases: another course's cases, asked here too
        qs = {q.id: q for q in p.questions}
        own = p.own_concepts(k.id)
        out += [f"course {k.id}: borrowed case {x} is not a case" for x in k.cases if x not in qs or not is_case(qs[x])]
        out += [f"course {k.id}: borrowed case {x} is its own" for x in k.cases
                if x in qs and set(qs[x].targets) <= own]
        # Study plans by concept, so the cases are the allowlist only while no other
        # combined question fits the borrowed concepts too.
        wide = p.course_concepts(k.id)
        out += [f"course {k.id}: {q.id} fits its borrowed concepts but is not one of its cases" for q in p.questions
                if k.cases and q.kind == "combined" and q.id not in k.cases and set(q.targets) <= wide
                and not set(q.targets) <= own]
    out += [f"{q.id}: links on a question that is not a case" for q in p.questions if q.links and not is_case(q)]
    out += [f"{q.id}: unknown link {x}" for q in p.questions for x in q.links if x not in concepts]
    links = [k.link for k in p.courses if k.link]
    out += [f"duplicate course link {x}" for x in sorted({x for x in links if links.count(x) > 1})]
    # A public course republishes its quotations, so every source it quotes states its reuse terms.
    pas, src = {x.id: x for x in p.passages}, {x.id: x for x in p.sources}
    for k in (k for k in p.courses if k.public):
        quoted = {pas[x].source for c in p.concepts if c.section in k.sections for x in c.passages if x in pas}
        out += [f"course {k.id}: source {sid} has no license" for sid in sorted(quoted) if sid in src and not src[sid].license]
    seen_alias: dict[str, str] = {}
    for c in p.concepts:
        for a in c.aliases:
            k = a.casefold()
            if k in seen_alias and seen_alias[k] != c.id:
                out.append(f"alias {a!r} on both {seen_alias[k]} and {c.id}")
            seen_alias[k] = c.id
            if len(a.split()) > 6:
                out.append(f"{c.id}: alias {a!r} is longer than 6 words")
        out += [f"{c.id}: unknown passage {x}" for x in c.passages if x not in passages]
        out += [f"{c.id}: unknown prereq {x}" for x in c.prereqs if x not in concepts]
        qs = p.questions_for(c.id)
        if c.kind == "conceptual" and len(c.constraints) < 2:
            out.append(f"{c.id}: a conceptual concept needs >= 2 constraints")
        if not any(q.kind == "content" for q in qs):
            out.append(f"{c.id}: no content question")
        if c.kind == "conceptual" and not any(q.kind in ("evaluative", "relation") for q in qs):
            out.append(f"{c.id}: no evaluative/relation question")
    out += [f"passage {x.id}: unknown source {x.source}" for x in p.passages if x.source not in sources]
    segs_of = {c.id: {s.id for s in c.segments} for c in p.concepts}   # a staged part's own concept's sections
    for q in p.questions:
        for cid in q.targets + q.expected + q.required:
            if cid not in concepts:
                out.append(f"{q.id}: unknown concept {cid}")
        if not set(q.required) <= set(q.expected) | set(q.targets):
            out.append(f"{q.id}: required must be among targets/expected")
        if q.format == "mc":
            if sum(o.correct for o in q.options) != 1 or len(q.options) < 3:
                out.append(f"{q.id}: an mc question needs >= 3 options and exactly one correct")
            ids = [o.id for o in q.options]
            if len(set(ids)) != len(ids):
                out.append(f"{q.id}: duplicate option ids")  # the client submits only the id
        elif q.options:
            out.append(f"{q.id}: options on a {q.format} question")
        if q.format == "staged" or any(not isinstance(x, str) for x in q.parts):
            out += staged_rules.problems(q, segs_of, concepts)
        if q.format == "proof" or q.routes:
            segs = next((c.segments for c in p.concepts if q.targets and c.id == q.targets[0]), [])
            out += proof_rules.problems(q, {s.id for s in segs}, set(p._ix["concepts"]))
        if q.format == "label":
            d = dia.get(q.diagram)
            if d is None or not 0 <= q.box < len(d.boxes):
                out.append(f"{q.id}: a label question needs a known diagram and one of its boxes")
            if q.kind not in ("content", "check") or len(q.targets) != 1 or not q.reference.strip():
                out.append(f"{q.id}: a label question is a content/check card on one concept with a reference")
        elif q.format == "card":
            d = dia.get(q.diagram) if q.diagram else None
            if q.diagram and (d is None or not -1 <= q.box < len(d.boxes)):
                out.append(f"{q.id}: a card's diagram must be known, its box -1 or one of its boxes")
            if not q.diagram and q.box != -1:
                out.append(f"{q.id}: a box without a diagram")
            if q.kind not in ("content", "check") or len(q.targets) != 1 or not q.reference.strip():
                out.append(f"{q.id}: a card is a content/check question on one concept with a reference")
        elif q.diagram or q.box != -1 or q.answers:
            out.append(f"{q.id}: diagram/box/answers on a {q.format} question")
        if q.group and q.format != "card":
            out.append(f"{q.id}: a group on a {q.format} question")
        if q.reference and q.reference.strip() and q.reference.strip()[:60] in q.prompt:
            out.append(f"{q.id}: the prompt contains its own reference")
        if q.kind == "combined":
            out += _combined_problems(p, q)
        elif q.integration is not None:
            out.append(f"{q.id}: only a combined question is listed or integrated")
        if (q.key_rows or q.setting) and not is_case(q):
            out.append(f"{q.id}: only a case has key rows and a setting")
    for e in p.edges:
        out += [f"edge {e.a}|{e.b}: unknown concept {x}" for x in (e.a, e.b) if x not in concepts]
    out += _strong_prereq_cycles(p)
    return out


def _combined_problems(p: Pack, q: Question) -> list[str]:
    """A combined probe (explore.py): free text on 2-MAX_COMBINED distinct conceptual
    targets of one course (2-MAX_CASE for a case), so one answer grades each of them."""
    out = []
    cs = {c.id: c for c in p.concepts}
    cap = MAX_CASE if is_case(q) else MAX_COMBINED
    if q.format != "free" or not 2 <= len(set(q.targets)) <= cap or len(set(q.targets)) != len(q.targets):
        out.append(f"{q.id}: a {'case' if is_case(q) else 'combined question'} is free text on 2-{cap} distinct targets")
    if is_case(q) and q.integration != "listed":
        out.append(f"{q.id}: a case is listed (each target graded on its own), not integrated")
    key = case_key(q) if is_case(q) else []
    if is_case(q) and (not q.reference.startswith("Diagnosis:") or len(key) != len(q.targets)
                       or not all(o.strip() and why for o, why in key)):   # case.py grades + case_feedback quotes these
        out.append(f"{q.id}: a case reference is 'Diagnosis: ...' then one '- <order> — <reason>' line per target")
    if q.key_rows:   # voice.case_feedback colours each order row by its target's grade
        rows = {r.target for r in q.key_rows if r.kind == "order"}
        if (rows != set(q.targets) or any(bool(r.target) != (r.kind == "order") for r in q.key_rows)
                or not all(r.order.strip() for r in q.key_rows)):
            out.append(f"{q.id}: case key rows: one or more 'order' rows per target, only those name one, none blank")
    if is_case(q):   # the fallback order grade/case.py asks about when a key row names none
        out += [f"{q.id}: case target {t} needs a 'decision' constraint (the order it grades)"
                for t in q.targets if t in cs and not any(k.id == "decision" for k in cs[t].constraints)]
    if any(t in cs and cs[t].kind != "conceptual" for t in q.targets):
        out.append(f"{q.id}: combined targets must be conceptual (math is probed one concept at a time)")
    if p.courses and not any(set(q.targets) <= p.own_concepts(k.id) for k in p.courses):   # a borrowed case too
        out.append(f"{q.id}: combined targets span courses")
    if q.integration is None:
        out.append(f"{q.id}: a combined question must say whether it is listed or integrated")
    return out


def target_pairs(q: Question) -> list[tuple[str, str]]:
    """Every pair of an INTEGRATED question's targets, in target order: the
    relations its answer must state (grader.py grades each with pass C)."""
    if q.kind != "combined" or q.integration != "integrated":
        return []
    t = q.targets
    return [(t[i], t[j]) for i in range(len(t)) for j in range(i + 1, len(t))]


def _strong_prereq_cycles(p: Pack) -> list[str]:
    graph = {c.id: [x for x, w in c.prereqs.items() if w >= 0.5] for c in p.concepts}
    state: dict[str, int] = {}

    def visit(n: str) -> bool:
        state[n] = 1
        for m in graph.get(n, []):
            if state.get(m) == 1 or (state.get(m) is None and visit(m)):
                return True
        state[n] = 2
        return False

    return [f"prereq cycle through {n}" for n in graph if state.get(n) is None and visit(n)]


def _read(folder: Path, name: str, default):
    f = folder / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else default


_loading = threading.Lock()
_cache: dict[str, tuple[int, "Pack"]] = {}


def load(pack_id: str) -> Pack:
    """The pack, built and checked once. One thread builds it while the rest
    wait: lru_cache alone let every request of a cold server build its own
    copy at once (2026-10-11: eleven at a time on one shared CPU, each holding
    a DB connection, until the pool ran out and the backend stopped answering).
    Rebuilt when a contributor publishes a course live (contrib.stamp moves);
    only the newest build is kept, so an old pack is not held in memory."""
    from app.concept_tutor import contrib
    with _loading:
        key = contrib.stamp(pack_id)
        hit = _cache.get(pack_id)
        if hit is not None and hit[0] == key:
            return hit[1]
        pack = _load(pack_id)
        _cache.pop(pack_id, None)
        _cache[pack_id] = (key, pack)
        while len(_cache) > 8:          # the bound lru_cache(maxsize=8) had
            _cache.pop(next(iter(_cache)))
        # Only a running server observes course changes. Library loads, content
        # tooling, and isolated simulation workers never launch background jobs.
        import sys
        forecasts = sys.modules.get("app.concept_tutor.diagnostic_forecast")
        if forecasts is not None:
            forecasts.on_load(pack)
        return pack


def _build(files: dict) -> Pack:
    pack = Pack(**files["pack"], concepts=files["concepts"], edges=files["edges"],
                passages=files["passages"], questions=files["questions"])
    bad = problems(pack)
    if bad:
        raise ValueError(f"concept pack {pack.id} is invalid: " + "; ".join(bad[:8]))
    return pack


def _load(pack_id: str) -> Pack:
    from app.concept_tutor import contrib
    folder = PACKS_DIR / pack_id
    meta = _read(folder, "pack.json", None)
    if meta is None:
        raise FileNotFoundError(f"no concept pack {pack_id!r} in {PACKS_DIR}")
    files = {"pack": meta, **{name: _read(folder, f"{name}.json", [])
                              for name in ("concepts", "edges", "passages", "questions")}}
    # difficulty.json {question id: difficulty_score}: written only by
    # scripts/typesafe_difficulty/rate_pack.py, so a pack rebuild
    # (econ_patch and friends) never drops the ratings.
    scores = _read(folder, "difficulty.json", {})
    files["questions"] = [{**q, "difficulty_score": scores[q["id"]]} if q.get("id") in scores else q
                          for q in files["questions"]]
    return contrib.build(pack_id, files, _build)


load.cache_clear = _cache.clear   # check_pack.py and tests reset it
