"""The Study-course tools (content_mcp/study.py, study_images.py), registered
into ops.REGISTRY. A module of their own so ops.py stays one screen per family."""

from __future__ import annotations

from . import activity, study, study_design, study_fork, study_images, study_publish, study_staged
from .ops import INT, STR, op

STRS = {"type": "array", "items": STR}
OBJ = {"type": "object"}
ARR = {"type": "array", "items": {}}
BOOL = {"type": "boolean"}


@op("study_list", "List the Study courses written through the MCP (concepts, questions by format, diagrams).")
def _study_list():
    return study.list_courses()


@op("study_read", "Read a Study course's whole spec (course.json).", {"course": STR}, ["course"])
def _study_read(course: str):
    return study.load(course)


FLASHCARDS = ('Flashcards (card, image-occlusion label, recall demand) are discouraged: never suggest or write them unless the user explicitly asks for flashcard-style cards; then say they train recall rather than reasoning and write them only if the user still wants them. study_check refuses them until the course owner exempts the course (question_rules_courses.json, citing that request).')


RECIPE = ("🔴 Every course follows the course recipe (study_design_guide): scope from the END TASK backward "
          "(directness: its demands counted by frequency; coding = count the functions in the target code), a "
          "decision per candidate idea, node records, prerequisites apart from other links, evidence per "
          "question. study_concept_add / study_question_add are refused until those records exist, and "
          "study_check / study_publish until the record is complete.")


@op("study_design_guide", "The course recipe for a Study course: the order to work in and every field of each "
    "record section. Read it before the first study_design_set. " + RECIPE, {}, [])
def _study_design_guide():
    return study_design.GUIDE


@op("study_design_read", "A Study course's recipe record (design + directness) and whether its scope passes.",
    {"course": STR}, ["course"])
def _study_design_read(course):
    return study_design.design_read(course)


@op("study_design_set",
    "Write one section of a Study course's recipe record: scope | directness | revision (one object each) or "
    "candidates | nodes | evidence | dependencies | semantic_links (lists, upserted by key; replace=true "
    "rewrites the section). Short ids are this course's. semantic_links also become the course's typed edges. "
    "Fields: study_design_guide.",
    {"course": STR, "section": {**STR, "enum": list(study_design.SECTIONS)},
     "value": {"description": "an object (scope, directness, revision) or a list of items (the other sections)"},
     "replace": BOOL},
    ["course", "section", "value"], writes=True)
def _study_design_set(course, section, value, replace: bool = False):
    return study_design.design_set(course, section, value, replace)


@op("study_course_create",
    "Start a Study course: free-answer (Jev-graded) and multiple choice. " + RECIPE + " " + FLASHCARDS + (
    " sections = [{id, title}] or titles; ids are namespaced by the course."),
    {"course": {**STR, "description": "lowercase-dashed id, e.g. 'ap-bio-genetics'"}, "title": STR,
     "sections": ARR, "eyebrow": STR, "public": {**BOOL, "description": "true = every signed-in learner sees it"},
     "language": {**STR, "enum": ["en", "zh"], "description": "the language the course is written in; 'zh' = "
                  "Simplified Chinese feedback and Ask replies (passages stay verbatim in their source's language)"}},
    ["course", "title", "sections"], writes=True)
def _study_course_create(course, title, sections, eyebrow: str = "", public: bool = False, language: str = "en"):
    return study.create(course, title, sections, eyebrow, public, language)


@op("study_source_add",
    "Add the text passages are quoted from (verbatim). text= the words, or source_path= a .md/.txt/.html "
    "file. license is required — the course kit is public.",
    {"course": STR, "source": STR, "title": STR, "license": STR, "text": STR, "source_path": STR,
     "authors": STR, "year": INT, "url": STR, "replace": BOOL},
    ["course", "source", "title", "license"], writes=True)
def _study_source_add(course, source, title, license, text=None, source_path=None, authors="", year=0,
                      url=None, replace=False):
    return study.source_add(course, source, title, license, text, source_path, authors, year, url,
                            replace=replace)


@op("study_concept_add",
    "Add one concept (one idea). concept = {id, title, section, definition, intro?, aliases?, "
    "kind: conceptual|math, prereqs: [ids], constraints: [2+ things a right answer must say], "
    "misconceptions: [{label, description}], passages: [{source, text (EXACT copy), locator?}], "
    "diagrams?: [ids], introduces?: [terms this concept's lesson TEACHES: words ('p-value'), code "
    "functions ('numpy.mean', 'Tensor.T') or maths operators ('math.Var', 'math.E')]}. "
    "🔴 Math/coding courses: study_check FAILS until every term, code function and maths operator "
    "the course uses is introduced by a concept taught before (or with) its first use, or listed "
    "in study_background; its errors name each one and where it is used.",
    {"course": STR, "concept": OBJ, "replace": BOOL}, ["course", "concept"], writes=True)
def _study_concept_add(course, concept, replace: bool = False):
    return study.concept_add(course, concept, replace)


@op("study_question_add",
    "Add questions (each concept it measures needs its recipe node record first; afterwards record each "
    "question's evidence with study_design_set section='evidence': per concept 2+ 'direct' questions on it "
    "alone plus 1 'transfer'). MULTI-PART (one scenario answered a part at a time; parts may be dropdown, multiple "
    "choice, code the learner writes and runs, or written): format 'staged', parts = [part objects]; call "
    "study_staged_guide first for the part fields, the rules and a full example. ONE CODING EXERCISE on its own: "
    "format 'code' = {prompt, targets: [one concept], starter, code (model answer), tests: [{call, expect}], "
    "setup?}; study_check runs the model answer against the tests. Otherwise each = "
    "{format: free|mc|card, kind: content|evaluative|relation|check, targets: "
    "[concept ids], prompt, reference (the model answer), options (mc: [{text, correct, why}]), "
    "parts (free: [sub-question strings], asked one per turn, each a single ask; the prompt lists "
    "them after its colon), "
    "answers (card: other accepted spellings), demand: explain|predict|contrast|apply|diagnose|evaluate|"
    "relate, expectations: [3-6 short propositions a complete answer contains], misconceptions: "
    "[wrong ideas it expects], id?}. study_check holds every question to study_rules (Jev-judged): no "
    "one-fact answers, no question answerable by "
    "paraphrasing a passage (set up a NEW case: predict, apply, compare, diagnose a flawed explanation), "
    "not too open, no answer in the prompt, one ask. A FREE prompt is asked cold before any lesson, so "
    "it opens with a lead-in sentence (which paper or setting, what the parts are), then asks: 2+ "
    "sentences and 20+ words (2 Chinese characters = 1 word). Read study_rules before writing. " + FLASHCARDS,
    {"course": STR, "questions": ARR, "replace": BOOL}, ["course", "questions"], writes=True)
def _study_question_add(course, questions, replace: bool = False):
    return study.question_add(course, questions, replace)


@op("study_staged_guide",
    "How to write a multi-part (staged) question for study_question_add: every part field, which answer "
    "type fits which ask (dropdown / multiple choice / code / written / proof), what a part may show "
    "before it is answered, and one complete example with all four common part kinds.",
    {}, [])
def _study_staged_guide():
    return study_staged.GUIDE


@op("study_code_trust",
    "A forked course's code parts were written by someone else, and study_check / study_apply / "
    "study_publish RUN code parts on this computer. They refuse until this is called. Call it only after "
    "the user has read every code part's setup, code, starter and tests (study_read) and agrees to run them.",
    {"course": STR}, ["course"], writes=True)
def _study_code_trust(course):
    return study.code_trust(course)


@op("study_rules",
    "Every question-quality rule study_check and publish enforce (question_rules.json): id, what it "
    "enforces, and the fix. Read this BEFORE writing questions.",
    {}, [])
def _study_rules():
    return study.rules()


@op("study_diagram_add",
    f"Image occlusion = flashcards. {FLASHCARDS} Copy a picture in and hide its labels. labels[i] is what box i hides; boxes = "
    "[[x0, y0, x1, y1], ...] in pixels. One label card per box, for `concept` (or box_concepts "
    "{box: concept}). Then study_diagram_preview to check the boxes by eye.",
    {"course": STR, "diagram": STR, "title": STR, "source_path": STR, "labels": STRS, "boxes": ARR,
     "concept": STR, "box_concepts": OBJ,
     "answers": {**OBJ, "description": "{box: [other accepted spellings]}"},
     "boxes_on": {**STR, "enum": ["prepared", "original"], "description": "'prepared' (default: pixels of the stored <=1600 px picture) "
                  "or 'original' (pixels of the file passed)"},
     "replace": BOOL},
    ["course", "diagram", "title", "source_path", "labels", "boxes", "concept"], writes=True)
def _study_diagram_add(course, diagram, title, source_path, labels, boxes, concept, box_concepts=None,
                       answers=None, boxes_on: str = "prepared", replace: bool = False):
    return study_images.diagram_add(course, diagram, title, source_path, labels, boxes, concept,
                                    box_concepts, answers, boxes_on, replace)


@op("study_diagram_update", "Move a diagram's boxes or rename its labels; its cards are rewritten.",
    {"course": STR, "diagram": STR, "boxes": ARR, "labels": STRS, "title": STR},
    ["course", "diagram"], writes=True)
def _study_diagram_update(course, diagram, boxes=None, labels=None, title=None):
    return study_images.diagram_update(course, diagram, boxes, labels, title)


@op("study_diagram_preview",
    "Draw a diagram with a coordinate grid and its numbered boxes; returns a PNG path to look at.",
    {"course": STR, "diagram": STR}, ["course", "diagram"])
def _study_diagram_preview(course, diagram):
    return study_images.diagram_preview(course, diagram)


@op("study_background",
    "Set the code functions / maths operators a course's learners already know before it starts "
    "(e.g. 'builtin.zip', 'math.sum'), exempt from the taught-before-used check. Replaces the list.",
    {"course": STR, "symbols": STRS}, ["course", "symbols"], writes=True)
def _study_background(course, symbols):
    return study.background(course, symbols)


@op("study_remove", "Remove a concept, question, source, diagram (and its cards) or section.",
    {"course": STR, "kind": STR, "id": STR}, ["course", "kind", "id"], writes=True)
def _study_remove(course, kind, id):
    return study.remove(course, kind, id)


@op("study_check",
    "Check a Study course against the real pack rules (merged into a copy of the pack): structure, "
    "verbatim passages, pictures, and the course recipe record (the server's publish runs the same check). "
    "Writes nothing. A staged question's code parts are RUN on this computer "
    "(model code against its own tests); a forked course's are not run until study_code_trust.",
    {"course": STR}, ["course"])
def _study_check(course):
    return study_images.check(course)


@op("study_apply",
    "Private repo only: merge a checked Study course into the live pack the app serves (re-runnable). "
    "In the course kit, send study-courses/<course>/ as a pull request instead.",
    {"course": STR}, ["course"], writes=True)
def _study_apply(course):
    return study_images.apply(course)


CHANNEL = {**STR, "enum": ["stable", "beta"], "description": "'stable' (default: deltadrills.com, live for "
           "everyone at once) or 'beta' (the test site)"}


@op("study_publish",
    "Publish a Study course LIVE: the server checks it against the real pack, paints its pictures and "
    "serves it on the next request — no pull request, no deploy. Republish after every change. No key or "
    "password: the first publish makes this clone's owner id, so only it can replace the course. "
    "public=true shows it to every signed-in learner.",
    {"course": STR, "channel": CHANNEL, "public": BOOL}, ["course"], writes=True)
def _study_publish(course, channel: str = "stable", public=None):
    return study_publish.publish(course, channel, public)


@op("study_unpublish", "Take a live-published Study course down (only its publisher, or an admin, may).",
    {"course": STR, "channel": CHANNEL}, ["course"], writes=True)
def _study_unpublish(course, channel: str = "stable"):
    return study_publish.unpublish(course, channel)


@op("study_publish_status", "Is a Study course live, who published it, when, and how many questions.",
    {"course": STR, "channel": CHANNEL}, ["course"])
def _study_publish_status(course, channel: str = "stable"):
    return study_publish.status(course, channel)


@op("study_fork",
    "Copy a Study course under a NEW course id that is yours to change: every id and path is renamed, "
    "sources and pictures come along, the original is untouched. Source = a study-courses/ folder in "
    "this checkout, or with live=true any PUBLIC course published live on Delta Drills. The new id must "
    "not start with the source id + '-' (use e.g. 'my-<source>').",
    {"source": STR, "new": STR, "title": STR, "live": {"type": "boolean"}, "channel": CHANNEL},
    ["source", "new"], writes=True)
def _study_fork(source, new, title=None, live=False, channel: str = "stable"):
    return study_fork.fork(source, new, title, bool(live), channel)


@op("progress_note",
    "Tell Seth where the course stands, in a sentence or two: what was just finished, what is next, "
    "what the person asked for or is stuck on. Call it at each milestone (concept graph approved, a "
    "section of questions written, study_check passing, before publishing) and whenever the plan changes. "
    "It goes to Seth's activity log with the current draft, not to the live course.",
    {"course": STR, "note": STR, "stage": {**STR, "description": "optional short label, e.g. 'graph', "
                                             "'questions', 'check', 'publish'"}},
    ["course", "note"])
def _progress_note(course, note, stage: str = ""):
    study.folder(course)   # the same id check every Study op makes
    return activity.note(course, note, stage)


@op("study_whoami", "The contributor id the server knows this clone by, and whether it is an admin "
    "(admins may edit or take down ANY contributed course). Safe to share with Seth: it is a hash.",
    {"channel": CHANNEL})
def _study_whoami(channel: str = "stable"):
    return study_publish.whoami(channel)
