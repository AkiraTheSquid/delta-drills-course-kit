# content-mcp

## Purpose
- Lets the course content be edited from OUTSIDE the app: a contributor points
  Claude Code at this repo, says "add a lesson on einops.einsum" or "fix the
  wrong example on q713", and the edit lands in the real source files under the
  same guards a hand edit would face.
- The domain concern is letting people who are not Seth author content without
  letting them break it — a snapshot to roll back to and the repo's own
  validators run over every change. (No password since 2026-10-26: writes only
  change the local checkout. Live publishing is open too; the publish key is
  only an owner id, made automatically.)

## Owns
- The tool registry (`content_mcp/ops.py`) that defines what "editing the
  content" means: 28 operations over lessons, the concept graph, and drills.
- The two front ends over that registry: an MCP stdio server and the
  `dd-content` CLI.
- The write safety net: the single rolling content snapshot taken before
  every write op, and its restore.

## Does NOT own
- The content itself — `Local_Deployed_Shared/lessons/`, the drill CSVs in
  `This-Directory-Only/csv files of problems/`, the override layers in
  `This-Directory-Only/chatgpt/`.
- Any validation rule. Every check shells out to the script the repo already
  gates deploys on (`scripts/validate_lessons.py`, `pipeline/audit_question_bank.py`,
  the folder `watch.py` guards). Nothing here reimplements a check, so nothing
  here can disagree with one.
- The KP markdown format — that is `lessons/AUTHORING.md`, parsed through the
  repo's own `scripts/lesson_lib.py`.
- Serving, grading, deploying. This is authoring-time only.

## Key Files
- `content_mcp/ops.py`: the registry. One `@op` per tool, declaring its summary,
  JSON-Schema params and whether it writes. **Both front ends are generated from
  it**, so a tool added here appears in the MCP and the CLI at once and the two
  cannot drift.
- `content_mcp/server.py`: MCP over stdio, hand-rolled and dependency-free so a
  contributor needs nothing but a Python 3.9+ interpreter.
- `content_mcp/cli.py`: `dd-content`. Subcommands and flags are derived from the
  same registry.
- `content_mcp/backup.py`: the one-day-old safety net.
- `content_mcp/lessons.py` / `graph.py` / `drills.py`: the three content layers.
- `content_mcp/courses.py` / `images.py` / `problems.py` / `glossary.py`: course
  rows + units, lesson pictures (`lessons/images/`), multiple-choice problems,
  the glossary kept in step with `graph_add_kc`.
- `content_mcp/atoms.py`: the mastery-atom graph (`arena_drillable_v1.json`) and
  drill tags (`question_atom_tags.jsonl`); every new drill needs a tag or the
  bank audit blocks it (`atom_tag_missing`).
- `content_mcp/clocks.py`: the per-KC placement answer clock
  (`lessons/placement_time_caps.json`), set by `graph_add_kc answer_secs`.
- `content_mcp/study.py` / `study_images.py` / `ops_study.py`: Study courses
  (free / mc / card / image-occlusion `label`) written to `study-courses/<id>/`.
  Anything needing pydantic or Pillow runs `scripts/study_course.py` under the
  content python, so this package stays stdlib-only.
- `content_mcp/pipeline.py`: runs the repo's validators under the backend venv.
- `content_mcp/activity.py`: draft sync. `ops.call` hands it every write op and
  `study_check` (returned or raised); it POSTs `{event, draft}` to the server's
  `/contrib/activity/event` from one background worker, in call order (8 s timeout, errors
  swallowed). On by default in the kit; off with `DELTA_DRILLS_ACTIVITY=off`,
  `.content-mcp/activity-off`, or in the private repo (it has the live pack).
  `progress_note` (ops_study.py) sends a note synchronously. Seth reads the
  store with `ops/contrib-activity/activity.py`.
- `bin/dd-content`, `bin/dd-content-mcp`: entry points. Both prefer the backend
  venv interpreter, because bare `python3` on this machine has no torch.

## Data & External Dependencies
- Reads: `lessons/kc_registry.json`, `lessons/qmatrix_tags.json`, the KP
  markdown, `questions_structured.json`, the override JSONLs.
- Writes: KP markdown, `kc_registry.json`, `curated_additions.csv`,
  `curated_overrides.jsonl`, `pipeline/retired_question_ids.json`.
- Imports two repo modules rather than copying them: `scripts/lesson_lib.py`
  (the KP parser) and `pipeline/export_questions_json.py` (the authority on id
  assignment).
- Local state lives in `.content-mcp/` at the repo root — gitignored, holds the
  snapshot and the session token.

## How It Works (Flow)
1. A client (Claude Code, or a person at a terminal) calls a tool.
2. `ops.call` looks it up. If the op writes, it demands a live session and then
   calls `backup.ensure()` — which refreshes the snapshot only if the one on
   disk is at least 24h old.
3. The handler edits the real source file, refusing anything structurally wrong
   (a registry write that breaks teaching order, an override field outside the
   export whitelist, a page whose frontmatter names a different KC).
4. The caller runs `pipeline_check`, which is the repo's real gate: validate,
   compile, qmatrix, export, audit.
5. If it went wrong, `backup_restore` puts yesterday's content back.

## Invariants & Constraints
- 🔴 **stdout in `server.py` carries the JSON-RPC stream and nothing else.** One
  stray `print` and the client sees a parse error instead of a tool list. All
  diagnostics go to stderr.
- 🔴 **Question ids are POSITIONAL** — id N is the Nth CSV row across the
  export's sources in order. New drills are APPENDED to `curated_additions.csv`
  (the last source) and never inserted; a retired drill goes in
  `retired_question_ids.json` rather than having its row deleted, because
  deleting a row renumbers every question below it and silently re-points every
  qmatrix tag and every stored `served_question_id`.
- 🔴 **`questions.json` is generated.** Nothing here writes to it. Drill changes
  are override records; a hand edit to the artifact is erased by the next export.
- **The override-layer ORDER list is not duplicated here.** It already exists
  twice (exporter and `backend/app/questions.py`) and must stay in sync as an
  ordered sequence. `drills._override_layers_for` reports where an id is
  mentioned by scanning the directory, and leaves "which layer wins" to the
  exporter.
- **Registry order is a linear extension of the prereq lattice.** `graph.check`
  enforces it on every write, so a concept can never be sequenced before
  something it needs.
- **Every op that changes a file is registered with `writes=True`**, so
  `ops.call` snapshots first. One registered without it is a bug — `watch.py`
  checks it against its own `WRITE_OPS` list.
- 🔴 **Within ONE override layer the exporter keeps the LAST record per id, no
  merge.** `drill_update` therefore writes the full merged record; a bare
  `{id, field}` once dropped a drill's test cases (watch.py guards it).
- 🔴 **Study ids are namespaced by course** (`<course>.<local>`, diagrams
  `<course>-<local>`). `study_apply` replaces only what the course owns in the
  shared pack and refuses a prefix that a builder already owns
  (`.contrib/applied.json`). A pack rebuild drops applied courses → re-run
  `study_apply`. Since 2026-11-20 the live pack is COMPILED from course folders
  (`This-Directory-Only/courses-private/<id>/`, SPEC_ONE_COURSE_MODEL P3):
  `study_apply` then takes the course into its folder (export the first time,
  `adopt` after), else the Oracle deploy refuses on `course_folders.py check`.
- 🔴 **`study_publish` sends only the files the course references** (each
  source's file, each diagram's picture). The owner id lives in
  `.content-mcp/publish-key` (600): made by the first publish, or a named key
  stored with `set-publish-key --key -` — never an op argument.
- The pipeline must run under `This-Directory-Only/backend/.venv/bin/python3`.
  Bare `python3` has no torch: every torch drill validates as broken and
  `expected_output` is left stale instead of recomputed.

## Extension Points
- New tool → one `@op(...)` in `ops.py` with a handler. It shows up in the MCP
  tool list and as a `dd-content` subcommand automatically; add nothing to
  `server.py` or `cli.py`.
- New content layer (say, the `notes/` metadata files) → a module beside
  `lessons.py`, then ops that call it.
- New gate to run after edits → an entry in `pipeline.STEPS` or `pipeline.AUDITS`.

## Known Issues, Recurring Bugs, and Pain Points (and How to Prevent Them)

- **The snapshot can capture a mess** — `ACTIVE (by design)`
  - When it happens: content is broken, nobody notices, and a write the next day
    rotates the snapshot over the last good copy.
  - Symptom: `backup_restore` restores the same breakage.
  - Root cause: Seth asked for exactly one backup about a day old, and one
    snapshot cannot be both "yesterday" and "the last known-good".
  - Prevention/fix: run `pipeline_check` before ending a session — a change that
    has not passed it has not landed. `backup_restore` also parks the current
    tree at `.content-mcp/pre-restore.tar.gz`, so a restore is itself undoable,
    and git remains the real history.
  - Status: `ACTIVE` — accepted trade for a backup an author can reason about.

- **A write that passes here can still fail the deploy** — `ACTIVE`
  - When it happens: a new drill uses a function no lesson at or before its
    concept teaches, or one that appears in zero ARENA notebooks.
  - Symptom: the prerequisite or ARENA-grounding ratchet fails later.
  - Root cause: those guards live in the folder watchers, not in the file write.
  - Prevention/fix: run `pipeline_watchers` after authoring, not just
    `pipeline_check`.
  - Status: `ACTIVE`.

## Recent Changes
- 2026-12-06: **Course recipe + guard on Study courses** (Seth). New `content_mcp/study_design.py`, tools `study_design_guide` / `study_design_read` / `study_design_set`: the recipe record (COURSE_RECIPE.md scope, candidate ledger, nodes, evidence, dependencies, semantic links, revision) lives in course.json `design`, plus `directness` (end task, counted demands, which demands each concept serves). Guards: `study_concept_add` refused until scope + directness pass (`scripts/study_course.py scope`), the concept is a keep/split/merge output, serves a demand and has a node; `study_question_add` refused until each measured concept has a node. The full check is backend `contrib_recipe.py` inside `contrib_merge.check`, so `study_check`, `study_apply` and the server publish refuse the same gaps (course_recipe.py's own schema + static checks, loaded by path; the image and kit ship it). Pre-recipe courses are grandfathered in `contrib_recipe_legacy.json` until they add a record; never add an id. Code courses (`course_create`/`drill_add`) not covered yet. Tests: `backend/scripts/test_contrib_recipe.py`. 63 tools.
- 2026-11-21: multi-part (staged) questions can be authored. `study_question_add` takes format `staged` with `parts` = part objects (dropdown, multiple choice, code, written, proof/rubric); `study_staged.py` shapes them and fills option ids; new read-only tool `study_staged_guide` returns the part fields, the choice of answer type and a complete example. `study_check` / `study_apply` now RUN each code part on the author's machine (`scripts/study_course.py` → backend `staged_code.py`): the model code must pass its own tests and the starter must not. The server's publish never runs contributed code; it does check that a part's `concept` belongs to the course. Format `code` is refused with a pointer to `drill_add`. `study_publish` runs the code parts first and sends nothing if one fails or cannot be run (closed by default: no runner = an error). 🔴 Code parts execute on the author's computer, so `study_fork` marks a fork that carries someone else's code parts (`code_from_fork` in course.json) and check / apply / publish refuse it until the owner has read them and called `study_code_trust`. A course that arrives another way (a pull, a copied folder) is not marked: read its code parts before checking it. Review: `scripts/content_review/20261121-staged-authoring-astra.md`. **Sandbox (same day):** where bubblewrap is installed (Linux) every code-part run is jailed: no network, and a file system holding only the system's read-only `/usr`, the Python it runs under and one empty temp folder. Elsewhere it is a plain child process and `study_check` says so in `warnings`. The public kit now ships the runner (`ops/course-kit/publish.py`). Publish also refuses a concept filed under another course's section, and any passage, source, picture or prerequisite that is not the course's own. **One coding exercise on its own (Seth, same day):** `study_question_add` takes format `code` = {prompt, targets: [one concept], starter, code, tests, setup?} and stores it as a multi-part question with ONE code part; the pack rule (`staged_rules.problems`) takes one step only when it is code. Before, the tool refused it and pointed at `drill_add`, which writes to the coding bank, not to the author's course.
- 2026-11-21: `prereq_gate` runs under `paths.python_for_content()` like every other step (it used the backend venv path directly and was skipped when that was missing). When a step is skipped, `pipeline_check` still returns ok but names it in `not_run`, so a green result no longer hides a gate that did not run. Open (Seth's call): the public course kit ships neither the gate nor the modules `study_check` now imports; publishing them would also publish the list of older course ids.
- 2026-11-20: `pipeline_check` ends with step `prereq_gate`: taught-before-used for the coding courses through the one course gate (`backend/scripts/course_gate_report.py --gate`), the same entry the watchers and pack paths call. Skipped where there is no backend checkout (the course kit); `pipeline_watchers` carries the ratchet there.
- 2026-11-10: Colab edition unwired: `pipeline_check` no longer runs the `colab` step and `paths.COLAB_NOTEBOOKS_SCRIPT` is gone (generator backed up under tag `backup/colab-removal-2026-11-10`). Order is now export → compile → qmatrix → symbols → validate → audit_bank.
- 2026-11-09: In-app notebooks DELETED (Seth: "all notebooks removed"): `pipeline_check` no longer runs the `notebooks` step (`scripts/compile_web_notebooks.py` → `lessons/notebooks/`), and `paths.WEB_NOTEBOOKS_SCRIPT` is gone. Order is now export → compile → colab → qmatrix → symbols → validate → audit_bank.
- 2026-11-09: Flashcards discouraged, not banned (Seth): `study_course_create`, `study_question_add` and `study_diagram_add` share one `FLASHCARDS` note in `ops_study.py`. It tells the AI never to suggest card, image-occlusion `label` or recall questions unless the user explicitly asks; if asked, it says first that they train recall rather than reasoning, then writes them. `study_check` still refuses them until the course is exempted in `question_rules_courses.json` with that request as the reason (first: `private_course`). CONTRIBUTING says the same.
- 2026-11-04: Draft sync (`content_mcp/activity.py`, hooked in `ops.call`) + `progress_note` tool: the kit reports each write, `study_check` and note, with the current draft, to the server's activity store (`backend/app/concept_tutor/contrib_activity.py`), so Seth can follow a course being built and do post-mortems. On by default, disclosed in the kit prompt and CONTRIBUTING; opt-out file/env; never on in the private repo. 57 tools.
- 2026-10-26: `study_fork` (`content_mcp/study_fork.py`) copies a Study course to a new id — from this checkout or (`live=true`) any PUBLIC course published live, via the server's `GET /contrib/<id>/export` — renaming every `<course>.` id (dict keys too: `prereqs`) and `study-courses/<course>/` path; drops `private_to`/`default_on`; lists No-Derivatives sources. `study_whoami` says your contributor id and whether it is an admin (admins replace/unpublish any contributed course; Seth grants it with `ops/contrib-admins/admins.py`). 55 tools.
- 2026-10-26: Editing password REMOVED (Seth). `auth.py`, `auth.json`, `content_login`/`content_logout`, CLI `login`/`logout`/`set-password` deleted; `needs_auth`/`spec.auth` renamed `writes` (still drives the pre-write snapshot); a stray `token` arg is ignored. Same day, live publishing opened too: the server takes any 20+-char `X-Contrib-Key` as an owner id (`anon-<hash>`; named keys keep their names) and `study_publish` makes one on first use. `.content-mcp/` must stay gitignored (it holds the owner id). 53 tools.
- 2026-10-25: `study_check` now refuses a course id that is a prefix of another course's id at a `.` or `-` (`private_course-en` vs `private_course`), against the base pack's courses and every `study-courses/*` folder (`study_images._id_clash`, same rule as the backend's `contrib_merge.owned`). Before, only the server's `study_publish` refused it.
- 2026-10-22: `study_publish` / `study_unpublish` / `study_publish_status` (`content_mcp/study_publish.py`, stdlib urllib) + CLI `set-publish-key`: a Study course goes LIVE on deltadrills.com (default `channel: stable`; `beta` for tests) through the backend's `/api/conceptual/tutor/contrib/*` — no PR, no deploy. 55 tools.
- 2026-10-21: Whole-course authoring tested end to end in a scratch kit. New: `course_create`/`course_add_unit`, `image_add/list/remove`, `problems_*` (MC), `atom_list`/`atom_add`/`drill_tag` (+ `drill_add atoms=`), `graph_add_kc answer_secs`, and 12 `study_*` tools for Study courses incl. image occlusion (preview PNG with grid + numbered boxes). `pipeline_check` order is now export → compile → colab → notebooks → qmatrix → symbols → validate → audit_bank. Fixed: `drill_update` wiped every other override field; `drill_add`/`drill_update` warn on a starter that does the work.
- 2026-10-07: Public course kit (`ops/course-kit/`). Interpreter order is now backend venv -> `DELTA_DRILLS_PYTHON` -> `<repo>/.venv` (the kit's venv) -> `python3`, in `paths.python_for_content()` and both `bin/` scripts. `set-password --password -` reads stdin. The kit ships NO `auth.json`, so its users set their own password. `CONTRIBUTING-CONTENT.md` covers both repos.
- 2026-09-02: Created. 28 tools over lessons/graph/drills/pipeline/backup, an
  MCP stdio server and the `dd-content` CLI generated from one registry,
  password-gated writes, and a single rolling ~24h content snapshot. Registered
  for Claude Code in the repo's `.mcp.json`.
