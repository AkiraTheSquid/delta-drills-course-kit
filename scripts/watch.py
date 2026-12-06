"""watch.py — health checks for the lesson toolchain

`validate_lessons.py` is the release gate for lesson content and
`compile_lessons.py` writes the JSON the app serves, so a break here is
silent: the lessons keep rendering from the last compile while the gate that
would have caught bad content no longer runs.

The invariant with teeth is that this validator grades the way the RUNTIME
grades. It re-implements a slice of `backend/app/code_runner.py`, and every
time the two drift, a lesson either fails here for a reason that cannot
happen in the sandbox, or passes here and breaks for a learner. Both have
happened (see README: expected-setup fallback, numpy preamble), so the drift
is checked rather than remembered.

Runs via `mod watch` — exit 0 = PASS, exit non-zero = FAIL.
"""
import multiprocessing
import sys
import os
from concurrent.futures import ProcessPoolExecutor

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_DIR, '..'))
sys.path.insert(0, _DIR)


# ── Import checks ──────────────────────────────
def check_imports():
    """The lesson toolchain must import — these are run by hand and by deploy."""
    import lesson_lib  # noqa: F401
    import validate_lessons  # noqa: F401
    import compile_lessons  # noqa: F401


# ── Public API checks ─────────────────────────
def check_public_api():
    """Names validate_lessons.py and compile_lessons.py import from lesson_lib."""
    import lesson_lib
    for name in ('LESSONS_DIR', 'REPO', 'all_kp_paths', 'code_fences',
                 'load_bank', 'load_registry', 'parse_kp', 'split_items'):
        assert hasattr(lesson_lib, name), f'lesson_lib lost {name}'

    import validate_lessons
    for name in ('grade_against_bank', 'run_code', 'values_equal'):
        assert callable(getattr(validate_lessons, name, None)), \
            f'validate_lessons.{name} is not callable'


# ── Invariant checks ──────────────────────────
def check_invariants():
    import validate_lessons

    # Both mirrorings are checked by GRADING something, not by reading the
    # source: a check that greps for `import numpy as np` still passes if the
    # call is deleted and the comment stays, which is precisely the drift it
    # exists to catch.
    def graded(solution, setup, call, expected_expr, expected_setup=None):
        case = {'setup_code': setup, 'call': call, 'expected_expr': expected_expr}
        if expected_setup is not None:
            case['expected_setup_code'] = expected_setup
        return validate_lessons.grade_against_bank(
            solution, {'exercise': {'test_cases': [case]}})

    # Mirror 1: the runtime preamble always provides numpy, so a fixture may
    # use it even in a torch drill — np.load is the only route to the ARENA
    # image. A torch solution imports torch, never numpy, so if the validator
    # does not seed numpy itself this setup dies with NameError.
    failures = graded('def solve(x):\n    return x * 2\n',
                      'v = np.array([1, 2, 3])', 'list(solve(v))', '[2, 4, 6]')
    assert not failures, (
        'grade_against_bank no longer seeds numpy — torch-dialect lessons whose '
        f'fixtures load /delta_numbers.npy will fail here but pass in the sandbox: {failures}'
    )

    # Mirror 2: expected_expr is evaluated against a FRESH setup run, so a
    # solution that mutates its input cannot poison its own expectation. This
    # solution empties the list it is handed; the expectation only holds if
    # setup is re-run before expected_expr is evaluated.
    failures = graded('def solve(xs):\n    out = list(xs)\n    xs.clear()\n    return out\n',
                      'xs = [1, 2, 3]', 'solve(xs)', 'xs')
    assert not failures, (
        'grade_against_bank stopped re-running setup before expected_expr — '
        f'in-place drills will grade differently here than in prod: {failures}'
    )

    case = {'setup_code': 'x = 3', 'call': 'solve(x)', 'expected_expr': '3.0',
            'assert_code': 'assert type(result) is float'}
    question = {'exercise': {'test_cases': [case]}}
    assert not validate_lessons.grade_against_bank('def solve(x): return float(x)', question)
    assert validate_lessons.grade_against_bank('def solve(x): return x', question), \
        'hidden scalar-type assertions must reject numerically equal wrong types'

    # The bank fixture path rewrite has to point at a file that exists, or every
    # ARENA-image lesson fails with a confusing FileNotFoundError.
    assert os.path.exists(validate_lessons.NUMBERS_NPY), (
        f'NUMBERS_NPY missing: {validate_lessons.NUMBERS_NPY}'
    )


# ── Solution / prerequisite ratchet ───────────
def check_solution_prereq_ratchet():
    """No drill may require syntax its own concept has not been taught yet.

    `audit_solution_prereqs.py` reads every solution in the bank, collects
    every function, method, attribute and language construct it uses, and asks
    the prerequisite lattice whether a lesson for it exists AT OR BEFORE that
    drill's concept. `a.T` on the first concept of the course is the case this
    was built for: eight faded drills asked for it, the page that teaches
    transposition sat four lessons later, and nothing failed.

    Widened 2026-08-29 from the solution alone to every surface — the solution
    AND the problem the learner is handed. A starter is not just a faded
    solution: at the worked rung it IS the code, and it carries scaffold lines
    the solution never shows. That widening is what took the known backlog from
    646 to 1464.

    The corpus carries a large backlog, so this is a RATCHET, not a gate:
    `solution_prereq_baseline.json` records what is already broken and this
    fails only on something NEW. Fixing content leaves stale entries behind —
    those are reported by the audit, not failed on, because a shrinking
    baseline should never turn the build red.
    """
    import audit_solution_prereqs as A
    from guard_checks import one_gate

    # Through the one course gate (backend app/course_model/gate.py), the
    # same entry check_pack and every pack path call.
    new = one_gate().code_new()
    assert not new, (
        f'{len(new)} drill(s) require syntax their concept has not reached: '
        + '; '.join(new[:6])
        + '  — teach it earlier, retag the drill, or rewrite the solution. '
          'Re-recording the baseline is admitting the debt, not fixing it.')

    # The check has to actually be able to see the case it exists for. This is
    # the shape of the original bug, asserted against live data rather than
    # remembered: transposition is taught somewhere, and somewhere LATER than
    # the course's first concept.
    declared, kc_of_page = A.declaring_kcs()
    rank = A.lesson_order(kc_of_page)
    owner = A.owner_of('Tensor.T', declared, rank)
    assert owner is not None, 'no lesson declares Tensor.T — the audit is blind to it'
    first = 'torch.tensor-model'
    assert rank.get(owner, -1) > rank.get(first, 0), (
        f'Tensor.T is owned by {owner}, which no longer sits after {first}; '
        'if that is deliberate, this assertion is the thing to update')


def check_symbol_index_is_current():
    """lessons/question_symbol_kcs.json must match what the bank would build now.

    The runtime syntax gate (backend/app/symbol_gate.py) reads that file to
    hold a drill back until every KC that teaches a symbol it uses is learned
    or read. A stale index gates on last month's symbols: a drill rewritten
    to use `torch.arange` ships ungated, a page that stopped declaring
    something keeps blocking on it. Regenerate with
    scripts/build_symbol_prereqs.py whenever questions.json, qmatrix_tags.json
    or a KP's `new_syntax:` changes.
    """
    import json
    import build_symbol_prereqs as B

    want = json.dumps(B.build(), indent=1, sort_keys=True) + '\n'
    have = B.OUT.read_text(encoding='utf-8') if B.OUT.exists() else ''
    assert have == want, (
        f'{B.OUT.name} is stale — run python3 scripts/build_symbol_prereqs.py')


def check_solution_symbol_coverage():
    """The collector must not walk past a construct without naming it.

    "Every function whatsoever needs a prerequisite" is only a guarantee while
    nothing is invisible to the pass that collects them. A drill written with a
    construct the collector has no visitor for would sail through the ratchet
    reporting nothing, which is the worst possible failure for a guard: green,
    and blind.
    """
    import json
    import solution_symbols as S
    import audit_solution_prereqs as A

    bank = json.loads(A.QUESTIONS.read_text(encoding='utf-8'))
    questions = bank if isinstance(bank, list) else bank.get('questions', bank)
    # The prerequisite audit skips a lesson-less course's drills outright
    # (A.LESSONLESS_PREFIXES), so their constructs are not its to see.
    qmatrix = json.loads(A.QMATRIX.read_text(encoding='utf-8'))
    questions = [q for q in questions if not A.is_lessonless(
        (qmatrix.get(str(q.get('id'))) or {}).get('target_kcs') or [])]
    sources = [q.get('answer_code') or '' for q in questions]
    sources += [q.get('starter_code') or '' for q in questions]
    missed = S.unhandled_node_types(sources)
    assert not missed, (
        f'solution_symbols has no visitor for {sorted(missed)} — a drill uses '
        'it and the prerequisite audit cannot see it. Add a visitor, or list '
        'the node in STRUCTURAL with the reason it teaches nothing.')

    # And the collector must still see the thing it was built for.
    assert 'Tensor.T' in S.collect('def solve(a):\n    return a.T\n'), \
        'attribute access stopped being collected — a.T is the case this exists for'


def check_arena_grounding_ratchet():
    """No drill may teach a function ARENA never uses.

    ARENA is what the course exists to prepare people for, so it is the source
    of truth for what is worth teaching, and the test is empirical: a library
    symbol appearing in ZERO of the 458 notebooks is attention spent on
    something no learner will ever need. `torch.einsum` is the case this was
    built for — 69 of our drill solutions are written in it and the corpus does
    not contain one notebook that uses it; ARENA writes `einops.einsum`, whose
    arguments come in a different order.

    A RATCHET, like the prerequisite check above: `arena_grounding_baseline.json`
    holds the existing backlog and this fails only on something NEW.
    """
    import guard_checks

    guard_checks.check_arena_grounding()


def check_declared_symbols_are_drilled():
    """Every symbol a concept declares must be drilled twice ON that concept.

    A KP page's `new_syntax:` is the graph claiming that mastery of the
    concept includes mastery of the symbol, and both mastery models take that
    literally: one estimate per concept, and the lattice gates on it. So a
    declared symbol with no drills of its own is marked learned on evidence
    collected about something else. `numpy.random-generator` declares ten and
    drills five, across three questions.

    A RATCHET like the two above, with one addition: the baseline records the
    drill COUNT, so deleting the single drill that was holding a symbol at one
    fails even though the symbol was already known debt.
    """
    import guard_checks

    guard_checks.check_symbol_coverage()


def check_arena_index_is_current():
    """The frozen corpus summary must still describe the corpus on disk.

    The grounding guard answers from `arena_symbol_index.json` rather than
    rescanning 458 notebooks, which is what makes it fast enough for a
    watcher. The cost of that is an artifact that can go stale in silence, and
    a stale guard is worse than none — it keeps answering, confidently, about
    a corpus that is no longer there. Only the notebook COUNT is verified
    here; recomputing the symbols needs torch, and this is the failure that
    actually happens (the corpus is updated, or moved, and nobody re-ran the
    scan).
    """
    import guard_checks

    guard_checks.check_arena_index_is_current()


def check_graph_structure_ratchet():
    """The lattice must record the dependencies the content actually has.

    `audit_graph_structure.py` asks four structural questions the other audits
    cannot: registry/atom-graph sanity (cycles, dangling ids, encompassing
    weights the runtime silently drops), ORDER-ONLY dependencies (a drill uses
    a symbol taught earlier in course order with NO prerequisite path behind
    it — the prereq ratchet is blind to this by design, it ranks by order),
    duplicate moves on one rung (two solutions identical after normalization),
    and rung-difficulty inversions. Backlog exists, so: RATCHET —
    `graph_structure_baseline.json` records it, this fails only on new debt.
    """
    import audit_graph_structure as G

    findings = G.find()
    known = G.load_baseline()
    assert known is not None, (
        'graph_structure_baseline.json is missing — re-record it with '
        'audit_graph_structure.py --write-baseline')
    new = sorted({f["key"] for f in findings} - known)
    assert not new, (
        f'{len(new)} new graph-structure finding(s): ' + '; '.join(new[:6])
        + '  — add the edge, differentiate the drill, or argue the baseline.')

    # Detector health, corpus-independent (codex round 1: asserting the
    # CORPUS still has edge-missing debt meant the ratchet could never
    # reach clean). Synthetic cases instead: the duplicate detector must
    # collapse a rename+numeric change, refuse the empty program, and
    # the ancestor walk must be transitive and directional.
    same = 'def f(x):\n    return x + 1\n'
    also = 'def g(y):\n    return y + 2\n'
    assert G._move_hash(same) == G._move_hash(also), 'move-hash went blind'
    assert G._move_hash('') is None, 'empty program must not hash'
    anc = G._ancestors({'a': [], 'b': ['a'], 'c': ['b']})
    assert anc['c'] == {'a', 'b'} and anc['a'] == set(), 'ancestor walk broken'


def check_prose_prereq_ratchet():
    """No page may USE a word before the page that defines it — prose twin of
    the solution-prereq ratchet. Vocabulary comes from lessons/glossary.js
    (already term->KC mapped, guarded by watch_jargon.py); this only asks the
    ordering question, over prose with all code stripped. RATCHET against
    `prose_prereq_baseline.json`; fails on new debt only.
    """
    import audit_prose_prereqs as P

    findings = P.find()
    known = P.load_baseline()
    assert known is not None, (
        'prose_prereq_baseline.json is missing — re-record it with '
        'audit_prose_prereqs.py --write-baseline')
    new = sorted({f["key"] for f in findings} - known)
    assert not new, (
        f'{len(new)} page(s) use a term before its defining page: '
        + '; '.join(new[:6])
        + '  — reword, define earlier, or argue the baseline.')

    # Detector health: the audit exists because kp-dots-and-imports (py-0)
    # says "tensor" one lesson before torch.tensor-model defines it. That is
    # baselined debt; assert the detector still SEES it while it exists, and
    # allow a clean corpus once the page is reworded and the baseline shrunk.
    if known:
        assert findings, (
            'baseline lists prose debt but the audit found NOTHING — the '
            'detector went blind (glossary parse, prose stripping, or rank '
            'lookup broke), it did not heal 41 pages at once')


# ── Run all checks ────────────────────────────
if __name__ == '__main__':
    # These checks are written as asserts, which `python -O` strips entirely —
    # a stripped run reports success having verified nothing. Refuse instead.
    if not __debug__:
        print('FAIL: watch.py needs assertions enabled (do not run under -O)',
              file=sys.stderr)
        sys.exit(1)
    checks = [check_imports, check_public_api, check_invariants,
              check_solution_prereq_ratchet, check_solution_symbol_coverage,
              check_symbol_index_is_current,
              check_arena_grounding_ratchet, check_declared_symbols_are_drilled,
              check_arena_index_is_current, check_graph_structure_ratchet,
              check_prose_prereq_ratchet]
    # The ratchets independently read the same large content corpus. Running
    # them one after another makes this lightweight watcher exceed Modulario's
    # ten-second scoped-watch budget, even though each check passes. Keep the
    # import/API/invariant checks first, then run the corpus scans in forked
    # workers so their read-only work overlaps.
    for fn in checks[:3]:
        try:
            fn()
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e}", file=sys.stderr)
            sys.exit(1)

    remaining = checks[3:]
    try:
        context = multiprocessing.get_context('fork')
        with ProcessPoolExecutor(
            max_workers=len(remaining), mp_context=context
        ) as pool:
            futures = [(fn, pool.submit(fn)) for fn in remaining]
            for fn, future in futures:
                try:
                    future.result()
                except Exception as e:
                    print(f"FAIL {fn.__name__}: {e}", file=sys.stderr)
                    sys.exit(1)
    except (AttributeError, ValueError, RuntimeError):
        # Keep watcher usable on platforms without fork support.
        for fn in remaining:
            try:
                fn()
            except Exception as e:
                print(f"FAIL {fn.__name__}: {e}", file=sys.stderr)
                sys.exit(1)
