/* ================================================================
   STUDY — A CODE PART of a staged question (kind "code"; Seth
   2026-11-03, mockup G; backend staged.py).

   The learner writes a function in a small editor and presses ▶ Run:
   the code really runs, on the drills' runner (practice/runner.js
   DeltaRunner.runSnippet: the backend when signed in, else Pyodide in
   the browser). Under the editor:

     · Output: what the code printed, then any error as "Line N: …".
     · the part's tests, one AMBOSS row each: ✓/✗, the call, → expected.
       A failed row opens to what it returned and, for a known wrong
       value, the named mistake (`mistakes`).

   Runs are free and post nothing. The part LOCKS (posts `code` =
   {passed, total, src}) when a Run passes every test, on Show solution
   (`gave_up`, the last Run's share counts), or when its clock runs out
   (study_staged.js timedOut → `pending`). No Submit (Seth 2026-11-03:
   "what's the point of the submit button").

   One program per Run: the part's `setup`, then the learner's code, in a
   fresh namespace; then each test's `call` against its `expect`
   (floats with a tolerance). Its results come back on one sentinel line
   after whatever the learner printed.

   🔴 textContent only, as study_view.js.
   ================================================================ */
(() => {
  const V = () => window.DDTutorView;
  const SENT = "__DD_TESTS__";
  const MAX_OUT = 10000;   // characters of printed output kept on screen
  const runs = new Map();  // part key → {code, out, err, tests, ran, running}
  const STORE = "dd-code:";

  const saved = (key) => { try { return localStorage.getItem(STORE + key); } catch { return null; } };
  const keep = (key, code) => { try { localStorage.setItem(STORE + key, code); } catch { /* not kept */ } };
  const forget = (key) => { try { localStorage.removeItem(STORE + key); } catch { /* not kept */ } };

  function state(key, c, locked) {
    if (!runs.has(key)) {
      const code = locked ? (c.result?.src || c.starter) : (saved(key) ?? c.starter);
      runs.set(key, { code, out: null, err: "", tests: null, ran: null, running: false });
    }
    return runs.get(key);
  }

  const PY = String.raw`
import json as _dd_json, math as _dd_math, traceback as _dd_tb
_dd_ns = {"__name__": "__main__"}
_dd_res = {"err": "", "tests": []}

def _dd_line(e):
    if isinstance(e, SyntaxError) and e.filename == "<your code>":
        return e.lineno
    n = None
    for f in _dd_tb.extract_tb(e.__traceback__):
        if f.filename == "<your code>":
            n = f.lineno
    return n

def _dd_plain(v):
    return v.tolist() if hasattr(v, "tolist") and not isinstance(v, (str, bytes)) else v

def _dd_eq(a, b):
    a, b = _dd_plain(a), _dd_plain(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # an expect is written as shown (3 decimals): equal on screen = equal
        return _dd_math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) or _dd_show(a) == _dd_show(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_dd_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_dd_eq(a[k], b[k]) for k in a)
    return a == b

def _dd_show(v):
    v = _dd_plain(v)
    if isinstance(v, float) and v == v and (v == 0 or 1e-3 <= abs(v) < 1e6):
        return ("%.3f" % v).rstrip("0").rstrip(".")
    if isinstance(v, float):
        return "%.3g" % v
    if isinstance(v, list):
        return "[" + ", ".join(_dd_show(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(_dd_show(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, dict):   # sorted keys: a mistake is keyed by what shows, whatever order it was built in
        try:
            ks = sorted(v)
        except TypeError:
            ks = list(v)
        return "{" + ", ".join(_dd_show(k) + ": " + _dd_show(v[k]) for k in ks) + "}"
    return repr(v)

def _dd_err(e):
    msg = e.msg if isinstance(e, SyntaxError) else str(e)
    return type(e).__name__ + (": " + msg if msg else "")

try:
    exec(compile(_DD_SETUP, "<setup>", "exec"), _dd_ns)
    exec(compile(_DD_CODE, "<your code>", "exec"), _dd_ns)
except BaseException as e:
    n = _dd_line(e)
    _dd_res["err"] = ("Line %d: " % n if n else "") + _dd_err(e)

for _dd_call, _dd_want in _DD_TESTS:
    if _dd_res["err"]:   # the code itself failed: the tests did not run
        _dd_res["tests"].append({"pass": False, "got": "", "skip": True})
        continue
    try:
        _dd_got = eval(_dd_call, _dd_ns)
        _dd_res["tests"].append({"pass": bool(_dd_eq(_dd_got, eval(_dd_want, _dd_ns))), "got": _dd_show(_dd_got)})
    except BaseException as e:
        _dd_res["tests"].append({"pass": False, "got": _dd_err(e)})

print("\n${SENT}" + _dd_json.dumps(_dd_res))
`;

  // JSON strings are Python string literals; the tests a list of [call, expect] pairs.
  const program = (c, code) => `_DD_SETUP = ${JSON.stringify(c.setup || "")}\n_DD_CODE = ${JSON.stringify(code)}\n`
    + `_DD_TESTS = ${JSON.stringify(c.tests.map((t) => [t.call, t.expect]))}\n${PY}`;

  /* runSnippet's text → {out, err, tests}. No sentinel = the run itself failed (no backend, no Python). */
  function parse(c, res) {
    const text = res?.text || "";
    const at = text.lastIndexOf(SENT);
    if (at < 0) return { out: "", err: text || "The code did not run.", tests: c.tests.map(() => ({ pass: false, got: "Not run" })) };
    const end = text.indexOf("\n", at);
    let data = { err: "", tests: [] };
    try { data = JSON.parse(text.slice(at + SENT.length, end < 0 ? undefined : end)); } catch { /* malformed: nothing passes */ }
    const after = end < 0 ? "" : text.slice(end + 1).trim();   // Pyodide appends stderr after stdout
    const tests = c.tests.map((t, i) => data.tests?.[i] || { pass: false, got: "Not run" });
    return { out: text.slice(0, at).replace(/\n$/, "").slice(0, MAX_OUT), err: [data.err, after].filter(Boolean).join("\n"), tests };
  }

  async function run(c, code) {
    const R = window.DeltaRunner;
    if (!R?.runSnippet) return parse(c, { text: "Python isn't available on this page." });
    try {
      return parse(c, await R.runSnippet(program(c, code), { source: code }));
    } catch (e) {
      return parse(c, { text: String(e?.message || e) });
    }
  }

  const passed = (r) => (r.tests || []).filter((t) => t.pass).length;
  // The source the score comes from: the last Run's, else what is in the editor.
  const tried = (r) => (r ? (r.tests ? r.ran : r.code) : null);

  function testRows(c, r, open) {
    const { h } = V();
    const box = h("div", "mp-ab-rows mp-tests");
    c.tests.forEach((t, i) => {
      const got = r.tests[i];
      const row = h("div", "mp-ab-row " + (got.pass ? "is-right" : "is-wrong"));
      const btn = h("button", "mp-ab-opt mp-test");
      btn.type = "button";
      btn.append(h("span", "mp-test-mark", got.pass ? "✓" : "✗"), h("code", "mp-test-call", t.call),
        h("span", "mp-test-want", `→ ${t.expect}`));
      const ex = h("div", "mp-ab-ex mp-test-ex");
      const p = h("p", null, got.skip ? "Not run: your code stopped with an error (see Output)." : "Returned ");
      if (!got.skip) {
        p.append(h("code", null, got.got));
        if (!got.pass) { p.append(", expected "); p.append(h("code", null, t.expect)); }
        p.append(".");
      }
      ex.append(p);
      const why = !got.pass && t.mistakes?.[got.got];
      if (why) ex.append(V().math(h("p", null, why)));
      const k = `t${i}`;
      const show = () => { ex.hidden = !(k in open ? open[k] : !got.pass); btn.setAttribute("aria-expanded", String(!ex.hidden)); };
      btn.addEventListener("click", () => { open[k] = ex.hidden; show(); });
      show();
      row.append(btn, ex);
      box.append(row);
    });
    return box;
  }

  /* The part's body: editor, Output, test rows; once locked, the solution
     band under them. `onLock(payload)` posts the part. */
  function part(v, { key, onLock, solution }) {
    const { h } = V();
    const c = v.code;
    const locked = !!v.locked;
    const r = state(key, c, locked);
    const open = {};   // test rows opened/closed by hand
    const wrap = h("div", "mp-code-part");

    const ed = h("div", "mp-code");
    const edRow = h("div", "mp-code-ed");
    const gutter = h("pre", "mp-code-gutter");
    gutter.setAttribute("aria-hidden", "true");
    const ta = h("textarea", "mp-code-input");
    ta.spellcheck = false;
    ta.value = r.code;
    ta.readOnly = locked;
    ta.setAttribute("aria-label", "Your code");
    const lines = () => {
      const n = ta.value.replace(/\n$/, "").split("\n").length;
      gutter.textContent = Array.from({ length: n }, (_, i) => i + 1).join("\n");
      ta.rows = Math.max(n, 3);
    };
    lines();
    edRow.append(gutter, ta);
    ed.append(edRow);

    const outBand = h("div", "mp-code-out");
    const testsHolder = h("div");
    const paint = () => {
      const stale = r.running || (r.ran !== null && r.ran !== r.code);
      const body = h("pre", "mp-code-out-body");
      if (r.out || r.err) {
        if (r.out) body.append(r.out);
        if (r.err) body.append(h("span", "mp-code-err", (r.out ? "\n" : "") + r.err));
      } else {
        body.append(h("span", "mp-code-none", r.ran !== null ? "Nothing printed." : "What your code prints shows here."));
      }
      outBand.replaceChildren(h("div", "mp-code-out-h", "Output"), body);
      outBand.classList.toggle("is-stale", stale);
      testsHolder.replaceChildren(...(r.tests ? [testRows(c, r, open)] : []));
      testsHolder.firstChild?.classList.toggle("is-stale", stale);
      if (giveBtn) giveBtn.disabled = r.running;
      if (runBtn) {
        runBtn.disabled = r.running;
        runBtn.textContent = r.running ? "Running…" : "▶ Run";
      }
    };

    let runBtn = null, giveBtn = null;
    if (!locked && onLock) {
      const bar = h("div", "mp-code-bar");
      const give = giveBtn = h("button", "ct-btn ct-btn-ghost", "Show solution");
      give.type = "button";
      give.addEventListener("click", () => {
        if (r.running || r.done) return;
        forget(key);
        r.done = true;
        onLock({ passed: r.tests ? passed(r) : 0, total: c.tests.length, src: tried(r), gave_up: true });
      });
      runBtn = h("button", "ct-btn", "▶ Run");
      runBtn.type = "button";
      runBtn.addEventListener("click", async () => {
        if (r.running) return;
        r.running = true;
        paint();
        const code = r.code;
        const res = await run(c, code);
        if (r.done) return;   // the part locked meanwhile (its clock): this Run is moot
        Object.assign(r, res, { ran: code, running: false });
        paint();
        if (res.tests.every((t) => t.pass)) {   // every test passes: the part locks itself
          forget(key);
          r.done = true;
          onLock({ passed: res.tests.length, total: c.tests.length, src: code });
        }
      });
      bar.append(give, runBtn);
      ed.append(bar);
      ta.addEventListener("input", () => {
        r.code = ta.value;
        keep(key, r.code);
        lines();
        const stale = r.ran !== null && r.ran !== r.code;
        outBand.classList.toggle("is-stale", stale);
        testsHolder.firstChild?.classList.toggle("is-stale", stale);
      });
      ta.addEventListener("keydown", (ev) => {   // Tab indents (4 spaces) instead of leaving the editor
        if (ev.key !== "Tab" || ev.shiftKey || ev.ctrlKey || ev.metaKey || ev.altKey) return;
        ev.preventDefault();
        ta.setRangeText("    ", ta.selectionStart, ta.selectionEnd, "end");
        ta.dispatchEvent(new Event("input"));
      });
    }
    paint();
    // Locked and not run on this page (a reload, or the summary): the tally the server kept.
    if (locked && r.ran === null && c.result) {
      wrap.append(ed, h("p", "ct-status mp-code-tally", `Tests passed: ${c.result.passed} of ${c.result.total}.`));
    } else wrap.append(ed, outBand, testsHolder);

    if (locked) {
      const sol = solution();
      const lead = v.code.timed_out ? "Time ran out on this part." : v.code.gave_up ? "" : null;
      if (lead) sol.prepend(h("p", "mp-ab-lead", lead));
      const model = c.model || "";
      if (model.trim() && model.trim() !== (c.result?.src || "").trim()) sol.append(h("pre", "mp-code-key", model));
      wrap.append(sol);
    }
    return wrap;
  }

  /* What a code part sends when its clock runs out: the last Run's share, the code on screen. */
  function pending(v, key) {
    const r = runs.get(key);
    forget(key);
    if (r) r.done = true;   // a Run still in flight must not lock the next part
    return { code: { passed: r?.tests ? passed(r) : 0, total: v.code.tests.length, src: tried(r) ?? v.code.starter } };
  }

  window.DDTutorCode = { part, pending };
})();
