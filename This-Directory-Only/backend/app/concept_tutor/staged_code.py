"""A staged question's CODE parts, run before they ship (2026-11-21).

A code part (pack.Part kind "code") is scored by the learner's browser: the
part's `setup`, then their code, then each test's `call` against its `expect`
(study_code.js). Nothing checked that the MODEL `code` passes those tests, so a
part could ship that no answer can lock at full marks. `problems` runs it:

  * the model `code` passes every test;
  * the `starter` does not (a part the untouched editor already passes scores 1
    for no work).

ONE harness: the Python program is read out of study_code.js itself (the
`const PY = String.raw` block the browser runs), never a copy, so what passes
here is what passes for the learner.

🔴 This EXECUTES the author's code. It is for the author's own machine: the
content MCP's study_check / study_apply and the course-folder compile. The
server's publish (contrib_merge.check) must never call it: a contributed
course is untrusted input there.

THE BOX. Where bubblewrap (`bwrap`, Linux) is installed each run is jailed
(`_jail`): no network, its own process / user / IPC namespaces, and a file
system that holds only the system's read-only /usr, the Python it runs under and
one empty temp folder it may write to. The home folder, the repo and every key
on the machine are not there to read. The program is mounted read-only and the
run's output goes to a file the PARENT holds open and the jail cannot see, so
the code cannot swap what is read back. An interpreter whose folder would bring
the home folder or this checkout into the jail (`~/bin/python`) is not jailed
(`_homes`). /usr includes /usr/local: machine-wide installs, readable by design.
Without bwrap (macOS, Windows, a
container that forbids namespaces) the run is a plain `python -I` child in an
empty temp folder with a bare environment, a timeout and a file-size limit:
that is tidiness, NOT a sandbox, and `sandboxed()` says which one it is so the
callers can tell the author (study_course.check warns on a pass AND on a
failure). A jail that probed fine and then cannot be built is an error, never
a quiet plain run.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[4] / "Local_Deployed_Shared" / "conceptual" / "tutor" / "study_code.js"
SENT = "__DD_TESTS__"
TIMEOUT_S = 20      # the browser's backend runner stops a Run at 20 s
MAX_OUT = 200_000   # bytes of a run's output read back


_BOX: dict = {}


def _limits() -> None:
    """In the child, before the code starts: no core file, no file over 64 MB."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    except (ImportError, ValueError, OSError):
        pass


def _homes(python: str) -> list[Path] | None:
    """The interpreter's own folders to mount (a venv and the install under it),
    or None when one of them would bring the home folder, this checkout or the
    whole disk into the jail: then there is no jail to offer."""
    homes = {Path(python).absolute().parent.parent, Path(os.path.realpath(python)).parent.parent}
    try:
        keep_out = [Path.home().resolve(), Path(__file__).resolve().parents[4]]
    except (OSError, RuntimeError, IndexError):
        return None
    out = []
    for h in sorted(homes):
        if str(h) == "/usr" or str(h).startswith("/usr/"):
            continue                    # already in the jail
        if not h.is_dir() or h == Path("/") or any(h == k or h in k.parents for k in keep_out):
            return None
        out.append(h)
    return out


def _jail(python: str, box: Path) -> list[str]:
    """The bwrap command line that runs `python` seeing only /usr, its own
    install, the program (read-only) and `box/run` (writable); [] where bwrap is
    missing or the interpreter cannot be mounted safely."""
    bwrap, homes = shutil.which("bwrap"), _homes(python)
    if not bwrap or homes is None:
        return []
    cmd = [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--proc", "/proc", "--dev", "/dev",
           "--tmpfs", "/tmp", "--ro-bind", "/usr", "/usr"]
    for d in ("/bin", "/sbin", "/lib", "/lib32", "/lib64"):          # merged-usr links, or real folders
        if os.path.islink(d):
            cmd += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            cmd += ["--ro-bind", d, d]
    for f in ("/etc/ld.so.cache", "/etc/alternatives"):
        if os.path.exists(f):
            cmd += ["--ro-bind", f, f]
    for h in homes:
        cmd += ["--ro-bind", str(h), str(h)]
    prog = box / "program.py"
    if prog.exists():
        cmd += ["--ro-bind", str(prog), str(prog)]
    return cmd + ["--bind", str(box / "run"), str(box / "run"), "--chdir", str(box / "run")]


def sandboxed(python: str = sys.executable) -> bool:
    """Does a run on this machine go in the jail? Probed once per interpreter by
    running nothing in it: an installed bwrap can still be refused namespaces."""
    if python not in _BOX:
        ok = False
        with tempfile.TemporaryDirectory(prefix="dd-code-probe-") as tmp:
            (Path(tmp) / "run").mkdir()
            jail = _jail(python, Path(tmp))
            if jail:
                try:
                    ok = subprocess.run([*jail, python, "-I", "-c", "pass"], capture_output=True,
                                        stdin=subprocess.DEVNULL, timeout=20).returncode == 0
                except (OSError, subprocess.SubprocessError):
                    ok = False
        _BOX[python] = ok
    return _BOX[python]


def harness() -> str | None:
    """The browser's test program, or None where the page is not in this checkout."""
    try:
        js = HARNESS.read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"const\s+PY\s*=\s*String\.raw\s*`(.*?)`\s*;", js, re.S)
    return m.group(1).replace("${SENT}", SENT) if m else None


def run(part: dict, src: str, python: str = sys.executable, timeout: int = TIMEOUT_S) -> dict:
    """{err, tests: [{pass, got}]} for `src` as the learner's code on this part."""
    py = harness()
    tests = [[t.get("call", ""), t.get("expect", "")] for t in part.get("tests") or []]
    if py is None:
        return {"err": "not run: study_code.js is not in this checkout", "tests": [], "not_run": True}
    # ensure_ascii off: the browser builds the program with JSON.stringify, which keeps
    # a character such as an emoji as itself (escaped, Python would read two surrogates).
    js = lambda v: json.dumps(v, ensure_ascii=False)             # noqa: E731
    program = (f"_DD_SETUP = {js(part.get('setup') or '')}\n_DD_CODE = {js(src)}\n"
               f"_DD_TESTS = {js(tests)}\n{py}")
    with tempfile.TemporaryDirectory(prefix="dd-code-part-") as tmp:
        box = Path(tmp)
        (box / "run").mkdir()
        (box / "program.py").write_text(program, encoding="utf-8", errors="surrogatepass")
        jail = _jail(python, box) if sandboxed(python) else []
        if sandboxed(python) and not jail:
            return {"err": "not run: the sandbox this machine had is gone (bwrap)", "tests": [], "not_run": True}
        posix = os.name == "posix"
        # In the jail where there is one (module docstring). Its own process group, so a
        # timeout stops whatever the code started too; output to an unnamed file this
        # process keeps open, read back up to MAX_OUT, so a noisy part cannot fill memory
        # and the code cannot put another file in its place; a bare environment, so the
        # author's keys and tokens are not in os.environ.
        with tempfile.TemporaryFile() as out:
            try:
                proc = subprocess.Popen([*jail, python, "-I", str(box / "program.py")], stdout=out, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, cwd=box / "run", start_new_session=posix,
                                        preexec_fn=_limits if posix else None,
                                        env={"PATH": "/usr/bin:/bin" if jail else os.environ.get("PATH", ""),
                                             "LANG": "C.UTF-8", "HOME": str(box / "run")})
            except OSError as exc:
                return {"err": f"python could not start ({exc})", "tests": []}
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                return {"err": f"did not finish in {timeout} s", "tests": []}
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL) if posix else proc.kill()
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                proc.wait()
            size = out.seek(0, 2)
            out.seek(max(0, size - MAX_OUT))
            text = out.read().decode("utf-8", errors="replace")
    at = text.rfind(SENT)
    if at < 0:
        return {"err": (text.strip() or "the code did not run")[-400:], "tests": []}
    try:
        res = json.loads(text[at + len(SENT):].splitlines()[0])
    except (ValueError, IndexError):
        return {"err": "the test results could not be read", "tests": []}
    if not isinstance(res, dict) or not isinstance(res.get("tests"), list) or len(res["tests"]) != len(tests):
        return {"err": "the test results could not be read (one row per test expected)", "tests": []}
    return res


def _passes(part: dict, res: dict) -> bool:
    n = len(part.get("tests") or [])
    return not res.get("err") and len(res.get("tests") or []) == n and n > 0 and all(t.get("pass") for t in res["tests"])


def part_problems(tag: str, part: dict, python: str = sys.executable) -> list[str]:
    out = []
    res = run(part, part.get("code") or "", python)
    if res.get("not_run"):
        return [f"{tag}: the model code was NOT run against its tests ({res['err']})"]
    if res.get("err"):
        out.append(f"{tag}: the model code fails before its tests run: {res['err']}")
    else:
        for t, r in zip(part.get("tests") or [], res.get("tests") or []):
            if not r.get("pass"):
                out.append(f"{tag}: the model code fails its own test `{t.get('call')}`: "
                           f"expected {t.get('expect')}, got {r.get('got')}")
    if _passes(part, run(part, part.get("starter") or "", python)):
        out.append(f"{tag}: the starter already passes every test, so the part scores full marks untouched")
    return out


def code_parts(questions) -> list[tuple[str, dict]]:
    """(tag, part) for every code part of every staged question (raw dicts)."""
    return [(f"{q.get('id')} step {i}", p) for q in questions if q.get("format") == "staged"
            for i, p in enumerate(q.get("parts") or [], 1) if isinstance(p, dict) and p.get("kind") == "code"]


def problems(questions, python: str = sys.executable) -> list[str]:
    """Every code part of these questions (raw dicts, as course.json / questions.json hold them)."""
    return [e for tag, p in code_parts(questions) for e in part_problems(tag, p, python)]
