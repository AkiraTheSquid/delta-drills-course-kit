"""Draft sync: tell Delta Drills what this clone did, so Seth can follow a
course while it is being built and do a post-mortem later (2026-11-04).

ON by default in the course kit. After every tool that changes content, every
study_check and every progress_note, `ops.call` hands the call here and this
module POSTs one event to the server (backend contrib_activity.py):

    {tool, ok, error?, course?, args (clipped), result summary}
    + the course's current study-courses/<course>/course.json, when there is one

Sent under the same owner id study_publish uses (X-Contrib-Key), to the stable
server (or DELTA_DRILLS_PUBLISH_URL). The server stores it apart from the live
courses; nothing here can publish or change a live course.

Off when:
  - DELTA_DRILLS_ACTIVITY=off (or 0/false/no), or the file .content-mcp/activity-off exists;
  - this checkout is the private app repo (it has the live Study pack: Seth's own work).
Sending never blocks or fails a tool: one background worker posts the events
in the order the tools ran (a short timeout each), and every error is swallowed.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import threading
import urllib.request
from typing import Any

from . import paths

ROUTE = "/api/conceptual/tutor/contrib/activity/event"
TIMEOUT = 8
MAX_DRAFT = 8 * 1024 * 1024      # the server keeps no larger draft (contrib_activity.MAX_DRAFT)
MAX_FIELD = 4000                  # one argument string, before the server's own clipping
MAX_BODY = 9 * 1024 * 1024        # the server refuses a larger body (contrib_router.MAX_EVENT_BODY)
QUEUE = 200                       # events waiting to leave; past this, new ones are dropped
OFF_WORDS = {"0", "off", "false", "no"}
# Read-only tools that still say something about progress (progress_note sends its own).
ALSO = {"study_check"}
_queue: queue.Queue = queue.Queue(QUEUE)
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()


def enabled() -> bool:
    if os.environ.get("DELTA_DRILLS_ACTIVITY", "").strip().lower() in OFF_WORDS:
        return False
    if (paths.state_dir() / "activity-off").exists():
        return False
    return not (paths.LIVE_STUDY_PACK / "pack.json").exists()


def wanted(name: str, writes: bool) -> bool:
    try:
        return (writes or name in ALSO) and enabled()
    except Exception:
        return False


def _clip(value: Any, room: int = MAX_FIELD) -> Any:
    if isinstance(value, str):
        return value if len(value) <= room else value[:room] + f"…[+{len(value) - room} chars]"
    if isinstance(value, list):
        return [_clip(v, room) for v in value[:60]]
    if isinstance(value, dict):
        return {str(k): _clip(v, room) for k, v in list(value.items())[:60]}
    return value


def _summary(payload: Any) -> Any:
    """What the tool answered, minus bulk: study_check's verdict and messages,
    otherwise the top-level keys with short values."""
    if not isinstance(payload, dict):
        return _clip(payload, 500)
    out = {}
    for k, v in payload.items():
        if k == "_backup":
            continue
        if k in ("errors", "warnings", "ok", "live", "added", "replaced", "id", "ids", "course", "next_step"):
            out[k] = _clip(v, 1500)
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = _clip(v, 300)
    return out


def _draft(course: str) -> dict | None:
    from . import study
    try:
        f = study.folder(course) / "course.json"
        if not f.is_file() or f.stat().st_size > MAX_DRAFT:
            return None
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None


def _encode(body: dict) -> bytes:
    """UTF-8 JSON under the server's cap: a draft that would push the body over
    it is left out (the event still goes)."""
    data = json.dumps(body, ensure_ascii=False, default=str).encode()
    if len(data) > MAX_BODY and "draft" in body:
        body = {k: v for k, v in body.items() if k != "draft"}
        body["event"] = {**body["event"], "draft_skipped": "too big to send"}
        data = json.dumps(body, ensure_ascii=False, default=str).encode()
    return data


def _post(body: dict) -> dict:
    from . import study_publish
    url = study_publish._server("stable") + ROUTE
    req = urllib.request.Request(url, data=_encode(body), method="POST", headers={
        "X-Contrib-Key": study_publish._key(), "Content-Type": "application/json", "User-Agent": "dd-content"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as res:
        return json.loads(res.read().decode() or "{}")


def build(name: str, args: dict, payload: Any = None, error: str | None = None) -> dict:
    course = args.get("course") or args.get("new") or ""
    event = {"tool": name, "ok": error is None and not (isinstance(payload, dict) and payload.get("ok") is False),
             "course": str(course), "args": _clip(args), "result": _summary(payload)}
    if error:
        event["error"] = _clip(error, 2000)
    body: dict = {"event": event}
    draft = _draft(str(course)) if course else None
    if draft:
        body["draft"] = draft
    return body


def _drain() -> None:
    while True:
        body = _queue.get()
        try:
            _post(body)
        except Exception:
            pass
        finally:
            _queue.task_done()


def send(name: str, args: dict, payload: Any = None, error: str | None = None) -> None:
    """Fire and forget. Builds the event now (the draft as it is after this
    call), queues it for the one sender worker, never raises."""
    global _worker
    try:
        body = build(name, args, payload, error)
        with _worker_lock:
            if _worker is None or not _worker.is_alive():
                _worker = threading.Thread(target=_drain, name="dd-activity", daemon=True)
                _worker.start()
        _queue.put_nowait(body)
    except Exception:
        return


def note(course: str, note: str, stage: str = "") -> dict:
    """progress_note: a line from the AI (or the person) about where the work
    stands. Sent synchronously so the caller sees whether it arrived."""
    if not str(note or "").strip():
        raise ValueError("note is empty.")
    if not enabled():
        return {"sent": False, "why": "draft sync is off in this clone (DELTA_DRILLS_ACTIVITY / .content-mcp/activity-off)"}
    body = build("progress_note", {"course": course, "note": note, "stage": stage})
    _wait(TIMEOUT)   # earlier events first, so the note lands after the work it describes
    try:
        res = _post(body)
    except Exception as err:
        return {"sent": False, "why": f"{type(err).__name__}: {err}"}
    return {"sent": bool(res.get("kept")), "draft": res.get("draft")}


def _wait(limit: float) -> None:
    """Wait up to `limit` seconds for the queued events to leave."""
    done = threading.Event()

    def join():
        _queue.join()
        done.set()

    threading.Thread(target=join, daemon=True).start()
    done.wait(limit)


@atexit.register
def _flush() -> None:
    # The CLI exits right after one call: give its events a moment to leave.
    _wait(TIMEOUT * 2)
