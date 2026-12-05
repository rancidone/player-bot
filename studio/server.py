"""HTTP server, SSE event stream, static asset serving, and auto-reload."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import sys
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse, urlsplit
import webbrowser

from curation import curation
from jobs import Job, JobStore, LOG_BATCH, POLL_INTERVAL
from sessions import read_bookmarks, read_session, session_schema, set_holdout, update_bookmark
from studio.analytics import analytics_payload, training_metrics
from training_events import decode_training_event
from studio.catalog import ROOT, RUNS_DIR, STATIC_DIR, annotate_run, catalog_payload, safe_name
from studio.jobs_api import JOB_BUILDERS, finish_training
from studio.reports import list_reports, read_report, reports_sig
from studio.suggestions import (
    MIN_EXAMPLES, reject_suggestion,
    suggest_bookmarks, suggestion_tags,
)

LOOPBACK_NAMES = {"127.0.0.1", "localhost", "::1"}
# Paths the browser app routes itself (see static/router.js).
APP_ROUTES = {"live", "play", "train", "analytics", "reviewer"}
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


def review_data(directory):
    info, rows = read_session(directory)
    bookmarks = read_bookmarks(directory)
    automatic, pending = curation(directory, info, rows, bookmarks)
    return info, rows, {"bookmarks": bookmarks, "auto_bookmarks": automatic, "event_queue": pending}


class EventBus:
    """Wake event streams when Studio edits the catalog."""

    def __init__(self):
        self.cond = threading.Condition()
        self.seq = 0

    def publish(self):
        with self.cond:
            self.seq += 1
            self.cond.notify_all()

    def wait(self, seen_seq):
        with self.cond:
            if self.seq == seen_seq:
                self.cond.wait(timeout=POLL_INTERVAL)


BUS = EventBus()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_bytes(self, body, content_type, cache="no-store", status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if cache:
            self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", cache=None, status=status)

    def _host_ok(self):
        """Block DNS rebinding: a loopback server only answers to loopback names."""
        bound, port = self.server.server_address[:2]
        try:
            parts = urlsplit("//" + self.headers.get("Host", ""))
            host, host_port = parts.hostname, parts.port
        except ValueError:
            return False
        if host_port != port:
            return False
        if bound in LOOPBACK_NAMES:
            return host in LOOPBACK_NAMES
        # Bound to a specific address or all interfaces: the user chose to expose it.
        return bool(host)

    def _post_ok(self):
        """Only the UI's own page may change things; any website can POST to localhost."""
        if not self._host_ok():
            return False
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return False  # forces a CORS preflight for cross-site requests, which we never grant
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers.get('Host')}":
            return False
        site = self.headers.get("Sec-Fetch-Site")
        return site in (None, "same-origin", "none")

    def _forbid(self):
        self._send_json({"error": "Forbidden: request did not come from the Studio UI."}, status=403)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _events(self, requested_id):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def emit(event, payload):
            message = f"event: {event}\ndata: {json.dumps(payload)}\n\n"
            self.wfile.write(message.encode("utf-8"))
            self.wfile.flush()

        store = self.server.jobs
        seq = -1
        completed = set()
        previous_jobs = None
        previous_reports = None
        current_id = None
        offset = 0
        keepalive_at = time.monotonic() + 15
        try:
            while not self.server.closing.is_set():
                new_seq = BUS.seq
                jobs = store.recent()
                finished = {job["id"] for job in jobs if job["exit_code"] is not None}
                if new_seq != seq or finished - completed:
                    emit("catalog", catalog_payload())
                seq = new_seq
                completed = finished
                if jobs != previous_jobs:
                    emit("jobs", jobs)
                    previous_jobs = jobs
                rep_sig = reports_sig()
                if rep_sig != previous_reports:
                    emit("reports", {"reports": list_reports()})
                    previous_reports = rep_sig
                job_id = requested_id or (jobs[0]["id"] if jobs else None)
                if job_id != current_id:
                    current_id = job_id
                    offset = 0
                if job_id:
                    _, lines = store.read(job_id, offset)
                    if lines:
                        events = {i: event for i, line in enumerate(lines) if (event := decode_training_event(line))}
                        emit("output", {
                            "id": job_id, "offset": offset,
                            "lines": [events[i]["text"] if i in events else line for i, line in enumerate(lines)],
                            "training_events": events,
                            "metrics": training_metrics(lines),
                        })
                        offset += len(lines)
                        if len(lines) == LOG_BATCH:
                            continue
                if time.monotonic() >= keepalive_at:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    keepalive_at = time.monotonic() + 15
                BUS.wait(seq)
        except OSError:
            pass

    def _serve_static(self, filename):
        asset = STATIC_DIR / safe_name(filename)
        ctype = STATIC_TYPES.get(asset.suffix)
        if not ctype or not asset.is_file():
            self.send_error(404)
            return
        self._send_bytes(asset.read_bytes(), ctype, cache="no-store")

    def do_GET(self):
        if not self._host_ok():
            self._forbid()
            return
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html") or path.split("/")[1] in APP_ROUTES:
                self._serve_static("index.html")
                return
            if path == "/api/events":
                job_id = int(parse_qs(parsed.query).get("job", [0])[0])
                self._events(job_id)
                return
            if path == "/api/state":
                self._send_json(catalog_payload())
                return
            if path == "/api/analytics":
                self._send_json(analytics_payload(self.server.jobs))
                return
            if path == "/api/reports":
                self._send_json({"reports": list_reports()})
                return
            parts = [unquote(p) for p in path.strip("/").split("/") if p]
            if len(parts) == 2 and parts[0] == "static":
                self._serve_static(parts[1])
                return
            if len(parts) == 3 and parts[:2] == ["api", "reports"]:
                self._send_json(read_report(parts[2]))
                return
            if len(parts) == 3 and parts[:2] == ["api", "runs"]:
                run_dir = RUNS_DIR / safe_name(parts[2])
                info, rows, review = review_data(run_dir)
                self._send_json({
                    "info": info, "rows": rows, **review,
                    "action_schema": session_schema(info).to_dict(),
                    "suggestion_tags": suggestion_tags(run_dir), "suggestion_min_examples": MIN_EXAMPLES,
                })
                return
            if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "suggestions":
                run_dir = RUNS_DIR / safe_name(parts[2])
                tag = parse_qs(parsed.query).get("tag", [""])[0]
                self._send_json({"suggestions": suggest_bookmarks(run_dir, tag)})
                return
            if len(parts) == 5 and parts[:2] == ["api", "runs"] and parts[3] == "frame":
                img = RUNS_DIR / safe_name(parts[2]) / safe_name(parts[4])
                if not img.is_file():
                    self.send_error(404)
                    return
                self._send_bytes(img.read_bytes(), "image/jpeg", cache="public, max-age=3600")
                return
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def _post_job(self, action, body):
        if action == "finish":
            finish_training(self.server.jobs, int(body["id"]))
            self._send_json({"ok": True})
            return
        if action == "stop":
            if not self.server.jobs.stop(int(body["id"])):
                raise ValueError("That job has already finished.")
            self._send_json({"ok": True})
            return
        builder = JOB_BUILDERS.get(action)
        if builder is None:
            self.send_error(404)
            return
        argv = builder(body)
        self._send_json({"id": self.server.start_job(argv).id})

    def _post_run(self, run_name, action, body):
        run_dir = RUNS_DIR / safe_name(run_name)
        if action == "reject-suggestion":
            reject_suggestion(run_dir, body["start"], body["end"], body["focus"], body["tag"],
                              source=body.get("source", "learned"), event=body.get("event"),
                              event_frame=body.get("event_frame"))
            BUS.publish()
            self._send_json({"ok": True, **review_data(run_dir)[2]})
            return
        if action == "holdout":
            if not (run_dir / "session.json").is_file():
                raise ValueError(f"Run not found: {run_name}")
            models = set_holdout(run_dir, str(body.get("model") or ""), body.get("held") is True)
            BUS.publish()
            self._send_json({"holdout": models})
            return
        if action == "bookmarks":
            replace = body.get("replace")
            update_bookmark(
                run_dir, body["start"], body["end"], body["tag"],
                remove=body.get("remove") is True,
                replace=replace if isinstance(replace, dict) else None,
                use=body.get("use"), source=body.get("source"),
                event=body.get("event"), event_frame=body.get("event_frame"),
            )
            BUS.publish()
            self._send_json(review_data(run_dir)[2])
            return
        if action == "delete":
            if any(job["exit_code"] is None for job in self.server.jobs.recent()):
                raise RuntimeError("Stop the running job before deleting a run.")
            if not run_dir.is_dir():
                raise ValueError(f"Run not found: {run_name}")
            shutil.rmtree(run_dir)
            BUS.publish()
            self._send_json({"ok": True})
            return
        if action == "annotate":
            summary = annotate_run(run_dir, body)
            BUS.publish()
            self._send_json({"ok": True, "summary": summary, **review_data(run_dir)[2]})
            return
        self.send_error(404)

    def do_POST(self):
        if not self._post_ok():
            self._forbid()
            return
        parsed = urlparse(self.path)
        parts = [unquote(p) for p in parsed.path.strip("/").split("/") if p]
        try:
            body = self._read_json()
            if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                self._post_job(parts[2], body)
                return
            if len(parts) == 4 and parts[:2] == ["api", "runs"]:
                self._post_run(parts[2], parts[3], body)
                return
            self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


class ReusableHTTPServer(ThreadingHTTPServer):
    # A reload requests the reviewer scripts and frames while the old SSE stream closes.
    request_queue_size = 64
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, handler):
        self.jobs = JobStore()
        self.local_job = None
        self.job_lock = threading.Lock()
        self.closing = threading.Event()
        super().__init__(address, handler)

    def start_job(self, argv):
        with self.job_lock:
            if self.closing.is_set():
                raise RuntimeError("The Studio is stopping.")
            if self.local_job and self.local_job.thread.is_alive():
                raise RuntimeError("A Studio job is already running. Stop it first.")
            self.local_job = Job(self.jobs, argv, cwd=ROOT)
            return self.local_job

    def server_close(self):
        self.closing.set()
        BUS.publish()
        super().server_close()
        with self.job_lock:
            if self.local_job and self.local_job.thread.is_alive():
                self.jobs.stop(self.local_job.id)
                self.local_job.wait()


def _watched_mtimes():
    files = [*ROOT.glob("*.py"), *(ROOT / "policy").glob("*.py"), *(ROOT / "studio").glob("*.py")]
    out = {}
    for p in files:
        try:
            out[p] = p.stat().st_mtime
        except OSError:
            pass
    return out


def serve(port=8765, open_browser=True, host="127.0.0.1"):
    server = ReusableHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"Player Bot Studio running at {url}  (auto-reload on · Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()

    reload_flag = {"requested": False}
    initial = _watched_mtimes()

    def watch():
        while not reload_flag["requested"]:
            time.sleep(1.0)
            if _watched_mtimes() != initial:
                while server.local_job and server.local_job.thread.is_alive():
                    time.sleep(1.0)
                reload_flag["requested"] = True
                print("Code changed — reloading UI...", flush=True)
                server.shutdown()
                return

    threading.Thread(target=watch, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping UI.")
    finally:
        server.server_close()

    if reload_flag["requested"]:
        argv = list(sys.argv)
        if "--no-open" not in argv:
            argv.append("--no-open")
        os.execv(sys.executable, [sys.executable, *argv])
