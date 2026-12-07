"""Run commands and keep one local output stream for the terminal and Studio."""

from contextlib import closing, contextmanager
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import time

from project_settings import JOBS_FILE, ROOT
from training_events import output_text

POLL_INTERVAL = 0.25
LOG_BATCH = 256
TRAIN_RUNNER_ENV = "PLAYER_BOT_TRAIN_RUNNER"


def resolve_worker_command(argv, worker_command=None):
    if worker_command is not None:
        return worker_command
    if argv and argv[0] == "train":
        runner = os.environ.get(TRAIN_RUNNER_ENV, "").strip()
        if runner:
            return [*shlex.split(runner), *argv]
    return [sys.executable, "-u", str(ROOT / "player.py"), "--worker", *argv]


class JobStore:
    def __init__(self, path=JOBS_FILE):
        self.path = path
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY,
                    kind TEXT NOT NULL,
                    command TEXT NOT NULL,
                    exit_code INTEGER,
                    stopping INTEGER NOT NULL DEFAULT 0,
                    heartbeat REAL NOT NULL,
                    created_at REAL,
                    cwd TEXT
                );
                CREATE TABLE IF NOT EXISTS output (
                    job_id INTEGER NOT NULL,
                    line_number INTEGER NOT NULL,
                    line TEXT NOT NULL,
                    PRIMARY KEY (job_id, line_number)
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
            for name, sql_type in (("created_at", "REAL"), ("cwd", "TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {sql_type}")

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def create(self, argv, cwd=ROOT):
        with self.connect() as db:
            return db.execute(
                "INSERT INTO jobs (kind, command, heartbeat, created_at, cwd) VALUES (?, ?, ?, ?, ?)",
                (argv[0], shlex.join(argv), time.monotonic(), time.time(), str(cwd)),
            ).lastrowid

    def directory(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT cwd FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return Path(row["cwd"]) if row and row["cwd"] else ROOT

    def append(self, job_id, offset, lines):
        with self.connect() as db:
            db.executemany(
                "INSERT INTO output VALUES (?, ?, ?)",
                ((job_id, n, line) for n, line in enumerate(lines, offset)),
            )

    def update_heartbeat(self, job_id):
        with self.connect() as db:
            now = time.monotonic()
            db.execute(
                "UPDATE jobs SET heartbeat = ? WHERE id = ? AND heartbeat < ?",
                (now, job_id, now - 2),
            )
            return bool(db.execute("SELECT stopping FROM jobs WHERE id = ?", (job_id,)).fetchone()[0])

    def finish(self, job_id, code):
        with self.connect() as db:
            db.execute(
                """UPDATE jobs SET exit_code = CASE WHEN stopping AND ? = 0 THEN 130 ELSE ? END
                   WHERE id = ?""",
                (code, code, job_id),
            )

    def stop(self, job_id):
        with self.connect() as db:
            return db.execute(
                "UPDATE jobs SET stopping = 1 WHERE id = ? AND exit_code IS NULL", (job_id,)
            ).rowcount > 0

    def recent(self):
        with self.connect() as db:
            now = time.monotonic()
            stale = db.execute(
                """SELECT id FROM jobs WHERE exit_code IS NULL
                   AND (heartbeat < ? OR heartbeat > ?)""",
                (now - 30, now + 30),
            ).fetchall()
            for (job_id,) in stale:
                # Check the lease again in case the runner refreshed it after the SELECT.
                db.execute(
                    """UPDATE jobs SET exit_code = 1 WHERE id = ? AND exit_code IS NULL
                       AND (heartbeat < ? OR heartbeat > ?)""",
                    (job_id, now - 30, now + 30),
                )
            return [dict(row) for row in db.execute("""
                SELECT id, kind, command, exit_code, stopping, created_at FROM jobs
                WHERE exit_code IS NULL OR id > (SELECT max(id) - 20 FROM jobs)
                ORDER BY id DESC
            """)]

    def read(self, job_id, offset):
        with self.connect() as db:
            job = db.execute(
                "SELECT id, kind, command, exit_code, stopping, created_at FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            lines = [
                row[0] for row in db.execute(
                    """SELECT line FROM output WHERE job_id = ? AND line_number >= ?
                       ORDER BY line_number LIMIT ?""",
                    (job_id, offset, LOG_BATCH),
                )
            ]
        return dict(job) if job else None, lines


class Job:
    def __init__(self, store, argv, *, cwd=None, terminal=False, worker_command=None):
        self.store = store
        cwd = Path.cwd() if cwd is None else Path(cwd).resolve()
        self.id = store.create(argv, cwd)
        try:
            proc = subprocess.Popen(
                resolve_worker_command(argv, worker_command),
                cwd=cwd,
                stdin=None if terminal else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=not terminal,
            )
        except OSError as error:
            store.append(self.id, 0, [str(error)])
            store.finish(self.id, 1)
            raise
        self.thread = threading.Thread(target=self._run, args=(proc, not terminal))
        self.thread.start()

    def _run(self, proc, isolated):
        queue = Queue(maxsize=LOG_BATCH)

        def capture():
            try:
                with proc.stdout:
                    for raw in proc.stdout:
                        queue.put(raw.rstrip("\n"))
            finally:
                queue.put(None)

        threading.Thread(target=capture, daemon=True).start()
        offset = 0
        eof = False
        stop_at = None
        forced = False
        next_poll = 0
        code = 1
        try:
            while not (eof and proc.poll() is not None):
                lines = []
                if eof:
                    time.sleep(POLL_INTERVAL)
                else:
                    try:
                        line = queue.get(timeout=POLL_INTERVAL)
                        while line is not None:
                            lines.append(line)
                            if len(lines) == LOG_BATCH:
                                break
                            line = queue.get_nowait()
                        eof = line is None
                    except Empty:
                        pass
                if lines:
                    self.store.append(self.id, offset, lines)
                    offset += len(lines)
                now = time.monotonic()
                if now >= next_poll:
                    next_poll = now + POLL_INTERVAL
                    stopping = self.store.update_heartbeat(self.id)
                    if stopping:
                        if stop_at is None:
                            proc.terminate()
                            stop_at = now
                        elif not forced and now - stop_at >= 5:
                            if isolated and os.name == "posix":
                                # A child of the worker may still hold the output pipe open.
                                try:
                                    os.killpg(proc.pid, signal.SIGKILL)
                                except ProcessLookupError:
                                    pass
                            else:
                                proc.kill()
                            forced = True
            code = 128 - proc.returncode if proc.returncode < 0 else proc.returncode
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            self.store.finish(self.id, code)

    def wait(self):
        self.thread.join()


def write_lines(lines):
    try:
        sys.stdout.write("".join(output_text(line) + "\n" for line in lines))
        sys.stdout.flush()
        return True
    except BrokenPipeError:
        return False


def run_cli(argv):
    store = JobStore()
    job = Job(store, argv, terminal=True)
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        return stream_output(store, job.id, stop_on_interrupt=True)
    finally:
        job.wait()
        signal.signal(signal.SIGTERM, previous)


def follow(job_id=None, *, list_jobs=False):
    store = JobStore()
    jobs = store.recent()
    if list_jobs:
        for job in jobs:
            code = job["exit_code"]
            status = f"exit {code}" if code is not None else "stopping" if job["stopping"] else "running"
            print(f"#{job['id']}  {status:<10}  {job['command']}")
        return 0
    if job_id is None:
        if not jobs:
            raise ValueError("No jobs have been started yet.")
        job_id = jobs[0]["id"]
    return stream_output(store, job_id)


def stream_output(store, job_id, *, stop_on_interrupt=False):
    offset = 0
    printing = True
    while True:
        try:
            job, lines = store.read(job_id, offset)
            if not job:
                raise ValueError(f"Job #{job_id} was not found.")
            offset += len(lines)
            if printing and lines:
                printing = write_lines(lines)
                if not printing and not stop_on_interrupt:
                    return 0
            if len(lines) == LOG_BATCH:
                continue
            if job["exit_code"] is not None:
                return job["exit_code"]
            time.sleep(POLL_INTERVAL)
            if not stop_on_interrupt:
                store.recent()  # Check whether the separate runner is still alive.
        except KeyboardInterrupt:
            if not stop_on_interrupt:
                raise
            store.stop(job_id)
