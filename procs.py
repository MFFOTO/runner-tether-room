# -*- coding: utf-8 -*-
"""
Worker processes for the two stages.

Python lets only one thread of a process run Python code at a time, so one process
full of threads leaves most of a fast machine idle. The pipeline itself (queues,
ledger, stop/pause, retries) stays in the main process; only the heavy work of a
single photo or a single crop is sent here:

    crop processes     each with its own copy of the detection model
    finish processes   resize, sharpen, look, encode -- no model

A call blocks the calling thread until its photo or crop is done, exactly like doing
the work in place, so nothing else in the pipeline has to know about processes.
If the processes cannot be started, or keep dying, the caller does the work itself.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import multiprocessing as mp
import os
import signal
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

THREADS_PER_PROCESS = 64       # upper limit; the caller's own pool decides how many are busy


class WorkerDied(RuntimeError):
    """The process went away while it was working on this item."""


class Unavailable(RuntimeError):
    """No process can take work; do it in this process instead."""


def auto_crop_processes(cuda: bool, vram_gb: float, ram_gb: float, cores: int) -> int:
    """Each crop process needs its own model on the GPU and about 2-3 GB of RAM."""
    if not cuda:
        return 1                       # on a CPU backend the detector already uses every core
    if cores >= 16 and ram_gb >= 24 and vram_gb >= 6:
        return 3
    if cores >= 8 and ram_gb >= 15 and vram_gb >= 4:
        return 2
    return 1


# ---------------------------------------------------------------------------
#  child side
# ---------------------------------------------------------------------------
def _build(role: str, settings: str, state: Dict[str, Any], send: Callable[[tuple], None]):
    import cv2
    import merged_suite as ms
    cv2.setNumThreads(1)               # parallelism comes from the threads and processes
    cfg = json.loads(settings)

    class ChildSuite(ms.MergedSuite):
        def _load_config(self, path: Path) -> Dict[str, Any]:
            return cfg                 # already resolved by the main process, "auto" included

        def _warn_once(self, key: str, msg: str) -> None:
            seen = self.__dict__.setdefault("_warned", set())
            if key not in seen:
                seen.add(key)
                send(("warn", key, msg))       # shown once by the main process, not once per process

    if role == "crop":
        s = ChildSuite(state["config_path"])
        s.report_rows = []
        s.premium_sink = lambda p: send(("premium", str(p)))
    else:
        s = ChildSuite.__new__(ChildSuite)     # stage 2 needs the settings, not the model
        s.cfg = cfg
        s._faults = {}
        s._dense, s._dense_lock = {}, threading.Lock()
    return s


def _do_crop(s: Any, photo: str) -> tuple:
    error = None
    try:
        s.process_image(Path(photo))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    # Rows and counts of whatever has finished in this process so far, this photo included.
    with s.report_lock:
        rows, s.report_rows = s.report_rows, []
    with s.stats_lock:
        stats = {k: v for k, v in s.stats.items() if v}
        for k in stats:
            s.stats[k] = 0
    return error, rows, stats


def _do_finish(s: Any, src: str, folder: str, quality: int, look: Optional[Tuple[str, float]]) -> tuple:
    import lut as lutlib
    grade = None
    if look is not None:
        with s._dense_lock:
            if look not in s._dense:
                s._dense.clear()               # one look at a time is in use; a table is 64 MB
                s._dense[look] = lutlib.pack_dense_bgr(
                    lutlib.build_dense_lut_bgr(lutlib.parse_cube(Path(look[0])), look[1]))
            dense = s._dense[look]
        grade = lambda img: lutlib.apply_packed_bgr(img, dense)
    p = Path(src)
    ok = s._finish_one(p, Path(folder), quality, grade)
    return ok, s._faults.pop(p, None)


def _child(conn: Any, role: str, settings: str, state: Dict[str, Any]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C is the main process' business
    lock = threading.Lock()

    def send(msg: tuple) -> None:
        with lock:
            conn.send(msg)

    quiet = io.StringIO()
    try:
        with contextlib.redirect_stdout(quiet):       # the main process has printed all this already
            s = _build(role, settings, state, send)
    except BaseException as exc:
        send(("failed", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
        return
    work = _do_crop if role == "crop" else _do_finish

    def one(tid: int, args: tuple) -> None:
        try:
            result, exc = work(s, *args), None
        except Exception as e:
            # Only the two kinds the pipeline tells apart survive the trip.
            result, exc = None, (OSError if isinstance(e, OSError) else RuntimeError)(f"{type(e).__name__}: {e}")
        send(("done", tid, result, exc))

    pool = ThreadPoolExecutor(THREADS_PER_PROCESS)
    send(("ready",))
    try:
        while True:
            msg = conn.recv()
            if msg[0] == "task":
                pool.submit(one, msg[1], msg[2])
            elif msg[0] == "state":
                s.cfg = json.loads(msg[1])            # replaced whole: a photo never sees half a change
                s.output_folder = Path(msg[2]["output_folder"])
                s.rejects_folder = Path(msg[2]["rejects_folder"])
            elif msg[0] == "quit":
                break
    except (EOFError, OSError):
        pass                                          # the main process is gone
    os._exit(0)


# ---------------------------------------------------------------------------
#  main-process side
# ---------------------------------------------------------------------------
class _Worker:
    def __init__(self, owner: "WorkerPool", nr: int):
        self.owner, self.nr = owner, nr
        self.lock = threading.Lock()                  # sending, tasks, sent
        self.tasks: Dict[int, Future] = {}
        self.ready = self.dead = False
        settings, state = owner.snapshot()
        self.sent = (settings, state)
        ctx = mp.get_context("spawn")
        self.conn, theirs = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(theirs, owner.role, settings, state),
                                name=f"finish-room-{owner.role}-{nr}", daemon=True)
        self.proc.start()
        theirs.close()                                # so that its end reports EOF when it dies
        threading.Thread(target=self._read, name=f"{owner.role}-{nr}", daemon=True).start()

    def _read(self) -> None:
        why = "ended unexpectedly"
        try:
            while True:
                msg = self.conn.recv()
                if msg[0] == "done":
                    with self.lock:
                        fut = self.tasks.pop(msg[1], None)
                    if fut is not None:
                        fut.set_exception(msg[3]) if msg[3] is not None else fut.set_result(msg[2])
                elif msg[0] == "ready":
                    self.owner._is_ready(self)
                elif msg[0] == "failed":
                    why = msg[1]
                    break
                else:
                    self.owner.on_message(msg)        # in order: always before its photo's "done"
        except (EOFError, OSError):
            pass
        with self.lock:
            self.dead = True
            lost, self.tasks = list(self.tasks.values()), {}
        self.owner._is_dead(self, why)
        for fut in lost:
            fut.set_exception(WorkerDied(f"{self.owner.role} process {self.nr} {why}"))

    def submit(self, tid: int, args: tuple, now: Tuple[str, Dict[str, Any]]) -> Future:
        fut: Future = Future()
        with self.lock:
            if self.dead:
                raise WorkerDied(f"{self.owner.role} process {self.nr} is gone")
            self.tasks[tid] = fut
            try:
                if now != self.sent:                  # settings or folders changed since the last item
                    self.conn.send(("state", *now))
                    self.sent = now
                self.conn.send(("task", tid, args))
            except OSError as exc:
                self.tasks.pop(tid, None)
                raise WorkerDied(str(exc))
        return fut


class WorkerPool:
    MAX_DEATHS = 5             # after this many the pool gives up and the caller works in place
    ATTEMPTS = 3               # one item is tried in this many processes

    def __init__(self, role: str, n: int, snapshot: Callable[[], Tuple[str, Dict[str, Any]]],
                 on_message: Callable[[tuple], None] = lambda msg: None):
        self.role, self.n, self.snapshot, self.on_message = role, n, snapshot, on_message
        self.cond = threading.Condition()
        self.workers: List[_Worker] = []
        self.deaths = 0
        self.closed = self.failed = False
        self._ids = itertools.count(1)
        self._nr = itertools.count(1)
        for _ in range(n):
            self._spawn()

    def _spawn(self) -> None:
        try:
            w = _Worker(self, next(self._nr))
        except Exception as exc:
            print(f"[WARN] could not start a {self.role} process ({exc})")
            with self.cond:
                self.failed = not self.workers
                self.cond.notify_all()
            return
        with self.cond:
            if not w.dead:
                self.workers.append(w)

    def _is_ready(self, w: _Worker) -> None:
        with self.cond:
            w.ready = True
            self.failed = False
            self.cond.notify_all()

    def _is_dead(self, w: _Worker, why: str) -> None:
        with self.cond:
            if w in self.workers:
                self.workers.remove(w)
            if self.closed:
                self.cond.notify_all()
                return
            self.deaths += 1
            again = self.deaths < self.MAX_DEATHS and w.ready    # one that never started will not start now
            self.failed = not again and not self.workers
            self.cond.notify_all()
        print(f"\n[WARN] {self.role} process {w.nr}: {why.strip()}"
              + (" -- starting a new one" if again else
                 " -- working in the main process instead (slower)" if self.failed else ""))
        if again:
            threading.Thread(target=self._spawn, daemon=True).start()

    @property
    def ready_count(self) -> int:
        with self.cond:
            return sum(w.ready for w in self.workers)

    def wait_ready(self, timeout: float = 180.0) -> int:
        """Wait until every process that is starting has started or failed."""
        end = time.time() + timeout
        with self.cond:
            while not self.failed and time.time() < end and (
                    not self.workers or not all(w.ready for w in self.workers)):
                self.cond.wait(0.5)
        return self.ready_count

    def _pick(self, timeout: float = 180.0) -> _Worker:
        end = time.time() + timeout
        with self.cond:
            while True:
                if self.closed or self.failed:
                    raise Unavailable(self.role)
                ready = [w for w in self.workers if w.ready]
                if ready:
                    return min(ready, key=lambda w: len(w.tasks))
                if time.time() > end:
                    raise Unavailable(f"no {self.role} process became ready")
                self.cond.wait(0.5)

    def call(self, *args: Any) -> Any:
        for attempt in range(1, self.ATTEMPTS + 1):
            try:
                with self.cond:                       # choosing and handing over is one step, so the load is even
                    w = self._pick()
                    fut = w.submit(next(self._ids), args, self.snapshot())
                return fut.result()
            except WorkerDied:
                if attempt == self.ATTEMPTS:
                    raise

    def close(self) -> None:
        with self.cond:
            self.closed = True
            workers = list(self.workers)
            self.cond.notify_all()
        for w in workers:
            with contextlib.suppress(Exception), w.lock:
                w.conn.send(("quit",))
        for w in workers:
            w.proc.join(5)
            if w.proc.is_alive():
                w.proc.terminate()                    # our own child, started above
