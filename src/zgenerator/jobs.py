# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Processing queue: zgen-queue add | scan | list | run ...

The queue is a folder, so several GPUs and several computers can share it with no server:

    QUEUE/paused                 while it exists nobody takes new shots
    QUEUE/<id>/job.json          the shot: name, zgen arguments, order
    QUEUE/<id>/try-0001/         one attempt. Creating it is what reserves the shot (mkdir is atomic)
    QUEUE/<id>/try-0001/beat.json    who is working on it and its progress, rewritten every few seconds
    QUEUE/<id>/try-0001/cancel       someone asks to stop it
    QUEUE/<id>/try-0001/result.json  how it ended
    QUEUE/<id>/try-0001/log.txt

If a computer dies, its beat stops and another one creates the next attempt. Whoever loses the shot
notices, because there is a newer attempt, and stops. Clocks are never compared between computers.
Only the standard library is used here: listing or adding must not wait for PyTorch.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__, system
from .names import discover, is_absolute, outputs_for, split_pattern, swap_start

BEAT = 2.0  # seconds between signs of life
STALE = 60.0  # seconds without them before taking a shot from another computer
LOCK_STALE = 20.0  # the same, for the lock used when adding
MAX_LOST = 3  # attempts that vanish without a result before giving up on a shot
SERVE = [sys.executable, "-m", "zgenerator.serve"]
PHASES = {"Reading": (0, 20), "Depth": (20, 25), "Writing": (45, 55)}
PROGRESS = re.compile(r"(Reading|Depth|Metric scale|Writing):\s+(\d+)%\|.*?\|\s*(\d+)/(\d+)")
PENDING, RUNNING, DONE, FAILED, CANCELLED = "pending", "running", "done", "failed", "cancelled"


class QueueError(RuntimeError):
    """Error with a message meant for the user."""


# --- Small files ------------------------------------------------------------------------------


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(json.dumps(data))
        system.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _read(path: Path) -> dict:
    try:
        data = json.loads(system.read_text(path))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _config_file() -> Path:
    return system.config_folder() / "queue.json"


def default_folder() -> Path:
    """$ZGEN_QUEUE, the one chosen with 'zgen-queue use', or one of this user."""
    chosen = os.environ.get("ZGEN_QUEUE") or _read(_config_file()).get("folder")
    if isinstance(chosen, str) and chosen:
        return Path(chosen).expanduser().absolute()
    return system.data_folder() / "queue"


def choose_folder(folder: Path | None) -> None:
    path = _config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, {"folder": str(folder.expanduser().absolute()) if folder else ""})


# --- Arguments of a shot ----------------------------------------------------------------------


def parse(args: list[str]) -> argparse.Namespace:
    """Checks zgen's arguments without processing anything."""
    from .cli import build_parser, check

    parser = build_parser()
    parser.exit_on_error = False

    def fail(message):
        raise QueueError(message)

    parser.error = fail
    try:
        a = parser.parse_args(args)
    except argparse.ArgumentError as e:
        raise QueueError(str(e)) from e
    check(parser, a)
    return a


def absolute(args: list[str]) -> list[str]:
    """Same arguments with absolute paths: the shot may be processed from another folder."""
    a = parse(args)
    out, used, i = [], False, 0
    names = ("--output", "--matte", "--preview")

    def full(p):
        return str(Path(p).expanduser().absolute())

    while i < len(args):
        arg = args[i]
        name, eq, value = arg.partition("=")
        if arg.startswith("-o") and not arg.startswith("--"):
            value = arg[2:].removeprefix("=") if len(arg) > 2 else args[i + 1]
            i += len(arg) == 2
            out.append(f"--output={full(value)}")
        elif name.startswith("--") and len(name) > 4 and any(n.startswith(name) for n in names):
            name = next(n for n in names if n.startswith(name))
            if not eq:
                i += 1
                value = args[i]
            out.append(f"{name}={full(value)}")
        elif arg == a.input and not used:
            used = True
            out.append(full(arg))
        else:
            out.append(arg)
        i += 1
    return [x for x in out if x != "--"]


def _map_paths(args: list[str], pairs: list[tuple[str, str]]) -> list[str]:
    """Replaces the start of the paths, for computers that mount the disks elsewhere."""
    out = []
    for arg in args:
        name, eq, value = arg.partition("=")
        path = name in ("--output", "--matte", "--preview") and eq
        if path:
            out.append(f"{name}={swap_start(value, pairs)}")
        else:
            out.append(swap_start(arg, pairs) if is_absolute(arg) else arg)
    return out


def _targets(args: list[str]) -> tuple:
    a = parse(args)
    parts = split_pattern(a.output.name)
    where = (str(a.output.parent), parts[0], parts[2]) if parts else (str(a.output),)
    where = tuple(map(os.path.normcase, where))  # Windows: capitals make no difference
    return where, a.frames, os.path.normcase(a.preview) if a.preview else None


def _clash(a: tuple, b: tuple) -> bool:
    """Whether two shots would write the same files."""
    if a[2] and a[2] == b[2]:
        return True
    if a[0] != b[0]:
        return False
    if not a[1] or not b[1]:
        return True
    return a[1][0] <= b[1][1] and b[1][0] <= a[1][1]


# --- The queue --------------------------------------------------------------------------------


@dataclass
class Job:
    id: str
    name: str
    args: list[str]
    order: float
    after: int = 0  # attempts up to this one no longer count (retry)
    status: str = PENDING
    attempt: int = 0  # the latest one, 0 if there is none
    beat: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    cancelling: bool = False

    @property
    def percent(self) -> int:
        if self.status == DONE:
            return 100
        value = self.beat.get("percent", 0) if self.status == RUNNING else 0
        return value if isinstance(value, int) else 0

    @property
    def where(self) -> str:
        source = self.result or self.beat
        return " ".join(str(source[k]) for k in ("host", "gpu") if source.get(k))

    @property
    def output(self) -> str:
        return next((a.partition("=")[2] for a in self.args if a.startswith("--output=")), "")


class Queue:
    def __init__(self, folder: Path | None = None) -> None:
        self.dir = Path(folder).expanduser().absolute() if folder else default_folder()

    # Reading

    def _attempts(self, path: Path) -> list[int]:
        try:
            names = os.listdir(path)
        except OSError:
            return []
        return sorted(int(n[4:]) for n in names if n.startswith("try-") and n[4:].isdecimal())

    def attempt_dir(self, job: str, attempt: int) -> Path:
        return self.dir / job / f"try-{attempt:04d}"

    def load(self, job: str) -> Job | None:
        path = self.dir / job
        data = _read(path / "job.json")
        args, order, after = data.get("args"), data.get("order"), data.get("after", 0)
        if not (isinstance(args, list) and all(isinstance(a, str) for a in args)):
            return None
        if not isinstance(order, (int, float)) or not isinstance(after, int):
            return None
        j = Job(job, str(data.get("name", job)), args, order, after)
        if attempts := self._attempts(path):
            j.attempt = attempts[-1]
        if j.attempt > after:
            folder = self.attempt_dir(job, j.attempt)
            j.result = _read(folder / "result.json")
            if j.result:
                status = j.result.get("status")
                j.status = status if status in (DONE, FAILED, CANCELLED) else PENDING
            else:
                j.status, j.beat = RUNNING, _read(folder / "beat.json")
                j.cancelling = (folder / "cancel").exists()
        return j

    def jobs(self) -> list[Job]:
        try:
            names = [n for n in os.listdir(self.dir) if not n.startswith(".")]
        except FileNotFoundError:
            return []
        except OSError as e:
            raise QueueError(f"Could not read the queue: {e}") from e
        found = [j for n in names if (j := self.load(n))]
        return sorted(found, key=lambda j: (j.order, j.id))

    def get(self, key: str) -> Job:
        """By id or by position in the list, starting at 1."""
        found = self.jobs()
        if key.isdecimal() and 1 <= int(key) <= len(found):
            return found[int(key) - 1]
        for j in found:
            if j.id == key:
                return j
        raise QueueError(f"There is no shot '{key}' in the queue")

    @property
    def paused(self) -> bool:
        return (self.dir / "paused").exists()

    # Changes

    def _save(self, j: Job) -> None:
        _write(self.dir / j.id / "job.json",
               {"name": j.name, "args": j.args, "order": j.order, "after": j.after,
                "version": __version__})

    @contextlib.contextmanager
    def _exclusive(self):
        """One change of outputs at a time among all computers: otherwise two could add the same one."""
        self.dir.mkdir(parents=True, exist_ok=True)
        lock, mine = self.dir / ".lock", uuid.uuid4().hex
        seen, since = None, time.monotonic()
        while True:
            try:
                lock.mkdir()
                (lock / mine).touch()
                break
            except FileExistsError:
                pass
            except PermissionError:  # Windows, while its owner deletes it
                if not system.WINDOWS or time.monotonic() - since > LOCK_STALE:
                    raise
            try:
                now = (lock.stat().st_ino, lock.stat().st_mtime_ns)
            except FileNotFoundError:
                continue
            except PermissionError:
                if not system.WINDOWS:
                    raise
                now = seen
            if now != seen:
                seen, since = now, time.monotonic()
            elif time.monotonic() - since > LOCK_STALE:  # its owner died
                with contextlib.suppress(OSError):
                    trash = self.dir / f".removed-{mine}"
                    os.rename(lock, trash)
                    shutil.rmtree(trash, ignore_errors=True)
            time.sleep(0.05)
        try:
            yield lambda: os.utime(lock)
        finally:
            with contextlib.suppress(OSError):  # if someone took it, it is not empty
                (lock / mine).unlink()
                lock.rmdir()

    def add(self, shots: list[tuple[str, list[str]]]) -> list[Job]:
        """Adds (name, zgen arguments). All or none."""
        try:
            with self._exclusive() as alive:
                return self._add(shots, alive)
        except OSError as e:
            raise QueueError(f"Could not write to the queue: {e}") from e

    def _add(self, shots, alive) -> list[Job]:
        existing = self.jobs()
        active = [(j.name, _targets(j.args)) for j in existing if j.status in (PENDING, RUNNING)]
        order = max((j.order for j in existing), default=0.0)
        new = []
        for name, args in shots:
            args = absolute(args)
            target = _targets(args)
            for other, t in active:
                if _clash(target, t):
                    raise QueueError(f"{name}: it would write the same files as '{other}', already in the queue")
            order += 1
            j = Job(f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}", name, args, order)
            active.append((name, target))
            new.append(j)
        try:
            for j in new:
                (self.dir / j.id).mkdir()
                self._save(j)
                alive()
        except OSError:
            for j in new:
                shutil.rmtree(self.dir / j.id, ignore_errors=True)
            raise
        return new

    def pause(self, on: bool) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        if on:
            (self.dir / "paused").touch()
        else:
            (self.dir / "paused").unlink(missing_ok=True)

    def cancel(self, j: Job) -> None:
        """Stops it if it is running. One that waits is marked, so it is not taken."""
        j = self.load(j.id) or j
        if j.status == RUNNING:
            (self.attempt_dir(j.id, j.attempt) / "cancel").touch()
        elif j.status == PENDING and (n := self.reserve(j)):
            _write(self.attempt_dir(j.id, n) / "result.json", {"status": CANCELLED})

    def _check_free(self, j: Job, args: list[str]) -> None:
        target = _targets(args)
        for other in self.jobs():
            if other.id != j.id and other.status in (PENDING, RUNNING) and _clash(target, _targets(other.args)):
                raise QueueError(f"{j.name}: it would write the same files as '{other.name}', already in the queue")

    def retry(self, j: Job) -> None:
        with self._exclusive():
            j = self.load(j.id) or j
            if j.status in (FAILED, CANCELLED, DONE):
                self._check_free(j, j.args)
                j.after = j.attempt
                self._save(j)

    def replace(self, j: Job, args: list[str]) -> None:
        """New settings for a shot that is not running."""
        args = absolute(args)
        with self._exclusive():
            j = self.load(j.id) or j
            if j.status == RUNNING:
                raise QueueError(f"{j.name} is running")
            self._check_free(j, args)
            j.args, j.after = args, j.attempt
            self._save(j)

    def remove(self, j: Job) -> None:
        """Only the entry: never the results nor the footage."""
        j = self.load(j.id) or j
        if j.status == RUNNING:
            raise QueueError(f"{j.name} is running: cancel it first")
        trash = self.dir / f".removed-{uuid.uuid4().hex}"
        try:
            system.rename(self.dir / j.id, trash)  # at once: nobody sees it half deleted
        except FileNotFoundError:
            return
        shutil.rmtree(trash, ignore_errors=True)

    def move(self, chosen: list[Job], where: str) -> None:
        """top | up | down | bottom, as a block and keeping the order among them."""
        found = self.jobs()
        ids = {j.id for j in chosen}
        rest = [j for j in found if j.id not in ids]
        picked = [j for j in found if j.id in ids]
        if not picked:
            return
        at = [j.id for j in found].index(picked[0].id if where != "down" else picked[-1].id)
        before = sum(1 for j in found[:at] if j.id not in ids)
        at = {"top": 0, "up": max(0, before - 1), "down": before + 1, "bottom": len(rest)}[where]
        for i, j in enumerate([*rest[:at], *picked, *rest[at:]], 1):
            if j.order != i:
                j.order = i
                try:
                    # Re-read: it may have been retried meanwhile. Only the order changes.
                    if now := self.load(j.id):
                        now.order = i
                        self._save(now)
                except OSError:
                    pass  # removed meanwhile

    def log_path(self, j: Job) -> Path:
        return self.attempt_dir(j.id, j.attempt) / "log.txt"

    # Work

    def reserve(self, j: Job) -> int:
        """Number of the new attempt, or 0 if someone else was faster."""
        n = j.attempt + 1
        try:
            os.mkdir(self.attempt_dir(j.id, n))
        except (FileExistsError, FileNotFoundError):
            return 0
        now = self.load(j.id)  # e.g. two attempts seen by a slow network disk
        return n if now and now.attempt == n else 0


# --- Who is alive -----------------------------------------------------------------------------


def identity() -> dict:
    return {
        "host": os.environ.get("ZGEN_HOST") or socket.gethostname(),
        "machine": os.environ.get("ZGEN_HOST") or system.machine(),
        "boot": system.boot(),
        "space": system.space(),
        "pid": os.getpid(),
        "started": system.started(os.getpid()),
    }


class Watch:
    """Finds attempts whose computer has gone. Measures with its own clock how long the beat stands."""

    def __init__(self, stale: float = STALE) -> None:
        self.me, self.stale = identity(), stale
        self.seen: dict[str, tuple[object, float]] = {}

    def lost(self, j: Job) -> bool:
        b, me = j.beat, self.me
        if b.get("machine") and b.get("machine") == me["machine"]:
            if b.get("boot") != me["boot"]:
                return True  # restarted since then
            if b.get("space") == me["space"] and isinstance(b.get("pid"), int):
                return system.started(b["pid"]) != b.get("started")
        key, mark = f"{j.id}/{j.attempt}", b.get("count")
        now = time.monotonic()
        if key not in self.seen or self.seen[key][0] != mark:
            self.seen[key] = (mark, now)
            return False
        return now - self.seen[key][1] > self.stale


# --- Processing -------------------------------------------------------------------------------


def gpus() -> list[str]:
    """Indices of the NVIDIA GPUs, or those in $CUDA_VISIBLE_DEVICES."""
    if visible := os.environ.get("CUDA_VISIBLE_DEVICES"):
        return [v.strip() for v in visible.split(",") if v.strip()]
    try:
        cmd = ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20, **system.QUIET)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [v.strip() for v in out.stdout.splitlines() if v.strip().isdecimal()]


class Worker(threading.Thread):
    """Takes shots one by one and processes them on one GPU, each in the `zgen` of a child process.

    The child is reused while everything goes well, which saves loading PyTorch and the models for
    each shot. After an error or a cancellation it is replaced by a new one.
    """

    def __init__(self, runner: Runner, gpu: str) -> None:
        super().__init__(daemon=True)
        self.runner, self.gpu = runner, gpu
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()

    # Child

    def _start(self) -> None:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8:replace"}
        if self.gpu and self.gpu != "cpu":
            env |= {"CUDA_VISIBLE_DEVICES": self.gpu, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        self.stopper = system.Stopper()
        env |= {"ZGEN_PARENT": str(os.getpid()), **self.stopper.env}
        self.proc = subprocess.Popen(
            SERVE, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, **system.APART,
        )
        self.lines = queue.Queue()
        threading.Thread(target=self._reader, args=(self.proc, self.lines), daemon=True).start()

    @staticmethod
    def _reader(proc, lines) -> None:
        text = b""
        while chunk := proc.stdout.read1(65536):
            *found, text = re.split(rb"[\r\n]", text + chunk)
            for line in found:
                lines.put(line.decode("utf-8", "replace"))
        lines.put(text.decode("utf-8", "replace"))
        lines.put(None)

    def stop_child(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        if proc.poll() is None:
            self.stopper.ask(proc.terminate)
            with contextlib.suppress(OSError):
                proc.stdin.close()  # in Windows, waiting for a shot is only interrupted by this
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
        proc.wait()
        with contextlib.suppress(OSError):
            proc.stdin.close()

    # Shots

    def run(self) -> None:
        lock = None
        try:
            while not self.runner.stop.is_set():
                if lock is None and (lock := self._lock_gpu()) is None:
                    self.runner.stop.wait(2)
                    continue
                taken = self.runner.take()
                if taken:
                    try:
                        self._process(*taken)
                    except Exception as e:  # noqa: BLE001  otherwise it would look as if still running
                        self.stop_child()
                        result = {**self.runner.watch.me, "status": FAILED, "error": f"{type(e).__name__}: {e}"}
                        self._finish(self.runner.queue.attempt_dir(taken[0].id, taken[1]), result)
                        self.runner.log(f"{taken[0].name}: FAILED: {e}")
                        self.runner.ended(result)
                    continue
                if self.runner.finished():
                    break
                self.stop_child()  # it frees the VRAM while there is nothing to do
                self.runner.stop.wait(1)
        except Exception as e:  # noqa: BLE001  a thread has nobody to tell
            self.runner.failed(self, e)
        finally:
            self.stop_child()
            if lock:
                lock.close()

    def _lock_gpu(self):
        """Two queues on this computer must not use the same GPU at once."""
        folder = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
        name = re.sub(r"\W", "_", self.gpu or "default")
        user = os.getuid() if hasattr(os, "getuid") else "user"  # in Windows the folder is of each user
        f = open(folder / f"zgenerator-{user}-{name}.lock", "a")
        try:
            system.lock(f)
            return f
        except OSError:
            f.close()
            self.runner.say_once(f"GPU {self.gpu}: in use by another queue on this computer. Waiting")
            return None

    def _process(self, j: Job, attempt: int) -> None:
        q, me = self.runner.queue, self.runner.watch.me
        folder = q.attempt_dir(j.id, attempt)
        who = {**me, "gpu": f"GPU {self.gpu}" if self.gpu.isdecimal() else self.gpu}
        state = {"percent": 0, "phase": "Starting", "count": 0}
        self.runner.log(f"[{who['gpu'] or 'GPU'}] {j.name}: started")
        t0, last, why, error, code = time.monotonic(), -BEAT, "", "", None
        tail: list[str] = []
        try:
            if self.proc is None or self.proc.poll() is not None:
                self.stop_child()
                self._start()
            args = _map_paths(j.args, self.runner.maps)
            if self.gpu == "cpu":
                args.append("--device=cpu")
            self.proc.stdin.write((json.dumps({"args": args, "maps": self.runner.maps}) + "\n").encode())
            self.proc.stdin.flush()
        except OSError as e:
            code, error = 1, f"Could not start zgen: {e}"
        with open(folder / "log.txt", "a", encoding="utf-8", errors="replace") as log:
            while code is None:
                try:
                    line = self.lines.get(timeout=0.25)
                except queue.Empty:
                    line = ""
                if line is None:
                    code = self.proc.wait() or 1
                    error = f"zgen ended unexpectedly (code {code}). " + " ".join(tail[-2:])
                    break
                if m := re.fullmatch(r"@zgen-end (\d+)", line):
                    code = int(m[1])
                    break
                for p in PROGRESS.finditer(line):
                    if p[1] in PHASES:
                        base, weight = PHASES[p[1]]
                        state["percent"] = base + weight * int(p[3]) // max(int(p[4]), 1)
                        state["phase"] = f"{p[1]} {p[3]}/{p[4]}"
                if line.strip() and "%|" not in line and "/s]" not in line:
                    log.write(line + "\n")
                    log.flush()
                    tail = [*tail[-20:], line.strip()]
                if time.monotonic() - last >= BEAT:
                    last = time.monotonic()
                    why = self._beat(q, j, attempt, folder, {**who, **state})
                    state["count"] += 1
                    if why:
                        self.stop_child()
                        break
        seconds = round(time.monotonic() - t0, 1)
        if why == "taken":  # another computer thought this one had died, and now it owns the shot
            self.runner.log(f"{j.name}: another computer has taken it")
            return
        result = {**who, "seconds": seconds}
        if why == "stop":
            result["status"] = "released"  # back to waiting
        elif why == "cancel":
            result["status"] = CANCELLED
        elif code == 0:
            result["status"] = DONE
        else:
            self.stop_child()
            found = [t.split("rror:", 1)[1].strip() for t in tail if re.match(r"(zgen: e|E)rror:", t)]
            result |= {"status": FAILED, "error": found[-1] if found else error or f"zgen exited with code {code}"}
            if "Another zgen is already processing" in result["error"]:
                # Started by hand, or by a computer that was taken for dead: wait for it to end.
                result["status"] = "released"
                self.runner.say_once(f"{j.name}: another zgen is writing it. Waiting")
        self._finish(folder, result)
        text = {DONE: f"done in {seconds:.0f} s", FAILED: f"FAILED: {result.get('error')}"}
        self.runner.log(f"[{who['gpu'] or 'GPU'}] {j.name}: {text.get(result['status'], result['status'])}")
        self.runner.ended(result)
        if result["status"] == "released":
            self.runner.stop.wait(5)

    def _beat(self, q: Queue, j: Job, attempt: int, folder: Path, data: dict) -> str:
        """Sign of life. Says whether the shot has to be left, and why."""
        if self.runner.stop.is_set():
            return "stop"
        if (folder / "cancel").exists():
            return "cancel"
        attempts = q._attempts(q.dir / j.id)
        if attempts and attempts[-1] > attempt:
            return "taken"
        try:
            _write(folder / "beat.json", data)
        except OSError:
            pass  # the network may come back; if not, another computer will take it
        return ""

    def _finish(self, folder: Path, result: dict) -> None:
        """Insists: if the result is lost, the whole shot would be repeated."""
        for wait in (0.5, 2, 5, 10, 0):
            try:
                _write(folder / "result.json", result)
                return
            except OSError as e:
                problem = e
                self.runner.stop.wait(wait)
        self.runner.log(f"Could not save the result in the queue: {problem}")


class Runner:
    """Processes the queue with one worker per GPU."""

    def __init__(self, q: Queue, devices: list[str], watch: bool = False, maps=(), log=print,
                 stale: float = STALE) -> None:
        self.queue, self.keep, self.maps, self._print = q, watch, list(maps), log
        self.stop, self.lock, self.watch = threading.Event(), threading.Lock(), Watch(stale)
        self.said: set[str] = set()
        self.counts = {DONE: 0, FAILED: 0, CANCELLED: 0}
        self.error = ""
        self.full = 0
        self.workers = [Worker(self, d) for d in devices]

    def log(self, text: str) -> None:
        with contextlib.suppress(OSError, ValueError):  # the terminal or the window was killed
            self._print(text)

    def say_once(self, text: str) -> None:
        if text not in self.said:
            self.said.add(text)
            self.log(text)

    def failed(self, worker: Worker, e: Exception) -> None:
        self.error = str(e)
        self.log(f"Error: {e}")

    def ended(self, result: dict) -> None:
        with self.lock:
            if result["status"] in self.counts:
                self.counts[result["status"]] += 1
            # A full disk would make every remaining shot fail, one after another.
            full = ("No space left", "Not enough disk", "not enough space on the disk")
            if any(text in result.get("error", "") for text in full):
                self.queue.pause(True)
                self.log("The disk is full: queue paused. Free some space, then resume and retry")

    def take(self) -> tuple[Job, int] | None:
        """Reserves the next shot."""
        with self.lock:
            try:
                if self.queue.paused:
                    return None
                for j in self.queue.jobs():
                    lost = j.status == RUNNING and self.watch.lost(j)
                    if j.status != PENDING and not lost:
                        continue
                    if j.cancelling and lost:
                        _write(self.queue.attempt_dir(j.id, j.attempt) / "result.json", {"status": CANCELLED})
                        continue
                    if lost and self._gives_up(j):
                        continue
                    if n := self.queue.reserve(j):
                        _write(self.queue.attempt_dir(j.id, n) / "beat.json", {**self.watch.me, "count": -1})
                        return j, n
            except (OSError, QueueError) as e:  # network disk down: wait for it
                self.say_once(f"Could not read the queue: {e}")
        return None

    def _gives_up(self, j: Job) -> bool:
        """A shot that takes the computer down with it must not do so forever."""
        lost = 0
        for n in range(j.attempt, j.after, -1):
            if (self.queue.attempt_dir(j.id, n) / "result.json").exists():
                break
            lost += 1
        if lost < MAX_LOST:
            return False
        _write(self.queue.attempt_dir(j.id, j.attempt) / "result.json",
               {"status": FAILED, "error": f"The process or the computer died {lost} times with this shot"})
        return True

    def finished(self) -> bool:
        """Nothing left to take. Those of other computers are waited for, in case they die."""
        if self.keep:
            return False
        try:
            if self.queue.paused:
                return True
            return not any(j.status in (PENDING, RUNNING) for j in self.queue.jobs())
        except QueueError:
            return False

    def run(self) -> int:
        for w in self.workers:
            w.start()
        while any(w.is_alive() for w in self.workers):
            for w in self.workers:
                w.join(0.2)
        return 1 if self.error or self.counts[FAILED] else 0


# --- Command line -----------------------------------------------------------------------------


def _split(argv: list[str]) -> tuple[list[str], list[str]]:
    """What goes after '--' is for zgen."""
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


def shot_name(source: str) -> str:
    p = Path(source)
    parts = split_pattern(p.name)
    name = parts[0].rstrip("._- ") if parts else p.stem
    return name or p.parent.name or p.name


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zgen-queue",
        description="Queue of shots. Several GPUs and computers can process the same one.",
        epilog="SHOT is the position or the id shown by 'zgen-queue list'.",
    )
    p.add_argument("--queue", type=Path, metavar="FOLDER", help="queue to use, instead of the chosen one")
    sub = p.add_subparsers(dest="action", required=True, metavar="ACTION")

    def action(name, text, **k):
        return sub.add_parser(name, help=text, description=text, **k)

    a = action("add", "add one shot: zgen-queue add -- INPUT -o OUTPUT [zgen options]")
    a.add_argument("--name", help="name in the list (that of the file)")
    a = action("scan", "add every video and sequence of a folder: zgen-queue scan FOLDER -- [zgen options]")
    a.add_argument("folder", type=Path)
    a.add_argument("--output-dir", type=Path, help="results here (a 'zgen' folder next to each shot)")
    a.add_argument("--dry-run", action="store_true", help="only show what would be added")
    a = action("list", "show the queue")
    a.add_argument("--json", action="store_true")
    a = action("run", "process the queue on this computer")
    a.add_argument("--gpus", default="all", help="all | comma-separated indices | cpu (all)")
    a.add_argument("--watch", action="store_true", help="when it ends, wait for more shots")
    a.add_argument("--map", action="append", default=[], metavar="FROM=TO",
                   help="the start of the paths is different on this computer. Repeatable")
    a.add_argument("--stale", type=float, default=STALE, help=argparse.SUPPRESS)
    action("pause", "take no new shots, on any computer. Those running finish")
    action("resume", "continue after a pause")
    for name, text in (
        ("cancel", "stop a shot"), ("retry", "queue a finished, failed or cancelled shot again"),
        ("remove", "take a shot out of the queue. Its files are not touched"),
    ):
        a = action(name, text)
        a.add_argument("shots", nargs="*", metavar="SHOT")
        if name == "retry":
            a.add_argument("--failed", action="store_true", help="all the failed ones")
        elif name == "remove":
            a.add_argument("--done", action="store_true", help="all the finished ones")
        else:
            a.add_argument("--all", action="store_true", help="all the waiting and running ones")
    a = action("move", "change the order")
    a.add_argument("shots", nargs="+", metavar="SHOT")
    a.add_argument("where", choices=("top", "up", "down", "bottom"))
    a = action("log", "show the messages of a shot")
    a.add_argument("shot", metavar="SHOT")
    a = action("use", "choose the queue folder of this user, e.g. a shared one")
    a.add_argument("folder", type=Path, nargs="?", help="empty: back to the private one")
    return p


def _show(q: Queue) -> None:
    found = q.jobs()
    print(f"Queue: {q.dir}" + ("  (paused)" if q.paused else ""))
    if not found:
        print("Empty")
    for i, j in enumerate(found, 1):
        extra = ""
        if j.status == RUNNING:
            extra = f"{j.percent:3d}%  {'cancelling' if j.cancelling else j.beat.get('phase', '')}  {j.where}"
        elif j.status == DONE:
            extra = f"{j.result.get('seconds', 0):.0f} s  {j.where}"
        elif j.status == FAILED:
            extra = str(j.result.get("error", ""))
        print(f"{i:4d}  {j.status:9s}  {j.name}  {extra}".rstrip())


def _maps(pairs: list[str]) -> list[tuple[str, str]]:
    pairs = pairs or [
        p for p in re.split(r";|(?<![=;:][A-Za-z])(?<!^[A-Za-z]):", os.environ.get("ZGEN_QUEUE_MAP", "")) if p
    ]
    out = []
    for pair in pairs:
        a, eq, b = pair.partition("=")
        if not (eq and is_absolute(a) and is_absolute(b)):
            raise QueueError("--map expects two absolute paths: /from=/to")
        out.append((a, b))
    return out


def _run(q: Queue, a) -> int:
    if a.gpus == "all":
        devices = gpus() or [""]
    elif a.gpus == "cpu":
        devices = ["cpu"]
    else:
        devices = list(dict.fromkeys(g.strip() for g in a.gpus.split(",") if g.strip()))
        known = gpus()
        if not devices or (known and set(devices) - set(known)):
            raise QueueError(f"--gpus: this computer has {', '.join(known) or 'none'}")
    # Opened by the interface: end with it, even if it is killed.
    if os.environ.get("ZGEN_PARENT") and not system.end_with_parent():
        return 1
    runner = Runner(q, devices, a.watch, _maps(a.map), lambda t: print(t, flush=True), a.stale)
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: runner.stop.set())
    system.listen()
    print(f"Processing {q.dir} with {len(devices)} worker(s). Ctrl+C stops, and it can be resumed", flush=True)
    if q.paused:
        print("The queue is paused: 'zgen-queue resume' to continue", flush=True)
    code = runner.run()
    c = runner.counts
    print(f"{'Stopped' if runner.stop.is_set() else 'Finished'}: {c[DONE]} done, {c[FAILED]} failed, "
          f"{c[CANCELLED]} cancelled", flush=True)
    return 130 if runner.stop.is_set() else code


def _chosen(q: Queue, a, flag: bool, states: tuple) -> list[Job]:
    if flag:
        return [j for j in q.jobs() if j.status in states]
    if not a.shots:
        raise QueueError("Say which shots: see 'zgen-queue list'")
    return [q.get(s) for s in a.shots]  # before changing any, since positions would move


def main(argv: list[str] | None = None) -> int:
    system.console()
    own, zgen = _split(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    a = parser.parse_args(own)
    if zgen and a.action not in ("add", "scan"):
        parser.error(f"'{a.action}' does not take zgen options")
    try:
        q = Queue(a.queue)
        if a.action == "add":
            for j in q.add([(a.name or shot_name(parse(zgen).input), zgen)]):
                print(f"Added: {j.name} ({j.id})")
        elif a.action == "scan":
            base = a.folder.expanduser().absolute()
            if not base.is_dir():
                raise QueueError(f"Folder does not exist: {base}")
            sources = discover(base)
            if not sources:
                raise QueueError(f"No videos or sequences in {base}")
            folder = a.output_dir.expanduser().absolute() if a.output_dir else None
            outs = outputs_for(sources, folder, base)
            shots = [(shot_name(s), [s, f"--output={o}", *zgen]) for s, o in zip(sources, outs)]
            if a.dry_run:
                for name, args in shots:
                    parse(args)
                    print(f"{name}: {args[0]} -> {args[1][9:]}")
            else:
                print(f"Added: {len(q.add(shots))} shots")
        elif a.action == "list":
            if a.json:
                keys = ("id", "name", "status", "args", "percent", "where", "result")
                data = [{k: getattr(j, k) for k in keys} for j in q.jobs()]
                print(json.dumps({"folder": str(q.dir), "paused": q.paused, "shots": data}, indent=1))
            else:
                _show(q)
        elif a.action == "run":
            return _run(q, a)
        elif a.action in ("pause", "resume"):
            q.pause(a.action == "pause")
        elif a.action == "cancel":
            for j in _chosen(q, a, a.all, (PENDING, RUNNING)):
                q.cancel(j)
        elif a.action == "retry":
            for j in _chosen(q, a, a.failed, (FAILED,)):
                q.retry(j)
        elif a.action == "remove":
            for j in _chosen(q, a, a.done, (DONE,)):
                q.remove(j)
        elif a.action == "move":
            q.move([q.get(s) for s in a.shots], a.where)
        elif a.action == "log":
            j = q.get(a.shot)
            path = q.log_path(j)
            print(path.read_text(errors="replace") if path.exists() else "No messages yet", end="")
        elif a.action == "use":
            choose_folder(a.folder)
            print(f"Queue: {default_folder()}")
    except (QueueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
