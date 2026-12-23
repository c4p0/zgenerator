# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""The queue, with real child processes and a fake network."""

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest

from zgenerator import jobs, names, system

FAKE = str(Path(__file__).with_name("fake_serve.py"))
CPU = ["--device", "cpu", "--size", "140"]


@pytest.fixture(autouse=True)
def fast(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "SERVE", [sys.executable, FAKE])
    monkeypatch.setattr(jobs, "BEAT", 0.1)
    (tmp_path / "run").mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))


@pytest.fixture
def plate(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for f in range(1, 5):
        assert oiio.ImageBuf(np.random.rand(36, 64, 3).astype(np.float32)).write(str(folder / f"p.{f}.png"), oiio.UINT8)
    return folder


def shot(plate, out, *args):
    return [str(plate), "-o", str(out / "z.####.exr"), *CPU, *args]


def runner(q, n=1, **k):
    lines = []
    r = jobs.Runner(q, ["cpu"] * n, log=lines.append, **k)
    for i, w in enumerate(r.workers):
        w.gpu = "cpu" if i == 0 else f"fake{i}"
    r.lines = lines
    return r


def states(q):
    return [j.status for j in q.jobs()]


def test_batch_goes_on_after_a_failure(plate, tmp_path, monkeypatch):
    q = jobs.Queue()
    (plate / "bad.mov").write_text("x")
    q.add([
        ("a", shot(plate, tmp_path / "a")),
        ("bad", [str(plate / "bad.mov"), "-o", str(tmp_path / "b/z.####.exr"), *CPU]),
        ("c", shot(plate, tmp_path / "c", "--half")),
    ])
    r = runner(q)
    assert r.run() == 1
    assert states(q) == ["done", "failed", "done"]
    assert "no video" in q.jobs()[1].result["error"]
    assert all(len(list((tmp_path / d).glob("z*.exr"))) == 4 for d in "ac")
    assert "64x36" in q.log_path(q.jobs()[0]).read_text()

    (plate / "bad.mov").unlink()
    assert jobs.main(["retry", "--failed"]) == 0 and states(q)[1] == "pending"
    runner(q).run()
    assert states(q)[1] == "failed" and "Does not exist" in q.jobs()[1].result["error"]
    assert jobs.main(["remove", "--done"]) == 0 and states(q) == ["failed"]
    assert len(list((tmp_path / "a").glob("z*.exr"))) == 4  # the results are not touched


def test_same_files_are_rejected(plate, tmp_path):
    q = jobs.Queue()
    out = tmp_path / "o"
    q.add([("a", shot(plate, out, "--frames", "1-2"))])
    q.add([("b", shot(plate, out, "--frames", "3-4"))])  # another range of the same output
    for args in (shot(plate, out), shot(plate, out, "--frames=2-3"),
                 [str(plate), f"--out={out}/z.%04d.exr"], [str(plate), f"-o{out}/z.#.exr"]):
        with pytest.raises(jobs.QueueError, match="same files"):
            q.add([("c", args)])
    with pytest.raises(jobs.QueueError, match="same files"):  # all or none
        q.add([("d", shot(plate, tmp_path / "d")), ("e", shot(plate, tmp_path / "d"))])
    assert len(q.jobs()) == 2
    q.cancel(q.jobs()[0])
    q.add([("c", shot(plate, out, "--frames=1-1"))])
    with pytest.raises(jobs.QueueError, match="same files"):
        q.retry(q.jobs()[0])


@pytest.mark.parametrize("args", [[], ["x"], ["x", "-o", "y.####.exr", "--size", "9"], ["x", "-o", "y", "--mode", "z"]])
def test_bad_options_are_rejected_when_adding(args, capsys):
    assert jobs.main(["add", "--", *args]) == 1
    assert "Error" in capsys.readouterr().err and jobs.Queue().jobs() == []


def test_paths_are_stored_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = jobs.absolute(["a b.mov", "-o", "o/z.####.exr", "--matte", "m.#.png", "--matte-offset", "2", "--preview=p.mp4"])
    t = str(tmp_path)
    full = lambda name: str(tmp_path / name)  # noqa: E731
    assert args == [full("a b.mov"), f"--output={full('o/z.####.exr')}", f"--matte={full('m.#.png')}",
                    "--matte-offset", "2", f"--preview={full('p.mp4')}"]
    assert jobs.absolute(args) == args
    mapped = jobs._map_paths(args, [(t, "/net/x")])
    assert mapped[0] == "/net/x/a b.mov" and mapped[1] == "--output=/net/x/o/z.####.exr"
    assert jobs._map_paths(["/ab/c"], [("/a", "/z")]) == ["/ab/c"]


def test_two_computers_add_the_same_output_at_once(plate, tmp_path):
    results = []

    def add(i):
        try:
            jobs.Queue().add([(str(i), shot(plate, tmp_path / str(i % 5)))])
            results.append(i % 5)
        except jobs.QueueError:
            pass

    threads = [threading.Thread(target=add, args=(i,)) for i in range(40)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == [0, 1, 2, 3, 4] == sorted(int(Path(j.output).parent.name) for j in jobs.Queue().jobs())
    assert not (jobs.Queue().dir / ".lock").exists()


def test_lock_of_a_dead_computer_is_ignored(plate, tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "LOCK_STALE", 0.3)
    q = jobs.Queue()
    (q.dir / ".lock").mkdir(parents=True)
    (q.dir / ".lock/other").touch()
    q.add([("a", shot(plate, tmp_path / "a"))])
    assert states(q) == ["pending"] and sorted(os.listdir(q.dir)) == [q.jobs()[0].id]


def test_terminal_closed_while_running(plate, tmp_path):
    q = jobs.Queue()
    q.add([(n, shot(plate, tmp_path / n)) for n in "ab"])

    def broken(_):
        raise BrokenPipeError

    r = jobs.Runner(q, ["cpu"], log=broken)
    assert r.run() == 0 and states(q) == ["done", "done"]


def test_shot_from_a_newer_version(plate, tmp_path):
    q = jobs.Queue()
    q.add([("a", shot(plate, tmp_path / "a"))])
    j = q.jobs()[0]
    j.args.append("--option-of-the-future")
    q._save(j)
    runner(q).run()
    assert "unrecognized arguments: --option-of-the-future" in q.jobs()[0].result["error"]


def test_order(plate, tmp_path):
    q = jobs.Queue()
    q.add([(n, shot(plate, tmp_path / n)) for n in "abcde"])
    order = lambda: "".join(j.name for j in q.jobs())  # noqa: E731
    pick = lambda s: [j for j in q.jobs() if j.name in s]  # noqa: E731
    for chosen, where, want in (
        ("c", "up", "acbde"), ("ab", "down", "cdabe"),  # they move as a block
        ("e", "top", "ecdab"), ("ec", "bottom", "dabec"), ("a", "up", "adbec"), ("c", "down", "adbec"),
    ):
        q.move(pick(chosen), where)
        assert order() == want, (chosen, where)


def test_each_shot_is_taken_once(plate, tmp_path):
    q = jobs.Queue()
    q.add([(str(i), shot(plate, tmp_path / str(i))) for i in range(30)])
    taken, runners = [], [runner(jobs.Queue()) for _ in range(8)]

    def work(r):
        while got := r.take():
            taken.append(got[0].name)
            jobs._write(q.attempt_dir(got[0].id, got[1]) / "result.json", {"status": "done"})

    threads = [threading.Thread(target=work, args=(r,)) for r in runners]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(taken, key=int) == [str(i) for i in range(30)]


def test_two_workers_share_the_queue(plate, tmp_path):
    q = jobs.Queue()
    q.add([(str(i), shot(plate, tmp_path / str(i))) for i in range(6)])
    for j in q.jobs():
        assert j.args[-1] == "140"
    r = runner(q, 2)
    assert r.run() == 0 and states(q) == ["done"] * 6
    assert {j.where.split()[-1] for j in q.jobs()} == {"cpu", "fake1"}


def test_cancel_and_stop(plate, tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "SERVE", [sys.executable, FAKE, "30"])
    q = jobs.Queue()
    q.add([(n, shot(plate, tmp_path / n)) for n in "abc"])
    q.cancel(q.jobs()[2])  # still waiting
    r = runner(q)
    t = threading.Thread(target=r.run)
    t.start()

    def wait(cond):
        end = time.time() + 30
        while not cond():
            assert time.time() < end, (states(q), r.lines)
            time.sleep(0.02)

    wait(lambda: q.jobs()[0].percent >= 20)
    with pytest.raises(jobs.QueueError, match="running"):
        q.remove(q.jobs()[0])
    q.cancel(q.jobs()[0])
    wait(lambda: states(q) == ["cancelled", "running", "cancelled"])
    r.stop.set()
    t.join(30)
    assert states(q) == ["cancelled", "pending", "cancelled"]  # what was stopped goes back to the queue


def test_shot_of_a_dead_process_is_taken_again(plate, tmp_path):
    q = jobs.Queue()
    q.add([("a", shot(plate, tmp_path / "a"))])
    j = q.jobs()[0]
    n = q.reserve(j)
    dead = jobs.identity() | {"pid": 2**22 + 5, "started": "1"}
    jobs._write(q.attempt_dir(j.id, n) / "beat.json", dead)
    assert states(q) == ["running"]
    r = runner(q)
    assert r.run() == 0 and states(q) == ["done"] and q.jobs()[0].attempt == 2


@pytest.mark.parametrize("mapped", [True, False])
def test_another_computer_resumes_with_other_paths(plate, tmp_path, mapped):
    """The disks are mounted elsewhere, or their path is a link, and SMB rounds the dates to 100 ns."""
    for f in plate.iterdir():
        os.utime(f, ns=(0, 1_700_000_000_123_456_789))
    pc = tmp_path / "pc"
    pc.symlink_to(tmp_path)
    q = jobs.Queue()
    q.add([("a", shot(pc / "in", pc / "out"))])
    assert runner(q).run() == 0
    (tmp_path / "out/z.0002.exr").unlink()
    if mapped:
        maps = [(str(pc), str(tmp_path / "net"))]
        (tmp_path / "net").symlink_to(tmp_path)
    else:  # the same path leads to another real folder
        (tmp_path / "disk").mkdir()
        for name in ("in", "out"):
            (tmp_path / name).rename(tmp_path / "disk" / name)
        pc.unlink()
        pc.symlink_to(tmp_path / "disk")
        maps = []
    for f in (pc / "in").iterdir():
        os.utime(f, ns=(0, 1_700_000_000_123_456_700))
    q.retry(q.jobs()[0])
    r = runner(q, maps=maps)
    assert r.run() == 0, r.lines
    assert "Resuming: 1 of 4" in q.log_path(q.jobs()[0]).read_text()


def test_shot_of_another_computer_waits_for_its_beat(plate, tmp_path, monkeypatch):
    now = [100.0]  # not the real clock: a busy computer sleeps longer
    monkeypatch.setattr(jobs.time, "monotonic", lambda: now[0])
    q = jobs.Queue()
    q.add([("a", shot(plate, tmp_path / "a"))])
    j = q.jobs()[0]
    n = q.reserve(j)
    beat = q.attempt_dir(j.id, n) / "beat.json"
    jobs._write(beat, {"machine": "other", "count": 0})
    watch = jobs.Watch(stale=0.2)
    assert not watch.lost(q.jobs()[0])
    now[0] += 0.15
    jobs._write(beat, {"machine": "other", "count": 1})
    assert not watch.lost(q.jobs()[0])
    now[0] += 0.15
    assert not watch.lost(q.jobs()[0])
    now[0] += 0.15
    assert watch.lost(q.jobs()[0])


def test_gives_up_on_a_shot_that_kills_the_computer(plate, tmp_path):
    q = jobs.Queue()
    q.add([("a", shot(plate, tmp_path / "a")), ("b", shot(plate, tmp_path / "b"))])
    for _ in range(jobs.MAX_LOST):
        j = q.jobs()[0]
        n = q.reserve(j)
        jobs._write(q.attempt_dir(j.id, n) / "beat.json", jobs.identity() | {"boot": "before"})
    runner(q).run()
    assert states(q) == ["failed", "done"] and "died 3 times" in q.jobs()[0].result["error"]
    q.retry(q.jobs()[0])
    runner(q).run()
    assert states(q) == ["done", "done"]


def test_full_disk_pauses_instead_of_failing_everything(plate, tmp_path, monkeypatch):
    q = jobs.Queue()
    q.add([(n, shot(plate, tmp_path / n)) for n in "abc"])
    r = runner(q)
    j, n = r.take()
    r.ended({"status": "failed", "error": "Not enough disk space in /x: about 9.0 GB are needed and 1.0 GB are free"})
    assert q.paused and r.take() is None and r.finished()
    assert jobs.main(["resume"]) == 0 and r.take()[0].name == "b"


@pytest.mark.parametrize("text", ["", "[]", "{", '{"args": 3}', '{"args": ["x"], "order": "a"}', '{"args": [1], "order": 1}'])
def test_damaged_entries_do_not_break_the_queue(plate, tmp_path, text):
    q = jobs.Queue()
    q.add([("a", shot(plate, tmp_path / "a"))])
    (q.dir / "x").mkdir()
    (q.dir / "x/job.json").write_text(text)
    (q.dir / "note.txt").write_text("mine")
    q.reserve(q.jobs()[0])
    (q.attempt_dir(q.jobs()[0].id, 1) / "beat.json").write_text(text)
    assert len(q.jobs()) == 1 and q.jobs()[0].percent == 0
    assert jobs.main(["list"]) == jobs.main(["list", "--json"]) == 0


def test_scan(tmp_path, capsys):
    d = tmp_path / "day"
    nl = " " if system.WINDOWS else "\n"  # there, names cannot have it
    for name in ("a.mov", "a.mp4", "s/x.0001.exr", "s/x.0002.exr", "s/zgen/x_z.0001.exr", "s/zgen/x_z.0002.exr",
                 "still1.png", ".hidden/b.mov", "._a.mov", "notes.txt", "take#2.mov", f"new{nl}line/a{nl}b.1.png", f"new{nl}line/a{nl}b.2.png"):
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text("")
    assert [Path(p).relative_to(d).as_posix() for p in names.discover(d)] == [
        "a.mov", "a.mp4", f"new{nl}line/a{nl}b.#.png", "s/x.####.exr", "take#2.mov"]
    assert jobs.main(["scan", str(d), "--output-dir", str(tmp_path / "o"), "--", "--half"]) == 0
    outs = [Path(j.output).relative_to(tmp_path).as_posix() for j in jobs.Queue().jobs()]
    assert outs == ["o/a_z.####.exr", "o/a_mp4_z.####.exr", f"o/new{nl}line/a{nl}b_z.####.exr", "o/s/x_z.####.exr", "o/take#2_z.####.exr"]
    assert names.split_pattern("take#2_z.####.exr") == ("take#2_z.", 4, ".exr")
    assert jobs.main(["scan", str(d / "none")]) == 1
    capsys.readouterr()
    assert jobs.main(["list", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["shots"]) == 5


def test_scan_skips_previous_results(plate, tmp_path):
    out = tmp_path / "in/results"
    runner_q = jobs.Queue()
    runner_q.add([("a", shot(plate, out))])
    assert runner(runner_q).run() == 0
    assert names.discover(plate) == [str(plate / "p.#.png")]


def test_chosen_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("ZGEN_QUEUE")
    assert jobs.default_folder() == tmp_path / "data/zgenerator/queue"
    assert jobs.main(["use", str(tmp_path / "net")]) == 0 and jobs.default_folder() == tmp_path / "net"
    assert jobs.main(["use"]) == 0 and jobs.default_folder() == tmp_path / "data/zgenerator/queue"


def test_child_is_reused_and_replaced(plate, tmp_path):
    q = jobs.Queue()
    q.add([(n, shot(plate, tmp_path / n)) for n in "ab"])
    r = runner(q)
    started = []
    real = r.workers[0]._start
    r.workers[0]._start = lambda: (started.append(1), real())
    assert r.run() == 0 and len(started) == 1
