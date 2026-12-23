# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Queue panel, with the real runner in another process and a fake network."""

import os
import time
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from zgenerator import gui, gui_queue, i18n, jobs  # noqa: E402

FAKE = str(Path(__file__).with_name("fake_serve.py"))


def pump(cond, seconds=40):
    end = time.time() + seconds
    while not cond():
        assert time.time() < end, "timeout"
        QApplication.processEvents()
        time.sleep(0.005)


@pytest.fixture
def day(tmp_path):
    for s in "abc":
        (tmp_path / "day" / s).mkdir(parents=True)
        for f in range(1, 4):
            img = np.random.rand(36, 64, 3).astype(np.float32)
            assert oiio.ImageBuf(img).write(str(tmp_path / f"day/{s}/{s}.{f}.png"), oiio.UINT8)
    return tmp_path / "day"


@pytest.fixture
def window(tmp_path, monkeypatch):
    def use(delay):
        code = (
            f"import sys; from zgenerator import jobs; jobs.SERVE = [sys.executable, {FAKE!r}, '{delay}']; "
            "jobs.BEAT = 0.1; jobs.gpus = lambda: []; sys.argv += ['--gpus', 'cpu']; sys.exit(jobs.main())"
        )
        monkeypatch.setattr(gui_queue, "RUN", ["-c", code])

    # The devices are those of a computer without a GPU, so the tests are the same everywhere.
    monkeypatch.setattr(jobs, "gpus", lambda: [])
    (tmp_path / "run").mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(tmp_path / "conf"))
    app = QApplication.instance() or QApplication([])
    use(0)
    w = gui.Window()
    w.errors = []
    w.queue_panel.window_ = w
    monkeypatch.setattr(w, "error", w.errors.append)
    w.use_delay = use
    w.show()
    yield w
    w.close()
    i18n.set_language("en")
    app.processEvents()


def names(p):
    return [j.name for j in p.jobs]


def test_folder_is_added_and_processed(window, day):
    p = window.queue_panel
    window.size_px.setValue(140)
    p.add_paths([str(day)])
    pump(lambda: len(p.jobs) == 3)
    assert all("--size=140" in j.args for j in p.jobs) and window.errors == []
    p.start()
    assert p.proc is not None
    pump(lambda: p.proc is None)
    pump(lambda: all(j.status in (jobs.DONE, jobs.FAILED) for j in p.jobs))
    assert [j.status for j in p.jobs] == [jobs.DONE] * 3, window.console.toPlainText()
    assert len(list(day.rglob("*_z.*.exr"))) == 9
    assert "3 of 3 done" in p.summary.text()
    window.set_language("es")
    assert "3 de 3 hechos" in p.summary.text() and p.table.item(0, 1).text() == "Hecho"


def test_select_move_remove_retry(window, day):
    p = window.queue_panel
    p.add_paths([str(day)])
    pump(lambda: len(p.jobs) == 3)
    first = names(p)
    p.table.selectRow(2)
    p._move("top")
    pump(lambda: names(p) == [first[2], *first[:2]])
    assert [j.name for j in p.selected()] == [first[2]]  # the selection follows the shot
    p._each("cancel")
    pump(lambda: p.jobs[0].status == jobs.CANCELLED)
    p._each("retry")
    pump(lambda: p.jobs[0].status == jobs.PENDING)
    p._each("remove")
    pump(lambda: names(p) == first[:2])
    assert not window.errors


def test_same_shots_twice_are_rejected(window, day):
    p = window.queue_panel
    p.add_paths([str(day)])
    pump(lambda: len(p.jobs) == 3)
    p.add_paths([str(day)])
    pump(lambda: window.errors)
    assert "same files" in window.errors[0] and len(p.jobs) == 3


def test_apply_settings_keeps_footage_and_output(window, day):
    p = window.queue_panel
    p.add_paths([str(day)])
    pump(lambda: len(p.jobs) == 3)
    before = [(j.args[0], j.output) for j in p.jobs]
    window.half.setChecked(True)
    window.size_px.setValue(280)
    p.table.selectAll()
    p.apply_settings()
    pump(lambda: all("--half" in j.args and "--size=280" in j.args for j in p.jobs))
    assert [(j.args[0], j.output) for j in p.jobs] == before


def test_closing_gives_the_shot_back(window, day):
    window.use_delay(30)
    p = window.queue_panel
    p.add_paths([str(day)])
    pump(lambda: len(p.jobs) == 3)
    p.start()
    pump(lambda: any(j.status == jobs.RUNNING and j.percent > 0 for j in p.jobs))
    started = time.time()
    window.close()
    assert time.time() - started < 20
    assert [j.status for j in jobs.Queue().jobs()] == [jobs.PENDING] * 3


def test_current_shot(window, day):
    p = window.queue_panel
    p.add_current()
    assert window.errors  # nothing is open
    window.open_source(str(day / "a/a.1.png"))
    pump(lambda: window.clip is not None and window.loaded_key == window._input_key())
    window.span = (2, 3)
    window.to_queue.click()
    pump(lambda: len(p.jobs) == 1)
    assert "--frames=2-3" in p.jobs[0].args and window.lower.currentWidget() is p
