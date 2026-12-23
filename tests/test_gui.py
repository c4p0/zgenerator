# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
import dataclasses
import os
import time

import numpy as np
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
pytest.importorskip("PySide6")
import OpenImageIO as oiio  # noqa: E402
from PySide6.QtCore import QPoint, QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from zgenerator import cli, gui  # noqa: E402
from zgenerator.pipeline import _write_exr  # noqa: E402


def wait(cond, seconds=20):
    end = time.time() + seconds
    while not cond():
        QApplication.processEvents()
        time.sleep(0.002)
        assert time.time() < end, "timeout"


def messages(w):
    found = w.findChildren(QMessageBox)
    texts = [b.text() for b in found]
    for b in found:
        b.close()
    return texts


@pytest.fixture
def window(tmp_path):
    fmt, scope = QSettings.Format.NativeFormat, QSettings.Scope.UserScope
    QSettings.setPath(fmt, scope, str(tmp_path / "conf"))
    app = QApplication.instance() or QApplication([])
    w = gui.Window()
    w.show()
    yield w
    w.close()
    app.processEvents()


@pytest.fixture
def plate(tmp_path):
    for f in range(1001, 1007):
        buf = oiio.ImageBuf(oiio.ImageSpec(64, 36, 3, oiio.UINT8))
        oiio.ImageBufAlgo.fill(buf, (0.5, 0.2, (f - 1000) / 10))
        assert buf.write(str(tmp_path / f"sh.{f}.png"))
    return tmp_path


def load(w, plate):
    w.open_source(str(plate / "sh.1003.png"))
    wait(lambda: w.clip and len(w.rgb) == 6)


def test_names(plate):
    assert gui.as_sequence(str(plate / "sh.1001.png")).endswith("sh.####.png")
    assert gui.as_sequence("/x/clip_01.mov") == "/x/clip_01.mov"
    assert gui.default_output(plate / "sh.####.png") == plate / "zgen" / "sh_z.####.exr"
    assert gui.default_output(plate / "C01.mov").name == "C01_z.####.exr"


def test_arguments_match_cli(window, plate):
    w = window
    load(w, plate)
    assert w.clip.frames[0] == w.frame == 1001
    w._goto_frame(1002)
    w._mark(0)
    w._goto_frame(1005)
    w._mark(1)
    w.mode.setCurrentIndex(w.mode.findData("metric"))
    w.lens.setCurrentIndex(w.lens.findData("--focal-mm"))
    w._set_refs([[1003, 10, 20, 3.5]])
    w.exposure.setValue(-1.5)
    w.matte.setText("/m/a.####.exr")
    w.matte_offset.setValue(-1)
    w.cuts.setCurrentIndex(w.cuts.findData("manual"))
    w.cut_list.setText("1003, 1004")
    w.preview.setChecked(True)
    a = cli.build_parser().parse_args(w.arguments())
    assert (a.frames, a.mode, a.focal_mm, a.sensor_mm) == ((1002, 1005), "metric", 35, 36)
    r = a.ref_distance[0]
    assert (r.frame, r.x, r.y, r.meters) == (1003, 10, 20, 3.5)
    assert (a.exposure, a.matte_offset, a.cuts) == (-1.5, -1, "1003,1004")
    assert a.preview == plate / "zgen" / "sh_z.mp4"
    w.mode.setCurrentIndex(w.mode.findData("relative"))
    a = cli.build_parser().parse_args(w.arguments())
    assert not a.ref_distance and a.focal_mm is None


def test_points(window, plate):
    w = window
    load(w, plate)

    def click(x, y):
        r, s = w.viewer.rect_px(), w.viewer.scale()
        pos = QPoint(round(r.x() + (x + 0.5) * s), round(r.y() + (y + 0.5) * s))
        QTest.mouseClick(w.viewer, Qt.MouseButton.LeftButton, pos=pos)

    click(10, 5)
    assert w.refs == []
    w.mode.setCurrentIndex(w.mode.findData("metric"))
    w.start_run()
    assert w.proc is None and "focal" in messages(w)[0]
    click(10, 5)
    assert w.refs == [[1001, 10, 30, 3.0]]
    w.viewer.set_zoom(w.viewer.scale() * 2)
    click(30, 12)
    assert w.refs[1][1:3] == [30, 23]
    w.table.item(0, 3).setText("4,25")
    assert w.refs[0][3] == 4.25
    w.table.item(0, 3).setText("-1")
    assert w.refs[0][3] == 4.25
    w.table.cellWidget(0, 4).click()
    assert len(w.refs) == 1


def test_z_and_errors(window, plate):
    w = window
    load(w, plate)
    for f in w.clip.frames:
        _write_exr(plate / f"z.{f}.exr", np.full((36, 64), 4.0, np.float32), {"zgen:mode": "metric"})
    w.load_z(str(plate / "z.####.exr"))
    wait(lambda: len(w.z) == 6)
    w._hover((5, 5))
    assert "4.00 m" in w.position.text()
    w.open_source(str(plate / "no.mov"))
    wait(lambda: w.findChildren(QMessageBox))
    assert "Does not exist" in messages(w)[0]
    assert not w.generate.isEnabled()


def test_result_uses_the_range_that_was_run(window, plate):
    w = window
    load(w, plate)
    for f in w.clip.frames:
        _write_exr(plate / f"z.{f}.exr", np.full((36, 64), 0.5, np.float32), {"zgen:mode": "relative"})
    w.span = (1005, 1006)  # the range changed while 1001-1003 was running
    w.load_z(str(plate / "z.####.exr"), [1001, 1002, 1003])
    wait(lambda: len(w.z) == 3)
    w.old_clip = w.clip
    w._opened(dataclasses.replace(w.clip, frames=[f + 100 for f in w.clip.frames]))
    assert not w.z and w.span is None  # different numbering: the previous Z no longer applies


def test_settings_of_each_shot(window, plate, tmp_path):
    w = window
    load(w, plate)
    w.mode.setCurrentIndex(w.mode.findData("metric"))
    w.lens.setCurrentIndex(w.lens.findData("--focal-mm"))
    w.focal.setValue(50)
    w.exposure.setValue(1.5)
    w.colorspace.setCurrentText("linear")
    w.half.setChecked(True)
    w.overwrite.setChecked(True)
    w.output.setText(str(tmp_path / "mine.####.exr"))
    wait(lambda: w.clip and w.clip.colorspace == "linear" and len(w.rgb) == 6)
    w._set_refs([[1003, 10, 20, 3.5]])
    w.span = (1002, 1004)
    w._goto_frame(1003)
    before = w._shot_state()

    other = tmp_path / "other"
    other.mkdir()
    for f in (1, 2):
        (other / f"b.{f}.png").write_bytes((plate / "sh.1001.png").read_bytes())
    w.open_source(str(other / "b.1.png"))
    wait(lambda: w.clip and len(w.rgb) == 2)
    assert w.refs == [] and w.span is None and not w.overwrite.isChecked()
    w.mode.setCurrentIndex(w.mode.findData("relative"))
    w.close()

    w2 = gui.Window()  # another session
    try:
        w2.show()
        w2.open_source(str(plate / "sh.1001.png"))
        wait(lambda: w2.clip and len(w2.rgb) == 6)
        assert w2._shot_state() == before
        assert not w2.overwrite.isChecked()
        assert not w2.reload_timer.isActive()  # opened only once
        a = cli.build_parser().parse_args(w2.arguments())
        assert (a.focal_mm, a.half, a.frames, a.colorspace) == (50, True, (1002, 1004), "linear")

        # The files changed: what no longer exists is dropped.
        w2.open_source(str(other / "b.1.png"))
        wait(lambda: w2.clip and len(w2.rgb) == 2)
        for f in (1001, 1002, 1003, 1004):
            (plate / f"sh.{f}.png").unlink()
        w2.open_source(str(plate / "sh.1005.png"))
        wait(lambda: w2.clip and len(w2.rgb) == 2)
        assert w2.refs == [] and w2.span is None and w2.focal.value() == 50

        w2._reset_shot()
        wait(lambda: w2.clip and len(w2.rgb) == 2)
        assert w2.focal.value() == 35 and w2.mode.currentData() == "relative"
        assert w2.output.text() == str(plate / "zgen" / "sh_z.####.exr")
    finally:
        w2.close()


@pytest.mark.parametrize("text", ["", "{", "[1]", "[1, 2]", '[1, {"focal": "x", "refs": 3, "new": 1}]',
                                  '[1, {"span": 5}]', '[1, {"span": [3]}]', '[1, {"refs": [[1]]}]'])
def test_damaged_settings_are_ignored(window, plate, text):
    w = window
    w.source = str(plate / "sh.####.png")
    w.prefs.setValue(w._shot_key(), text)
    load(w, plate)
    assert w.focal.value() == 35 and w.refs == [] and messages(w) == []


def test_only_the_latest_shots_are_kept(window, plate, monkeypatch):
    monkeypatch.setattr(gui, "MAX_SHOTS", 3)
    w = window
    load(w, plate)
    real = w.source
    for i in range(5):
        w.source = f"/x/{i}.mov"
        w._save_shot()
        time.sleep(0.002)
    kept = []
    for i in range(5):
        w.source = f"/x/{i}.mov"
        kept.append(bool(w._saved_shot()))
    w.source = real
    assert kept == [False, False, True, True, True]
