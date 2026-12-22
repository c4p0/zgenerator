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
