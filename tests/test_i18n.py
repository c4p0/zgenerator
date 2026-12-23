# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
import ast
import os
import re
from pathlib import Path

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton, QApplication, QComboBox, QGroupBox, QLabel, QLineEdit, QMenu, QTableWidget, QTabWidget, QWidget,
)

from zgenerator import gui, i18n  # noqa: E402

SRC = Path(gui.__file__).parent
SAME = {  # the same in both languages, or not a text
    "RGB", "Z", "Matte", "Wipe RGB / Z", "In", "Out", "…", "X", "Y", "Frame", "Frames", "Frame:", "EXR", "100%",
    "English", "Español", "1050, 1100", "out/shot.####.exr", "–", "Manual",
    "Scroll Left", "Scroll Right",  # arrows of Qt's tab bar: only for screen readers
}


@pytest.fixture
def window(tmp_path):
    QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(tmp_path / "conf"))
    app = QApplication.instance() or QApplication([])
    w = gui.Window()
    w.show()
    yield w
    w.close()
    i18n.set_language("en")
    app.processEvents()


def texts(w):
    found = []
    for x in [w, *w.findChildren(QWidget)]:
        found += [x.toolTip(), x.accessibleName()]
        if isinstance(x, (QLabel, QAbstractButton)):
            found.append(x.text())
        elif isinstance(x, (QGroupBox, QMenu)):
            found.append(x.title())
        elif isinstance(x, QLineEdit):
            found.append(x.placeholderText())
        elif isinstance(x, QComboBox) and not x.isEditable():
            found += [x.itemText(i) for i in range(x.count())]
        elif isinstance(x, QTabWidget):
            found += [x.tabText(i) for i in range(x.count())]
        elif isinstance(x, QTableWidget):
            found += [x.horizontalHeaderItem(i).text() for i in range(x.columnCount())]
    found += [a.text() for a in w.findChildren(QAction)]
    found = [re.split(r" · (?:/|[A-Z]:)", t)[0] for t in found]  # the folder of the queue
    return {t for t in found if t and not re.fullmatch(r"GPU .*|[\d.,\- ]+", t)}


def test_nothing_is_left_untranslated(window):
    window.set_language("en")
    english = texts(window) - SAME
    assert english <= set(i18n.ES), english - set(i18n.ES)
    window.set_language("es")
    spanish = texts(window) - SAME
    assert not spanish & set(i18n.ES), spanish & set(i18n.ES)
    window.set_language("en")
    assert texts(window) - SAME == english  # and back


def test_translations_are_reversible():
    assert len(set(i18n.ES.values())) == len(i18n.ES)
    assert not set(i18n.ES) & set(i18n.ES.values())
    for table in (i18n.ES, i18n.ERRORS):
        for en, es in table.items():
            assert sorted(re.findall(r"\{\w*\}", en)) == sorted(re.findall(r"\{\w*\}", es)), en


def test_language_is_remembered(window):
    window.set_language("es")
    assert window.generate.text() == "Generar Z"
    window.close()
    again = gui.Window()
    try:
        assert again.language == "es" and again.generate.text() == "Generar Z"
        assert again.bar.format() == "Listo" and "Suelta" in again.viewer.message
    finally:
        again.close()


@pytest.fixture(params=[1, 1.5])
def font(request):
    """The system may use larger letters."""
    app = QApplication.instance() or QApplication([])
    before, larger = app.font(), app.font()
    larger.setPointSizeF(before.pointSizeF() * request.param)
    app.setFont(larger)
    yield
    app.setFont(before)


def test_texts_fit(font, window):
    """In both languages the panel is not wider than its minimum: nothing is cut or scrolls sideways."""
    for code in ("en", "es"):
        window.set_language(code)
        window.resize(1100, 800)
        QApplication.processEvents()
        for i in range(window.tabs.count()):
            window.tabs.setCurrentIndex(i)
            QApplication.processEvents()
            area = window.tabs.widget(i)
            assert area.widget().minimumSizeHint().width() <= area.viewport().width(), (code, i)
        for b in window.findChildren(QAbstractButton):
            if b.isVisible() and b.text():
                assert b.fontMetrics().horizontalAdvance(b.text().replace("&", "")) <= b.width(), (code, b.text())


def messages():
    """Every message raised in the engine, with X in place of what is variable."""
    for name in ("media", "pipeline", "models", "jobs", "gui", "viewer"):
        for node in ast.walk(ast.parse((SRC / f"{name}.py").read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args):
                continue
            arg = node.exc.args[0]
            if isinstance(arg, ast.Constant):
                yield arg.value
            elif isinstance(arg, ast.JoinedStr):
                yield "".join(v.value if isinstance(v, ast.Constant) else "X" for v in arg.values)


def test_every_error_has_a_translation():
    i18n.set_language("es")
    try:
        only_terminal = ("--map", "--gpus", "Say which", "No videos or sequences in", "X: X", "RGB and Z share")
        missing = [m for m in messages() if i18n.tr_error(m) == m and not m.startswith(only_terminal)]
        assert not missing
        assert i18n.tr_error("Shot at index 0: Not enough valid pixels to estimate the metric scale").startswith(
            "Plano en el índice 0: No hay"
        )
        assert i18n.tr_error("Could not read /a: b/c.exr: x: y {z}") == "No se pudo leer /a: b/c.exr: x: y {z}"
    finally:
        i18n.set_language("en")
