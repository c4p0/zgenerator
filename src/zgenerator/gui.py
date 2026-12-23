# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Desktop interface: zgen-gui [shot]. Layout inspired by Sammie-Roto 2.

Generation runs in a separate `zgen` process: the window never blocks, cancelling frees
the VRAM, and finished work is resumed just like in the terminal.
"""

from __future__ import annotations

import codecs
import dataclasses
import hashlib
import json
import re
import signal
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, repeat
from pathlib import Path

import cv2
import numpy as np
import torch
from PySide6.QtCore import QEvent, QPointF, QProcess, QProcessEnvironment, QRectF, QSettings
from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QFontDatabase, QIcon, QImage
from PySide6.QtGui import QKeySequence, QPainter, QPalette, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSpinBox, QSplitter, QStyle, QStyleOptionSlider, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from . import __version__, system
from .media import MediaError, _ocio_config, open_clip, open_matte
from .gui_queue import QueuePanel
from .i18n import ES, retranslate, set_language, system_language, tr, tr_error
from .jobs import PHASES, PROGRESS
from .names import IMAGE_EXT, VIDEO_EXT, as_sequence, default_output, outputs_for
from .viewer import _read_z, _small

PROXY = 1280  # viewer proxy width; Z is always generated at the original resolution
Z_BUDGET = 2 << 30  # bytes of RAM for the Z proxies
MODES = [
    ("Relative (0-1, 1 = near)", "relative"),
    ("Metric (Z in meters)", "metric"),
    ("Inverse (1/Z, in 1/m)", "inverse"),
]
MAX_SHOTS = 300  # shots whose settings are remembered


# --- Background loading -----------------------------------------------------------------------


class Loader(QThread):
    """Loads proxies in order. Each signal carries its loader so stale ones can be discarded."""

    opened = Signal(object, object)
    item = Signal(object, int, object)
    failed = Signal(object, str)
    done = Signal(object)

    def __init__(self, work) -> None:
        super().__init__()
        self.work, self.stopped = work, False

    def run(self) -> None:
        try:
            self.work(self)
        except Exception as e:  # noqa: BLE001  shown in the console
            if not self.stopped:
                self.failed.emit(self, str(e) or type(e).__name__)
        if not self.stopped:
            self.done.emit(self)


def clip_work(source: str, colorspace: str, exposure: float, start: int, missing: bool):
    def work(job: Loader) -> None:
        clip = open_clip(source, colorspace, exposure, None, start, missing)
        to_display = clip.transform()
        job.opened.emit(job, clip)
        k = min(1.0, PROXY / clip.width)
        frames = clip.read((round(clip.width * k), round(clip.height * k)))

        def encode(img):
            rgb = to_display(_small(img, PROXY)).permute(1, 2, 0).numpy()
            bgr = (rgb[..., ::-1] * 255 + 0.5).astype(np.uint8)
            return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]

        try:
            _each(job, encode, zip(clip.frames, frames))
        finally:
            frames.close()

    return work


def _each(job: Loader, func, pairs) -> None:
    """func(value) in parallel, delivered in order and with bounded RAM."""
    pending: deque = deque()
    with ThreadPoolExecutor(6) as pool:
        for frame, value in chain(pairs, repeat((None, None), 12)):
            if job.stopped:
                break
            if value is not None:
                pending.append((frame, pool.submit(func, value)))
            if pending and (len(pending) > 12 or value is None):
                f, result = pending.popleft()
                job.item.emit(job, f, result.result())


def z_work(pattern: str, wanted: set[int]):
    def work(job: Loader) -> None:
        clip = open_clip(pattern, allow_missing=True)
        pairs = [(f, p) for f, p in zip(clip.frames, clip.files) if f in wanted]
        if not pairs:
            raise MediaError("The Z and the plate share no frame numbers")
        _, mode = _read_z(pairs[0][1])
        job.opened.emit(job, mode)
        fit = (Z_BUDGET / (2 * len(pairs)) * clip.width / clip.height) ** 0.5
        width = int(min(960, clip.width, max(160, fit)))
        _each(job, lambda p: _small(_read_z(p)[0], width).astype(np.float16), pairs)

    return work


def matte_work(source: str, clip, channel: str, offset: int):
    def work(job: Loader) -> None:
        matte = open_matte(source, clip, channel, offset)
        job.opened.emit(job, matte.channel)

        def load(path):
            m = (_small(matte._load(path), 960) * 255 + 0.5).astype(np.uint8)
            return cv2.imencode(".png", m)[1]

        _each(job, load, list(zip(clip.frames, matte.files)))

    return work


# --- Viewer -----------------------------------------------------------------------------------


def to_qimage(a: np.ndarray, fmt) -> QImage:
    a = np.ascontiguousarray(a)
    return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], fmt).copy()


class Viewer(QWidget):
    clicked = Signal(int, int)  # pixel of the original image, y from the top
    hovered = Signal(object)
    zoomed = Signal()
    dropped = Signal(str)
    dropped_many = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setMinimumSize(320, 180)
        self.size_px = (0, 0)
        self.rgb = self.z = self.matte = None
        self.mode, self.wipe, self.mix = "rgb", 0.5, 0.5
        self.points: list[tuple[int, int, str, bool]] = []
        self.message = "Drop a video or a sequence here, or use File > Open"
        self.zoom, self.center = None, QPointF()  # zoom None: fit to window
        self._grab = None

    def scale(self) -> float:
        w, h = self.size_px
        return self.zoom or min(self.width() / max(w, 1), self.height() / max(h, 1))

    def rect_px(self) -> QRectF:
        w, h = self.size_px
        s = self.scale()
        c = QPointF(w / 2, h / 2) if self.zoom is None else self.center
        return QRectF(self.width() / 2 - c.x() * s, self.height() / 2 - c.y() * s, w * s, h * s)

    def to_image(self, pos: QPointF) -> QPointF:
        r, s = self.rect_px(), self.scale()
        return QPointF((pos.x() - r.x()) / s, (pos.y() - r.y()) / s)

    def fit(self) -> None:
        self.zoom = None
        self.zoomed.emit()
        self.update()

    def set_zoom(self, zoom: float, anchor: QPointF | None = None) -> None:
        if not self.size_px[0]:
            return
        anchor = anchor or QPointF(self.width() / 2, self.height() / 2)
        fixed = self.to_image(anchor)
        self.zoom = min(32.0, max(0.02, zoom))
        offset = anchor - QPointF(self.width() / 2, self.height() / 2)
        self.center = fixed - offset / self.zoom
        self.zoomed.emit()
        self.update()

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 24, 24))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale() < 4)
        r = self.rect_px()
        if self.size_px[0]:
            show_z = self.mode != "rgb" and self.z is not None
            if self.rgb is not None and not (self.mode == "z" and show_z):
                p.drawImage(r, self.rgb)
            if show_z and self.mode == "wipe":
                x = r.x() + r.width() * self.wipe
                p.save()
                p.setClipRect(QRectF(x, 0, self.width() - x, self.height()))
                p.drawImage(r, self.z)
                p.restore()
                p.fillRect(QRectF(x - 1, r.y(), 2, r.height()), QColor(255, 170, 0))
            elif show_z:
                p.setOpacity(self.mix if self.mode == "mix" else 1.0)
                p.drawImage(r, self.z)
                p.setOpacity(1.0)
            if self.matte is not None:
                p.drawImage(r, self.matte)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            for x, y, text, here in self.points:
                c = QPointF(r.x() + (x + 0.5) * self.scale(), r.y() + (y + 0.5) * self.scale())
                p.setPen(QPen(QColor(255, 235, 0) if here else QColor(150, 150, 150), 2))
                p.setBrush(QColor(0, 200, 60) if here else QColor(80, 80, 80))
                p.drawEllipse(c, 5, 5)
                label = QRectF(c.x() + 10, c.y() - 10, p.fontMetrics().horizontalAdvance(text) + 8, 20)
                p.fillRect(label, QColor(0, 0, 0, 170))
                p.drawText(label, Qt.AlignmentFlag.AlignCenter, text)
        if self.message:
            p.setPen(QColor(190, 190, 190))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)

    def _on_wipe(self, pos: QPointF) -> bool:
        r = self.rect_px()
        return (
            self.mode == "wipe" and self.z is not None
            and abs(pos.x() - (r.x() + r.width() * self.wipe)) < 8
        )

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.MiddleButton:
            self._grab = ("pan", e.position(), self.to_image(self.rect().center().toPointF()))
        elif e.button() == Qt.MouseButton.LeftButton:
            if self._on_wipe(e.position()):
                self._grab = ("wipe",)
                return
            q = self.to_image(e.position())
            if 0 <= q.x() < self.size_px[0] and 0 <= q.y() < self.size_px[1]:
                self.clicked.emit(int(q.x()), int(q.y()))

    def mouseMoveEvent(self, e) -> None:
        if self._grab and self._grab[0] == "pan":
            self.zoom = self.scale()
            self.center = self._grab[2] - (e.position() - self._grab[1]) / self.zoom
            self.update()
        elif self._grab:
            r = self.rect_px()
            self.wipe = min(1.0, max(0.0, (e.position().x() - r.x()) / max(r.width(), 1)))
            self.update()
        else:
            on = self._on_wipe(e.position())
            self.setCursor(Qt.CursorShape.SplitHCursor if on else Qt.CursorShape.CrossCursor)
        q = self.to_image(e.position())
        inside = 0 <= q.x() < self.size_px[0] and 0 <= q.y() < self.size_px[1]
        self.hovered.emit((int(q.x()), int(q.y())) if inside else None)

    def mouseReleaseEvent(self, _) -> None:
        self._grab = None

    def leaveEvent(self, _) -> None:
        self.hovered.emit(None)

    def wheelEvent(self, e) -> None:
        self.set_zoom(self.scale() * 1.0015 ** e.angleDelta().y(), e.position())

    def resizeEvent(self, _) -> None:
        self.zoomed.emit()

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        paths = [p for u in e.mimeData().urls() if (p := u.toLocalFile())]
        if len(paths) > 1:
            self.dropped_many.emit(paths)
        elif paths:
            self.dropped.emit(paths[0])


class FrameSlider(QSlider):
    """Slider showing the working range (In/Out) and the frames with measured points."""

    def __init__(self) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self.span: tuple[int, int] | None = None
        self.marks: list[int] = []

    def _x(self, value: int) -> float:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        handle = self.style().pixelMetric(QStyle.PixelMetric.PM_SliderLength, opt, self)
        n = max(1, self.maximum() - self.minimum())
        return handle / 2 + (value - self.minimum()) / n * (self.width() - handle)

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        p = QPainter(self)
        if self.span:
            a, b = (self._x(v) for v in self.span)
            p.fillRect(QRectF(a, self.height() - 4, max(2, b - a), 3), QColor(255, 170, 0))
        for i in self.marks:
            p.fillRect(QRectF(self._x(i) - 1, 0, 3, 5), QColor(0, 200, 60))


# --- Window -----------------------------------------------------------------------------------


CHECKBOX = f"""
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid #888; border-radius: 3px; }}
QCheckBox::indicator:checked {{ background: #0a5ca8; border-color: #0a5ca8;
  image: url("{(Path(__file__).parent / 'check.svg').as_posix()}"); }}
QCheckBox::indicator:disabled {{ border-color: #666; }}
QCheckBox::indicator:checked:disabled {{ background: #666; }}
"""


def palette(dark: bool) -> QPalette:
    if not dark:
        return QPalette(QColor(240, 240, 240))
    pal = QPalette(QColor(48, 48, 48))
    R, G = QPalette.ColorRole, QPalette.ColorGroup
    colors = {R.Window: "#2d2d2d", R.Base: "#1f1f1f", R.AlternateBase: "#272727"}
    colors |= {R.Button: "#3c3c3c", R.Highlight: "#0a5ca8", R.ToolTipBase: "#1f1f1f"}
    for role in (R.WindowText, R.Text, R.ButtonText, R.ToolTipText, R.HighlightedText):
        colors[role] = "#dddddd"
    for role, c in colors.items():
        pal.setColor(role, QColor(c))
    for role in (R.WindowText, R.Text, R.ButtonText):
        pal.setColor(G.Disabled, role, QColor("#7a7a7a"))
    pal.setColor(R.PlaceholderText, QColor("#8a8a8a"))
    return pal


def apply_theme(dark: bool) -> None:
    app = QApplication.instance()
    app.setStyleSheet("")  # with an active style sheet, widgets do not inherit the new palette
    app.setPalette(palette(dark))
    app.setStyleSheet(CHECKBOX)


def shot_arguments(s: dict, source: str, video: bool) -> list[str]:
    """zgen arguments from the settings of a shot (see Window._shot_state)."""
    out, mode = s["output"].strip(), s["mode"]
    if not out:
        raise MediaError("The output file is missing")
    args = [source, f"--output={out}", "--mode", mode, "--colorspace", s["colorspace"].strip() or "auto"]
    if s["exposure"]:
        args.append(f"--exposure={s['exposure']:g}")
    if video:
        args.append(f"--start-frame={s['start']}")
    if s["missing"]:
        args.append("--allow-missing")
    if s["span"]:
        args.append(f"--frames={s['span'][0]}-{s['span'][1]}")
    cuts = s["cuts"]
    if cuts == "manual":
        cuts = ",".join(re.findall(r"\d+", s["cut_list"]))
        if not cuts:
            raise MediaError("Manual cuts: enter at least one frame")
    args.append(f"--cuts={cuts}")
    if mode == "relative":
        args += ["--invert"] if s["invert"] else []
    else:
        lens = s["lens"]
        if not lens and not s["refs"]:
            raise MediaError(
                "Metric and inverse modes need the focal length or a measured distance. "
                "Set it in the Camera tab"
            )
        if lens:
            args.append(f"{lens}={s['focal']}")
        if lens == "--focal-mm":
            args.append(f"--sensor-mm={s['sensor']}")
        args += [f"--ref-distance={f},{x},{y},{m}" for f, x, y, m in s["refs"]]
        args.append(f"--max-distance={s['max_distance']}")
    if matte := s["matte"].strip():
        args += [f"--matte={matte}", f"--matte-offset={s['matte_offset']}"]
        args.append(f"--matte-channel={s['matte_channel'].strip() or 'auto'}")
    if not s["refine"]:
        args.append("--no-refine")
    args.append(f"--size={s['size']}")
    args += [f for k, f in (("with_rgb", "--with-rgb"), ("half", "--half"), ("overwrite", "--overwrite")) if s.get(k)]
    if s["preview"]:
        p = Path(out)
        name = re.sub(r"[._-]?(#+|%0?\d*d)", "", p.stem) or "preview"
        args.append(f"--preview={p.with_name(name + '.mp4')}")
    return args


class Window(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"zgenerator {__version__}")
        self.prefs = QSettings("zgenerator", "gui")
        self.source, self.clip, self.frame = "", None, 0
        self.rgb: dict[int, np.ndarray] = {}
        self.z: dict[int, np.ndarray] = {}
        self.mattes: dict[int, np.ndarray] = {}
        self.z_mode, self.z_range = "relative", [np.inf, -np.inf]
        self.refs: list[list] = []  # [frame, x, y from the bottom, meters]
        self.span: tuple[int, int] | None = None
        self.jobs: dict[str, Loader] = {}
        self.retired: set[Loader] = set()
        self.proc: QProcess | None = None
        self.cancelled = False
        self.matte_key = self.loaded_key = self.old_clip = None
        self.pending_z = ""  # result to show when the shot opens
        self.opened = False  # the current shot opened at least once: its settings are worth saving
        self.play = QTimer(self, timeout=self._advance)
        self.reload_timer = QTimer(self, singleShot=True, interval=500, timeout=self._reload)
        self.matte_timer = QTimer(self, singleShot=True, interval=400, timeout=self._load_matte)

        self.viewer = Viewer()
        self.viewer.clicked.connect(self._add_point)
        self.viewer.hovered.connect(self._hover)
        self.viewer.zoomed.connect(lambda: self._hover(None))
        self.viewer.dropped.connect(self.open_source)
        self.viewer.dropped_many.connect(lambda paths: self.queue_panel.add_paths(paths))

        bottom = QSplitter(Qt.Orientation.Horizontal)
        bottom.addWidget(self._points_panel())
        self.console_panel = self._console_panel()  # the queue already writes in it
        self.queue_panel = QueuePanel(self)
        self.lower = QTabWidget()
        self.lower.addTab(self.console_panel, "Console")
        self.lower.addTab(self.queue_panel, "Queue")
        bottom.addWidget(self.lower)
        bottom.setSizes([400, 700])
        top = QWidget()
        col = QVBoxLayout(top)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self.viewer, 1)
        col.addLayout(self._transport())
        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(top)
        left.addWidget(bottom)
        left.setStretchFactor(0, 1)
        left.setSizes([680, 260])
        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        main.addWidget(self._sidebar())
        main.setStretchFactor(0, 1)
        main.setSizes([1130, 370])
        main.setCollapsible(1, False)
        main.setContentsMargins(6, 6, 6, 0)
        self.setCentralWidget(main)
        self.position = QLabel()
        self.statusBar().addWidget(self.position)
        self._menus()
        self._sync()
        self.defaults = self._shot_state()
        screen = self.screen().availableGeometry().size()
        self.resize(min(1500, screen.width() - 20), min(1000, screen.height() - 50))  # leaves room for the title
        if geometry := self.prefs.value("geometry"):
            self.restoreGeometry(geometry)
        self.log(f"zgenerator {__version__}")
        self.set_language(self.prefs.value("language") or system_language())

    # Construction

    def set_language(self, code: str) -> None:
        self.language = set_language(code)
        for act in self.languages.actions():
            act.setChecked(act.data() == self.language)
        retranslate(self)
        # The width depends on the language and on the size of the system's font.
        need = max(self.tabs.widget(i).widget().minimumSizeHint().width() for i in range(self.tabs.count()))
        bar = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        self.side.setMinimumWidth(max(330, need + bar + 24))
        self.viewer.message = tr(self.viewer.message)
        self._describe()
        self._set_refs(self.refs)
        self._sync()
        self.queue_panel.refresh()
        self.viewer.update()

    def _describe(self) -> None:
        clip = self.clip
        if clip:
            info = f"{clip.width}x{clip.height}, {len(clip)} frames ({clip.frames[0]}-{clip.frames[-1]})"
            self.source_label.setText(f"{clip.path.name}\n{info}\nColor: {clip.colorspace}")

    def _menus(self) -> None:
        def add(menu, text, slot, key=None):
            act = QAction(text, self)
            if key:
                act.setShortcut(QKeySequence(key))
            act.triggered.connect(lambda *_: slot())
            menu.addAction(act)
            return act

        m = self.menuBar().addMenu("&File")
        add(m, "Open video or sequence…", self._ask_source, "Ctrl+O")
        add(m, "Open matte…", self._ask_matte, "Ctrl+M")
        add(m, "Open existing Z…", self._ask_z)
        add(m, "Reset shot settings", self._reset_shot)
        m.addSeparator()
        add(m, "Quit", self.close, "Ctrl+Q")
        m = self.menuBar().addMenu("&View")
        for i in range(self.view.count()):
            add(m, self.view.itemText(i), lambda i=i: self.view.setCurrentIndex(i), str(i + 1))
        m.addSeparator()
        add(m, "Fit to window", self.viewer.fit, "F")
        add(m, "100%", lambda: self.viewer.set_zoom(1.0), "Ctrl+1")
        m.addSeparator()
        self.dark = QAction("Dark theme", self, checkable=True)
        self.dark.setChecked(self.prefs.value("dark", True, bool))
        self.dark.toggled.connect(apply_theme)
        m.addAction(self.dark)
        m = m.addMenu("Language")
        group = QActionGroup(self)
        for code, name in (("en", "English"), ("es", "Español")):
            act = add(m, name, lambda code=code: self.set_language(code))
            act.setCheckable(True)
            act.setData(code)
            group.addAction(act)
        self.languages = group
        m = self.menuBar().addMenu("&Help")
        add(m, "Shortcuts and controls", self._help, "F1")
        for key, slot in {
            "Space": self._toggle_play,
            "Left": lambda: self._step(-1),
            "Right": lambda: self._step(1),
            "Home": lambda: self._goto(0),
            "End": lambda: self._goto(self.slider.maximum()),
            "I": lambda: self._mark(0),
            "O": lambda: self._mark(1),
        }.items():
            QShortcut(QKeySequence(key), self, activated=slot)

    def _transport(self) -> QVBoxLayout:
        self.slider = FrameSlider()
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.valueChanged.connect(self._show)
        self.frame_label = QLabel("–")
        self.frame_label.setMinimumWidth(56)
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row = QHBoxLayout()
        row.addWidget(QLabel("Frame:"))
        row.addWidget(self.slider, 1)
        row.addWidget(self.frame_label)

        icons, controls = QStyle.StandardPixmap, QHBoxLayout()

        def button(text, tip, slot, icon=None):
            b = QPushButton(text)
            if icon:
                b.setIcon(self.style().standardIcon(icon))
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda *_: slot())
            controls.addWidget(b)
            return b

        button("", "Previous frame (←)", lambda: self._step(-1), icons.SP_MediaSeekBackward)
        self.play_btn = button("", "Play (space)", self._toggle_play, icons.SP_MediaPlay)
        button("", "Next frame (→)", lambda: self._step(1), icons.SP_MediaSeekForward)
        for b, width in (
            (button("In", "Range start (I)", lambda: self._mark(0)), 44),
            (button("Out", "Range end (O)", lambda: self._mark(1)), 44),
            (button("All", "Process the whole clip", self._clear_span), 56),
        ):
            text = max(b.fontMetrics().horizontalAdvance(t) for t in (b.text(), ES.get(b.text(), "")))
            b.setMaximumWidth(max(width, text + 16))
        self.span_label = QLabel()
        controls.addWidget(self.span_label)
        controls.addStretch(1)
        self.show_matte = QCheckBox("Matte")
        self.show_points = QCheckBox("Points")
        self.false_color = QCheckBox("False color")
        for box in (self.show_matte, self.show_points):
            box.setChecked(True)
        for box in (self.show_matte, self.show_points, self.false_color):
            box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            box.toggled.connect(self._refresh)
            controls.addWidget(box)
        self.view = QComboBox()
        self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for text, mode in (("RGB", "rgb"), ("Z", "z"), ("Wipe RGB / Z", "wipe"), ("Mix 50%", "mix")):
            self.view.addItem(text, mode)
        self.view.currentIndexChanged.connect(self._refresh)
        controls.addWidget(QLabel("View:"))
        controls.addWidget(self.view)
        col = QVBoxLayout()
        col.addLayout(row)
        col.addLayout(controls)
        return col

    def _points_panel(self) -> QWidget:
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 4, 0, 0)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Measured distances</b>"), 1)
        clear = QPushButton("Delete all")
        clear.clicked.connect(lambda: self._set_refs([]))
        head.addWidget(clear)
        col.addLayout(head)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Frame", "X", "Y", "Meters", ""])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemChanged.connect(self._edited)
        self.table.cellClicked.connect(lambda r, _: self._goto_frame(self.refs[r][0]))
        col.addWidget(self.table)
        return panel

    def _console_panel(self) -> QWidget:
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 4, 0, 0)
        self.console = QPlainTextEdit(readOnly=True)
        self.console.setMaximumBlockCount(5000)
        self.console.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        col.addWidget(self.console)
        return panel

    def _sidebar(self) -> QWidget:
        tabs = QTabWidget()
        self.tabs = tabs

        def tab(name):
            page = QWidget()
            col = QVBoxLayout(page)
            area = QScrollArea(widgetResizable=True)
            area.setFrameShape(QScrollArea.Shape.NoFrame)
            area.setWidget(page)
            tabs.addTab(area, name)
            return col

        def group(col, title):
            box = QGroupBox(title)
            form = QFormLayout(box)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            col.addWidget(box)
            return form

        def spin(value, lo, hi, step=1.0, decimals=None, suffix=""):
            s = QSpinBox() if decimals is None else QDoubleSpinBox(decimals=decimals)
            s.setRange(lo, hi)
            s.setSingleStep(int(step) if decimals is None else step)
            s.setValue(value)
            s.setSuffix(suffix)
            s.setKeyboardTracking(False)
            return s

        def hint(form, text):
            label = QLabel(text, wordWrap=True)
            label.setEnabled(False)
            form.addRow(label)

        def path_row(form, title, edit, ask):
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            b = QPushButton("…")
            b.setAccessibleName(f"Choose {title.lower()}")
            b.setMaximumWidth(32)
            b.clicked.connect(lambda *_: ask())
            row.addWidget(b)
            form.addRow(title, row)

        # Depth
        col = tab("Depth")
        form = group(col, "Input")
        self.source_label = QLabel("No shot", wordWrap=True)
        form.addRow(self.source_label)
        self.colorspace = QComboBox(editable=True)
        self.colorspace.addItems(["auto", "srgb", "linear", "acescg"])
        self.colorspace.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.colorspace.setMinimumContentsLength(12)
        self.colorspace.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.colorspace.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.colorspace.completer().setCompletionMode(
            self.colorspace.completer().CompletionMode.PopupCompletion
        )
        self.colorspace.setToolTip("auto: EXR linear, others sRGB. Type to search OCIO")
        form.addRow("Colorspace", self.colorspace)
        self.exposure = spin(0, -10, 10, 0.5, 2, " stops")
        self.exposure.setToolTip("Only changes what the model and the viewer see")
        form.addRow("Exposure", self.exposure)
        self.start = spin(1, 0, 9_999_999)
        self.start.setToolTip("Number of a video's first frame")
        form.addRow("First frame", self.start)
        self.missing = QCheckBox("Allow missing frames")
        form.addRow(self.missing)
        self.colorspace.activated.connect(self._queue_reload)
        self.colorspace.lineEdit().editingFinished.connect(self._queue_reload)
        for w in (self.exposure, self.start):
            w.valueChanged.connect(self._queue_reload)
        self.missing.toggled.connect(self._queue_reload)

        form = group(col, "Z channel")
        self.mode = QComboBox()
        for text, value in MODES:
            self.mode.addItem(text, value)
        self.mode.currentIndexChanged.connect(self._sync)
        form.addRow("Mode", self.mode)
        self.invert = QCheckBox("Invert (0 = near)")
        form.addRow(self.invert)
        self.max_distance = spin(1000, 1, 100_000, 10, 1, " m")
        form.addRow("Max. distance", self.max_distance)

        form = group(col, "Cuts")
        self.cuts = QComboBox()
        for text, value in (("Detect", "auto"), ("Single shot", "none"), ("Manual", "manual")):
            self.cuts.addItem(text, value)
        self.cuts.currentIndexChanged.connect(self._sync)
        form.addRow("Shots", self.cuts)
        self.cut_list = QLineEdit(placeholderText="1050, 1100")
        form.addRow("Frames", self.cut_list)
        self.cut_here = QPushButton("Add current frame")
        self.cut_here.clicked.connect(self._add_cut)
        form.addRow(self.cut_here)

        form = group(col, "Quality")
        self.refine = QCheckBox("Refine edges using RGB", checked=True)
        form.addRow(self.refine)
        self.size_px = spin(518, 140, 1400, 14, None, " px")
        self.size_px.setToolTip("Short side for the model. Higher: more detail, VRAM and time")
        form.addRow("Resolution", self.size_px)
        col.addStretch(1)

        # Camera
        col = tab("Camera")
        self.camera_hint = QLabel(
            "Only used in metric and inverse modes. The focal length or a measured distance is "
            "required; with both, the result is more accurate.", wordWrap=True,
        )
        col.addWidget(self.camera_hint)
        form = group(col, "Lens")
        self.lens_box = form.parentWidget()
        self.lens = QComboBox()
        for text, value in (
            ("Unknown", ""), ("Focal length in mm", "--focal-mm"),
            ("Focal length in pixels", "--focal-px"), ("Horizontal FOV", "--hfov"),
        ):
            self.lens.addItem(text, value)
        self.lens.currentIndexChanged.connect(self._sync)
        form.addRow("Type", self.lens)
        self.focal = spin(35, 0.1, 100_000, 1, 2)
        form.addRow("Value", self.focal)
        self.sensor = spin(36, 1, 100, 0.1, 2, " mm")
        form.addRow("Sensor width", self.sensor)
        form = group(col, "Add measured distance")
        self.point_box = form.parentWidget()
        self.meters = spin(3, 0.01, 100_000, 0.1, 2, " m")
        form.addRow("Distance", self.meters)
        hint(form, "Left click in the viewer: adds a point at this distance from the camera.")
        col.addStretch(1)

        # Matte
        col = tab("Matte")
        form = group(col, "Subject matte")
        self.matte = QLineEdit(placeholderText="None")
        path_row(form, "File", self.matte, self._ask_matte)
        self.matte_channel = QLineEdit("auto")
        form.addRow("Channel", self.matte_channel)
        self.matte_offset = spin(0, -999_999, 999_999)
        self.matte_offset.setToolTip("Matte frame minus plate frame")
        form.addRow("Offset", self.matte_offset)
        clear = QPushButton("Remove matte")
        clear.clicked.connect(lambda: (self.matte.clear(), self._queue_matte()))
        form.addRow(clear)
        hint(form, "Defines the subject's edge in the Z. Shown in red in the viewer: check "
                   "that it matches on a frame with motion.")
        for w in (self.matte, self.matte_channel):
            w.editingFinished.connect(self._queue_matte)
        self.matte_offset.valueChanged.connect(self._queue_matte)
        col.addStretch(1)

        # Output
        col = tab("Output")
        form = group(col, "File")
        self.output = QLineEdit(placeholderText="out/shot.####.exr")
        path_row(form, "EXR", self.output, self._ask_output)
        self.with_rgb = QCheckBox("Include original channels")
        self.with_rgb.setToolTip("RGB, metadata and Z in a single EXR")
        form.addRow(self.with_rgb)
        self.half = QCheckBox("16-bit Z")
        self.half.setToolTip("Much smaller files, with less precision in distant Z")
        form.addRow(self.half)
        self.preview = QCheckBox("Create review MP4")
        form.addRow(self.preview)
        self.overwrite = QCheckBox("Overwrite existing EXRs")
        form.addRow(self.overwrite)
        folder = QPushButton("Open output folder")
        folder.clicked.connect(self._open_folder)
        form.addRow(folder)
        col.addStretch(1)

        self.generate = QPushButton("Generate Z")
        self.generate.setMinimumHeight(38)
        self.generate.clicked.connect(self.start_run)
        self.cancel = QPushButton("Cancel", enabled=False)
        self.cancel.setMinimumHeight(38)
        self.cancel.clicked.connect(self.cancel_run)
        self.bar = QProgressBar(textVisible=True, value=0, format="Ready")
        row = QHBoxLayout()
        row.addWidget(self.generate, 2)
        row.addWidget(self.cancel, 1)
        self.to_queue = QPushButton("Add to queue")
        self.to_queue.setToolTip("With the current settings. The queue is in the tab at the bottom")
        self.to_queue.clicked.connect(self._to_queue)
        side = QWidget()
        self.side = side
        col = QVBoxLayout(side)
        col.setContentsMargins(4, 0, 0, 0)
        col.addWidget(tabs, 1)
        col.addWidget(self.bar)
        col.addLayout(row)
        col.addWidget(self.to_queue)
        # The wheel scrolls the panel: it must not change a value by accident.
        for w in [*side.findChildren(QSpinBox), *side.findChildren(QDoubleSpinBox),
                  *side.findChildren(QComboBox)]:
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            w.installEventFilter(self)
        return side

    def eventFilter(self, obj, e) -> bool:
        if e.type() == QEvent.Type.Wheel and not obj.hasFocus():
            e.ignore()
            return True
        return super().eventFilter(obj, e)

    def _sync(self) -> None:
        metric = self.mode.currentData() != "relative"
        self.invert.setEnabled(not metric)
        self.max_distance.setEnabled(metric)
        self.lens_box.setEnabled(metric)
        self.point_box.setEnabled(metric)
        kind = self.lens.currentData()
        self.focal.setEnabled(bool(kind))
        self.focal.setSuffix({"--focal-mm": " mm", "--focal-px": " px", "--hfov": "°"}.get(kind, ""))
        self.sensor.setEnabled(kind == "--focal-mm")
        manual = self.cuts.currentData() == "manual"
        self.cut_list.setEnabled(manual)
        self.cut_here.setEnabled(manual)
        self.generate.setEnabled(self.clip is not None and self.proc is None)
        self.to_queue.setEnabled(self.clip is not None)
        self.cancel.setEnabled(self.proc is not None)

    def log(self, text: str) -> None:
        self.console.appendPlainText(text)

    def error(self, text: str) -> None:
        self.log(f"Error: {text}")
        box = QMessageBox(QMessageBox.Icon.Warning, "zgenerator", tr_error(text), parent=self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _help(self) -> None:
        box = QMessageBox(QMessageBox.Icon.NoIcon, tr("Shortcuts and controls"), tr(
            "Wheel: zoom\nMiddle button: pan\nF: fit\n"
            "Left click: add measured distance (metric or inverse)\n"
            "Drag the orange line: wipe\n\nSpace: play\n← →: frame by frame\n"
            "Home / End: first or last frame\nI / O: range to process\n1-4: view"
        ), parent=self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    # Loading

    def _start_job(self, name: str, work, opened, item, done=None) -> None:
        self._stop_job(name)
        job = Loader(work)
        self.jobs[name] = job

        def current(slot):
            return lambda j, *a: slot(*a) if self.jobs.get(name) is j else None

        job.opened.connect(current(opened), Qt.ConnectionType.QueuedConnection)
        job.item.connect(current(item), Qt.ConnectionType.QueuedConnection)
        job.failed.connect(current(self.error), Qt.ConnectionType.QueuedConnection)
        job.done.connect(current(done or (lambda: None)), Qt.ConnectionType.QueuedConnection)
        job.start()

    def _stop_job(self, name: str) -> None:
        job = self.jobs.pop(name, None)
        if job:
            job.stopped = True
            self.retired.add(job)
        self.retired = {j for j in self.retired if not j.isFinished()}

    def open_source(self, path: str) -> None:
        if self.proc:
            self.error("A process is running. Wait for it to finish or cancel it")
            return
        self._save_shot()
        self.opened, self.pending_z = False, ""
        self.source = as_sequence(path)
        self.clip = None  # what is restored belongs to the new shot, not to this one
        self.prefs.setValue("folder", str(Path(path).parent))
        self._stop_job("matte")
        self._stop_job("z")
        self.z.clear()
        self.mattes.clear()
        self.matte.clear()
        self.matte_offset.setValue(0)
        self.cut_list.clear()
        self._set_refs([])
        self.span = None
        self.output.setText(str(default_output(Path(self.source))))
        self.overwrite.setChecked(False)
        if state := self._saved_shot():
            self._apply_state(state)
            self.log("Settings of this shot restored. To start over: File > Reset shot settings")
        self.viewer.fit()
        self._reload()

    def _queue_reload(self, *_) -> None:
        if self.source and self._input_key() != self.loaded_key:
            self.reload_timer.start()

    def _input_key(self) -> tuple:
        return (self.source, self.colorspace.currentText().strip() or "auto",
                self.exposure.value(), self.start.value(), self.missing.isChecked())

    def _reload(self) -> None:
        if self.proc:
            self.reload_timer.start()  # the shot does not change under a running process
            return
        self.reload_timer.stop()
        self.loaded_key = self._input_key()
        self.stop_play()
        self.rgb.clear()
        self.viewer.rgb = None
        self.viewer.message = tr("Opening…")
        self.viewer.update()
        self.source_label.setText(tr("Opening {name}…").format(name=Path(self.source).name))
        self.old_clip, self.clip = self.clip, None
        self._sync()
        self._start_job("clip", clip_work(*self.loaded_key), self._opened, self._got_rgb, self._loaded)

    def _opened(self, clip) -> None:
        old = self.old_clip
        self.clip = clip
        self.opened = True
        self.matte_key = None
        if old and old.frames != clip.frames:
            if self.refs or self.span:
                self.log("Frame numbering changed: points and range removed")
            self.span = None
            self._set_refs([])
            self._stop_job("z")
            self.z.clear()
        self._drop_invalid()
        keep = self.frame
        self.viewer.size_px = (clip.width, clip.height)
        self.viewer.message = ""
        self.start.setEnabled(clip.is_video)
        self.slider.setRange(0, len(clip) - 1)
        self._goto_frame(keep if keep in clip.frames else clip.frames[0])
        info = f"{clip.width}x{clip.height}, {len(clip)} frames ({clip.frames[0]}-{clip.frames[-1]})"
        self._describe()
        self.source_label.setToolTip(str(clip.path))
        self.log(f"{clip.path.name}: {info}, color {clip.colorspace}")
        self._update_span()
        self._sync()
        self._show()
        if self.matte.text():
            self._queue_matte()
        if self.pending_z:
            self.load_z(self.pending_z)
            self.pending_z = ""

    def _got_rgb(self, frame: int, jpg) -> None:
        self.rgb[frame] = jpg
        if frame == self.frame:
            self._refresh()
        if not self.proc:
            self.statusBar().showMessage(tr("Loading viewer:") + f" {len(self.rgb)}/{len(self.clip)}", 1500)

    def _loaded(self) -> None:
        if self.clip is None:
            self.source_label.setText(tr("Could not open"))
            self.viewer.message = tr("Could not open the shot")
            self.viewer.update()

    def load_z(self, pattern: str, wanted: list[int] | None = None) -> None:
        self.z.clear()
        self.z_range = [np.inf, -np.inf]

        def opened(mode):
            self.z_mode = mode
            if self.view.currentData() == "rgb":
                self.view.setCurrentIndex(self.view.findData("wipe"))

        def got(frame, z):
            self.z[frame] = z
            self.z_range = [min(self.z_range[0], float(z.min())), max(self.z_range[1], float(z.max()))]
            if frame == self.frame:
                self._refresh()

        self._start_job("z", z_work(pattern, set(wanted or self.clip.frames)), opened, got, self._refresh)

    def _queue_matte(self, *_) -> None:
        self.matte_timer.start()

    def _load_matte(self) -> None:
        text = self.matte.text().strip()
        key = (text, self.matte_channel.text().strip() or "auto", self.matte_offset.value(),
               self.span, id(self.clip))
        if key == self.matte_key:
            return
        self.matte_key = key
        self._stop_job("matte")
        self.mattes.clear()
        self._refresh()
        if not text or self.clip is None:
            return
        frames = set(self._work_frames())
        pairs = [(f, p) for f, p in zip(self.clip.frames, self.clip.files) if f in frames]
        clip = dataclasses.replace(
            self.clip, frames=self._work_frames(), files=[p for _, p in pairs]
        )

        def got(frame, png):
            self.mattes[frame] = png
            if frame == self.frame:
                self._refresh()

        self._start_job(
            "matte", matte_work(text, clip, key[1], key[2]),
            lambda channel: self.log(f"Matte: channel '{channel}'"), got,
        )

    # Settings of each shot. "Overwrite" is left out on purpose: it must be a decision every time.

    def _fields(self) -> tuple[dict, dict, dict, dict]:
        combos = {"mode": self.mode, "cuts": self.cuts, "lens": self.lens}
        checks = {
            "missing": self.missing, "invert": self.invert, "refine": self.refine,
            "with_rgb": self.with_rgb, "half": self.half, "preview": self.preview,
        }
        numbers = {
            "exposure": self.exposure, "start": self.start, "max_distance": self.max_distance,
            "size": self.size_px, "focal": self.focal, "sensor": self.sensor,
            "meters": self.meters, "matte_offset": self.matte_offset,
        }
        texts = {
            "cut_list": self.cut_list, "matte": self.matte, "matte_channel": self.matte_channel,
            "output": self.output, "colorspace": self.colorspace.lineEdit(),
        }
        return combos, checks, numbers, texts

    def _shot_state(self) -> dict:
        combos, checks, numbers, texts = self._fields()
        return {
            **{k: w.currentData() for k, w in combos.items()},
            **{k: w.isChecked() for k, w in checks.items()},
            **{k: w.value() for k, w in numbers.items()},
            **{k: w.text() for k, w in texts.items()},
            "refs": self.refs, "span": self.span, "frame": self.frame,
        }

    def _apply_state(self, state: dict) -> None:
        combos, checks, numbers, texts = self._fields()
        for k, w in combos.items():
            w.setCurrentIndex(max(0, w.findData(state[k])))
        for k, w in checks.items():
            w.setChecked(state[k])
        for k, w in numbers.items():
            w.setValue(state[k])
        for k, w in texts.items():
            w.setText(state[k])
        self.span = tuple(state["span"]) if state["span"] else None
        self.frame = state["frame"]
        self._set_refs([list(r) for r in state["refs"]])

    def _shot_key(self, source: str = "") -> str:
        path = str(Path(source or self.source).expanduser().absolute())
        return "shots/" + hashlib.sha256(path.encode()).hexdigest()[:24]

    def _save_shot(self) -> None:
        if not self.opened:
            return
        self.prefs.setValue(self._shot_key(), json.dumps([time.time(), self._shot_state()]))
        self.prefs.beginGroup("shots")
        keys = self.prefs.childKeys()
        if len(keys) > MAX_SHOTS:
            keys.sort(key=lambda k: self._decode(self.prefs.value(k))[0])
            for k in keys[: len(keys) - MAX_SHOTS]:
                self.prefs.remove(k)
        self.prefs.endGroup()

    def _decode(self, text) -> tuple[float, dict]:
        """(date, settings). Missing ones, or all if it cannot be read, take their default value."""
        try:
            date, state = json.loads(text)
            good = {
                k: v for k, v in state.items()
                if k in self.defaults
                and (k == "span" or isinstance(v, type(self.defaults[k])))
            }
            if good.get("span"):
                good["span"] = [int(v) for v in good["span"]][:2]
                good["span"][1]  # both ends
            good["refs"] = [
                [int(f), int(x), int(y), float(m)] for f, x, y, m in good.get("refs", [])
            ]
            return float(date), {**self.defaults, **good}
        except (TypeError, ValueError, AttributeError, IndexError):
            return 0.0, {}

    def _saved_shot(self) -> dict:
        return self._decode(self.prefs.value(self._shot_key()))[1]

    def _reset_shot(self) -> None:
        if not self.source:
            return
        if self.proc:
            self.error("A process is running. Wait for it to finish or cancel it")
            return
        self.prefs.remove(self._shot_key())
        self.opened = False
        self._apply_state(self.defaults)
        self.open_source(self.source)

    def _drop_invalid(self) -> None:
        """Saved points and range that do not exist in the shot, if its files changed."""
        clip = self.clip
        refs = [
            r for r in self.refs
            if r[0] in clip.frames and 0 <= r[1] < clip.width and 0 <= r[2] < clip.height
        ]
        if len(refs) != len(self.refs):
            self.log("Points outside the shot removed")
            self._set_refs(refs)
        if self.span and not self._work_frames():
            self.log("Range outside the shot removed")
            self.span = None

    # Dialogs

    def _ask(self, title: str, exts, save: str | None = None) -> str:
        if save is not None:
            return QFileDialog.getSaveFileName(
                self, tr(title), save, "EXR (*.exr)",
                options=QFileDialog.Option.DontConfirmOverwrite,
            )[0]
        globs = " ".join(f"*{e} *{e.upper()}" for e in sorted(exts))
        folder = self.prefs.value("folder", str(Path.home()))
        return QFileDialog.getOpenFileName(
            self, tr(title), folder, tr("Supported ({globs});;All (*)").format(globs=globs)
        )[0]

    def _ask_source(self) -> None:
        if path := self._ask("Open a video or one frame of the sequence", VIDEO_EXT | IMAGE_EXT):
            self.open_source(path)

    def _ask_matte(self) -> None:
        if path := self._ask("Open one frame of the matte", IMAGE_EXT):
            self.matte.setText(as_sequence(path))
            self._queue_matte()

    def _ask_z(self) -> None:
        if self.clip is None:
            self.error("Open the shot first")
        elif path := self._ask("Open one frame of the Z", {".exr"}):
            self.load_z(as_sequence(path))

    def _ask_output(self) -> None:
        if path := self._ask("Save Z as", None, self.output.text()):
            p = Path(path)
            stem = p.stem if re.search(r"#|%0?\d*d", p.stem) else f"{p.stem}.####"
            self.output.setText(str(p.with_name(f"{stem}.exr")))

    def _open_folder(self) -> None:
        folder = Path(self.output.text()).expanduser().parent
        if self.output.text() and folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        else:
            self.error("The output folder does not exist yet")

    # Playback and range

    def _goto(self, index: int) -> None:
        self.slider.setValue(index)

    def _goto_frame(self, frame: int) -> None:
        if self.clip and frame in self.clip.frames:
            self._goto(self.clip.frames.index(frame))

    def _step(self, d: int) -> None:
        self.stop_play()
        self._goto(self.slider.value() + d)

    def _toggle_play(self) -> None:
        if self.play.isActive():
            self.stop_play()
        elif self.clip and len(self.clip) > 1:
            num, _, den = self.clip.fps.partition("/")
            self.play.start(max(1, round(1000 * float(den or 1) / max(float(num), 1))))
            self.play_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause))

    def stop_play(self) -> None:
        self.play.stop()
        self.play_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))

    def _advance(self) -> None:
        a, b = self.slider.span or (0, self.slider.maximum())
        i = self.slider.value() + 1
        i = i if a <= i <= b else a
        if self.clip.frames[i] in self.rgb:  # wait for the viewer instead of showing gaps
            self._goto(i)

    def _mark(self, end: int) -> None:
        if not self.clip:
            return
        a, b = self.span or (self.clip.frames[0], self.clip.frames[-1])
        if end:
            a, b = min(a, self.frame), self.frame
        else:
            a, b = self.frame, max(b, self.frame)
        self.span = (a, b)
        self._update_span()

    def _clear_span(self) -> None:
        self.span = None
        self._update_span()

    def _work_frames(self) -> list[int]:
        if not self.clip:
            return []
        a, b = self.span or (self.clip.frames[0], self.clip.frames[-1])
        return [f for f in self.clip.frames if a <= f <= b]

    def _update_span(self) -> None:
        frames = self._work_frames()
        self.slider.span = None
        if self.span and frames:
            index = self.clip.frames.index
            self.slider.span = (index(frames[0]), index(frames[-1]))
        self.span_label.setText(f"{self.span[0]}-{self.span[1]}" if self.span else "")
        self.slider.update()
        if self.matte.text():
            self._queue_matte()

    # Measured points

    def _add_point(self, x: int, y: int) -> None:
        if not self.clip:
            return
        if self.mode.currentData() == "relative":
            self.statusBar().showMessage(tr("Measured distances need metric or inverse mode"), 4000)
            return
        self._set_refs([*self.refs, [self.frame, x, self.clip.height - 1 - y, self.meters.value()]])
        self.log(f"Point: frame {self.frame}, ({x}, {self.clip.height - 1 - y}), {self.meters.value():g} m")

    def _set_refs(self, refs: list[list]) -> None:
        self.refs = refs
        self.table.blockSignals(True)
        self.table.setRowCount(len(refs))
        for r, ref in enumerate(refs):
            for c, value in enumerate(ref):
                item = QTableWidgetItem(f"{value:g}" if c == 3 else str(value))
                if c != 3:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r, c, item)
            b = QPushButton(tr("Delete"))
            b.clicked.connect(lambda *_, ref=ref: self._set_refs([q for q in self.refs if q is not ref]))
            self.table.setCellWidget(r, 4, b)
        self.table.blockSignals(False)
        self._refresh()

    def _edited(self, item) -> None:
        try:
            value = float(item.text().replace(",", "."))
            if not 0 < value < 1e6:
                raise ValueError
            self.refs[item.row()][3] = value
        except ValueError:
            self.statusBar().showMessage(tr("The distance must be a number greater than 0"), 4000)
        self._set_refs(self.refs)

    def _add_cut(self) -> None:
        if self.clip:
            cuts = {int(v) for v in re.findall(r"\d+", self.cut_list.text())} | {self.frame}
            self.cut_list.setText(", ".join(map(str, sorted(cuts))))

    # Drawing

    def _show(self, *_) -> None:
        if self.clip:
            self.frame = self.clip.frames[self.slider.value()]
            self.frame_label.setText(str(self.frame))
            self._refresh()

    def _refresh(self, *_) -> None:
        v = self.viewer
        v.mode = self.view.currentData()
        fmt = QImage.Format
        jpg = self.rgb.get(self.frame)
        if self.clip:
            v.message = "" if jpg is not None else tr("Loading frame…")
        v.rgb = None if jpg is None else to_qimage(cv2.imdecode(jpg, 1), fmt.Format_BGR888)
        z, v.z = self.z.get(self.frame), None
        if z is not None and v.mode != "rgb":
            lo, hi = self.z_range
            g = (z.astype(np.float32) - lo) / max(hi - lo, 1e-9)
            g = (np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8)
            if self.false_color.isChecked():
                v.z = to_qimage(cv2.applyColorMap(g, cv2.COLORMAP_TURBO), fmt.Format_BGR888)
            else:
                v.z = to_qimage(g, fmt.Format_Grayscale8)
        png, v.matte = self.mattes.get(self.frame), None
        if png is not None and self.show_matte.isChecked():
            m = cv2.imdecode(png, 0)
            over = np.zeros((*m.shape, 4), np.uint8)  # premultiplied BGRA
            if v.mode == "rgb" or v.z is None:  # over Z, outline only: it must not tint it
                over[..., 2] = over[..., 3] = (m * 0.3).astype(np.uint8)
            edges = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
            cv2.drawContours(over, edges, -1, (0, 0, 220, 255), 1)
            v.matte = to_qimage(over, fmt.Format_ARGB32_Premultiplied)
        v.points = []
        if self.show_points.isChecked() and self.clip:
            v.points = [
                (x, self.clip.height - 1 - y, f"{m:g} m", f == self.frame) for f, x, y, m in self.refs
            ]
            self.slider.marks = [self.clip.frames.index(f) for f, *_ in self.refs]
        self.slider.update()
        v.update()

    def _hover(self, pos) -> None:
        text = f"Zoom: {self.viewer.scale():.0%}" if self.clip else ""
        if pos and self.clip:
            x, y = pos
            text = f"Pos: ({x}, {self.clip.height - 1 - y})   {text}"
            z = self.z.get(self.frame)
            if z is not None:
                value = float(z[y * z.shape[0] // self.clip.height, x * z.shape[1] // self.clip.width])
                if self.z_mode == "metric":
                    text += f"   Z ≈ {1 / max(value, 1e-6):.2f} m"
                else:
                    text += f"   Z ≈ {value:.4f}" + (" 1/m" if self.z_mode == "inverse" else "")
        self.position.setText(text)

    # Process

    def arguments(self) -> list[str]:
        """The same line you would type in the terminal."""
        if self.clip is None:
            raise MediaError("Open the shot first")
        state = self._shot_state() | {"overwrite": self.overwrite.isChecked()}
        return shot_arguments(state, self._input_key()[0], self.clip.is_video)

    def settings_for(self, sources: list[str], outputs: list[str] | None = None) -> list[list[str]]:
        """Arguments of shots that may not be open: their saved settings or, without them, the
        current ones except what belongs to a single shot. With `outputs`, always the current ones."""
        current = self._shot_state() | {
            "refs": [], "span": None, "matte": "", "matte_offset": 0, "start": self.defaults["start"],
            "cuts": "auto" if self.cuts.currentData() == "manual" else self.cuts.currentData(),
        }
        result = []
        for i, (source, out) in enumerate(zip(sources, outputs or map(str, outputs_for(sources)))):
            saved = {} if outputs else self._decode(self.prefs.value(self._shot_key(source)))[1]
            state = saved or current | {"output": out}
            try:
                result.append(shot_arguments(state, source, Path(source).suffix.lower() in VIDEO_EXT))
            except MediaError as e:
                raise MediaError(f"{Path(source).name}: {tr_error(str(e))}") from e
        return result

    def show_z_when_open(self, pattern: str) -> None:
        self.pending_z = pattern

    def start_run(self) -> None:
        if self.proc or self.clip is None:
            return
        if self._input_key() != self.loaded_key:
            self._queue_reload()
            self.statusBar().showMessage(tr("Reloading the shot with the changes. Click again"), 4000)
            return
        try:
            args = self.arguments()
        except MediaError as e:
            self.error(str(e))
            return
        self._save_shot()
        self._stop_job("z")  # it will be rewritten
        self.z.clear()
        self._refresh()
        self.cancelled, self.tail, self.failure = False, "", ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        # What is being processed, even if the range or output changes while it runs.
        self.run_output, self.run_frames = self.output.text().strip(), self._work_frames()
        self.log("")
        proc = self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.stopper = system.Stopper()
        for name, value in self.stopper.env.items():
            env.insert(name, value)
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._output)
        proc.finished.connect(self._finished)
        proc.errorOccurred.connect(self._broken)
        self.bar.setValue(0)
        self.bar.setFormat(tr("Starting…"))
        self._sync()
        proc.start(sys.executable, ["-m", "zgenerator.cli", *args])

    def _to_queue(self) -> None:
        if self._input_key() != self.loaded_key:
            self._queue_reload()
            self.statusBar().showMessage(tr("Reloading the shot with the changes. Click again"), 4000)
            return
        self._save_shot()
        self.lower.setCurrentWidget(self.queue_panel)
        self.queue_panel.add_current()

    def cancel_run(self) -> None:
        if self.proc:
            self.cancelled = True
            self.cancel.setEnabled(False)
            self.bar.setFormat(tr("Cancelling…"))
            self.stopper.ask(self.proc.terminate)

    def _output(self) -> None:
        if not self.proc:
            return
        text = self.tail + self.decoder.decode(bytes(self.proc.readAllStandardOutput()))
        *lines, self.tail = re.split(r"[\r\n]", text)
        for m in PROGRESS.finditer(text):
            if m[1] in PHASES and not self.cancelled:
                base, weight = PHASES[m[1]]
                self.bar.setValue(base + weight * int(m[3]) // max(int(m[4]), 1))
                self.bar.setFormat(f"{tr(m[1])} {m[3]}/{m[4]}")
        for line in lines:
            if line.startswith("Error:"):
                self.failure = line[6:].strip()
            elif line.strip() and "%|" not in line and "f/s]" not in line and "/s]" not in line:
                self.log(line.rstrip())

    def _broken(self, what) -> None:
        if what == QProcess.ProcessError.FailedToStart:
            self._end("Did not start")
            self.error("Could not start zgen")

    def _finished(self, code: int, _status) -> None:
        if not self.proc:
            return
        self._output()
        if self.tail.startswith("Error:"):
            self.failure = self.tail[6:].strip()
        if self.cancelled:
            self._end("Cancelled")
            self.log("Cancelled. Click Generate Z with the same settings to resume.")
        elif code == 0:
            self._end("Finished", 100)
            self.load_z(self.run_output, self.run_frames)
        else:
            self._end("Error")
            self.error(self.failure or f"zgen exited with code {code}. See the console")

    def _end(self, text: str, value: int = 0) -> None:
        if self.proc:
            self.proc.deleteLater()
        self.proc = None
        self.bar.setValue(value)
        self.bar.setFormat(tr(text))
        self._sync()

    def closeEvent(self, e) -> None:
        self._save_shot()
        self.queue_panel.close_all()
        self.stop_play()
        self.reload_timer.stop()
        self.matte_timer.stop()
        if self.proc:
            proc, self.proc = self.proc, None
            self.stopper.ask(proc.terminate)
            if not proc.waitForFinished(10_000):
                proc.kill()
                proc.waitForFinished(2000)
        for name in list(self.jobs):
            self._stop_job(name)
        for job in self.retired:
            job.wait()
        self.prefs.setValue("geometry", self.saveGeometry())
        self.prefs.setValue("language", self.language)
        self.prefs.setValue("dark", self.dark.isChecked())
        super().closeEvent(e)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in ("-h", "--help"):
        print("usage: zgen-gui [video | shot.####.exr | folder]")
        return 0
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("zgenerator")
    app.setDesktopFileName("zgenerator")
    if system.WINDOWS:  # its own button in the taskbar, not the one of Python
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("c4p0.zgenerator")
        app.setWindowIcon(QIcon(str(Path(__file__).parents[2] / "zgenerator.ico")))
    app.setStyle("Fusion")
    torch.set_num_threads(1)  # the viewer already spreads frames across threads
    window = Window()
    apply_theme(window.dark.isChecked())
    import OpenImageIO as oiio

    try:
        window.colorspace.addItems(oiio.ColorConfig(_ocio_config()).getColorSpaceNames())
    except MediaError as e:
        window.log(f"Warning: {e}")
    signal.signal(signal.SIGINT, lambda *_: window.close())
    tick = QTimer(window, interval=250, timeout=lambda: None)  # lets Python handle Ctrl+C
    tick.start()
    window.show()
    if args:
        window.open_source(str(Path(args[0]).expanduser().absolute()))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
