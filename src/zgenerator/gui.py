# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Interfaz de escritorio: zgen-gui [plano]. Disposición inspirada en Sammie-Roto 2.

La generación corre en un proceso `zgen` aparte: la ventana no se bloquea, cancelar libera
la VRAM y lo hecho se reanuda igual que en la terminal.
"""

from __future__ import annotations

import codecs
import dataclasses
import re
import signal
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, repeat
from pathlib import Path

import cv2
import numpy as np
import torch
from PySide6.QtCore import QEvent, QPointF, QProcess, QProcessEnvironment, QRectF, QSettings
from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFontDatabase, QImage, QKeySequence
from PySide6.QtGui import QPainter, QPalette, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSpinBox, QSplitter, QStyle, QStyleOptionSlider, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from . import __version__
from .media import IMAGE_EXT, VIDEO_EXT, MediaError, _ocio_config, open_clip, open_matte
from .viewer import _read_z, _small

PROXY = 1280  # ancho del proxy del visor; el Z siempre se genera a resolución original
Z_BUDGET = 2 << 30  # bytes de RAM para los proxies de Z
MODES = [
    ("Relativo (0-1, 1 = cerca)", "relative"),
    ("Métrico (Z en metros)", "metric"),
    ("Inverso (1/Z, en 1/m)", "inverse"),
]
PHASES = {"Leyendo": (0, 20), "Depth": (20, 25), "Escribiendo": (45, 55)}
PROGRESS = re.compile(r"(Leyendo|Depth|Escala métrica|Escribiendo):\s+(\d+)%\|.*?\|\s*(\d+)/(\d+)")


# --- Carga en segundo plano -------------------------------------------------------------------


class Loader(QThread):
    """Carga proxies en orden. Cada señal lleva el propio loader para descartar los obsoletos."""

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
        except Exception as e:  # noqa: BLE001  se muestra en la consola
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
    """func(valor) en paralelo, entregado en orden y con la RAM acotada."""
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
            raise MediaError("El Z y el plano no comparten números de frame")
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


# --- Visor ------------------------------------------------------------------------------------


def to_qimage(a: np.ndarray, fmt) -> QImage:
    a = np.ascontiguousarray(a)
    return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], fmt).copy()


class Viewer(QWidget):
    clicked = Signal(int, int)  # píxel de la imagen original, y desde arriba
    hovered = Signal(object)
    zoomed = Signal()
    dropped = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setMinimumSize(320, 180)
        self.size_px = (0, 0)
        self.rgb = self.z = self.matte = None
        self.mode, self.wipe, self.mix = "rgb", 0.5, 0.5
        self.points: list[tuple[int, int, str, bool]] = []
        self.message = "Arrastra aquí un video o una secuencia, o usa Archivo > Abrir"
        self.zoom, self.center = None, QPointF()  # zoom None: ajustar a la ventana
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
        path = e.mimeData().urls()[0].toLocalFile()
        if path:
            self.dropped.emit(path)


class FrameSlider(QSlider):
    """Slider con el rango de trabajo (In/Out) y los frames con puntos medidos."""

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


# --- Ventana ----------------------------------------------------------------------------------


def default_output(source: Path) -> Path:
    stem = re.sub(r"[._-]?(#+|%0?\d*d|\d+)?$", "", source.stem) if (
        source.suffix.lower() in IMAGE_EXT
    ) else source.stem
    folder = source if source.is_dir() else source.parent
    return folder / "zgen" / f"{stem or folder.name}_z.####.exr"


def as_sequence(path: str) -> str:
    """plano.1001.exr -> plano.####.exr si hay más frames al lado."""
    p = Path(path)
    m = re.match(r"(.*?)(\d+)(\.[^.]+)\Z", p.name)
    if not m or p.suffix.lower() not in IMAGE_EXT:
        return path
    rx = re.compile(re.escape(m[1]) + r"\d+" + re.escape(m[3]) + r"\Z")
    if sum(1 for q in p.parent.iterdir() if rx.match(q.name)) < 2:
        return path
    return str(p.with_name(f"{m[1]}{'#' * len(m[2])}{m[3]}"))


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
    app.setStyleSheet("")  # con una hoja activa los widgets no heredan la paleta nueva
    app.setPalette(palette(dark))
    app.setStyleSheet(CHECKBOX)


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
        self.refs: list[list] = []  # [frame, x, y desde abajo, metros]
        self.span: tuple[int, int] | None = None
        self.jobs: dict[str, Loader] = {}
        self.retired: set[Loader] = set()
        self.proc: QProcess | None = None
        self.cancelled = False
        self.matte_key = self.loaded_key = self.old_clip = None
        self.play = QTimer(self, timeout=self._advance)
        self.reload_timer = QTimer(self, singleShot=True, interval=500, timeout=self._reload)
        self.matte_timer = QTimer(self, singleShot=True, interval=400, timeout=self._load_matte)

        self.viewer = Viewer()
        self.viewer.clicked.connect(self._add_point)
        self.viewer.hovered.connect(self._hover)
        self.viewer.zoomed.connect(lambda: self._hover(None))
        self.viewer.dropped.connect(self.open_source)

        bottom = QSplitter(Qt.Orientation.Horizontal)
        bottom.addWidget(self._points_panel())
        bottom.addWidget(self._console_panel())
        bottom.setSizes([430, 570])
        top = QWidget()
        col = QVBoxLayout(top)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self.viewer, 1)
        col.addLayout(self._transport())
        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(top)
        left.addWidget(bottom)
        left.setStretchFactor(0, 1)
        left.setSizes([720, 220])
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
        self.resize(1500, 1000)
        if geometry := self.prefs.value("geometry"):
            self.restoreGeometry(geometry)
        self.log(f"zgenerator {__version__}")

    # Construcción

    def _menus(self) -> None:
        def add(menu, text, slot, key=None):
            act = QAction(text, self)
            if key:
                act.setShortcut(QKeySequence(key))
            act.triggered.connect(lambda *_: slot())
            menu.addAction(act)
            return act

        m = self.menuBar().addMenu("&Archivo")
        add(m, "Abrir video o secuencia…", self._ask_source, "Ctrl+O")
        add(m, "Abrir matte…", self._ask_matte, "Ctrl+M")
        add(m, "Abrir Z existente…", self._ask_z)
        m.addSeparator()
        add(m, "Salir", self.close, "Ctrl+Q")
        m = self.menuBar().addMenu("&Ver")
        for i in range(self.view.count()):
            add(m, self.view.itemText(i), lambda i=i: self.view.setCurrentIndex(i), str(i + 1))
        m.addSeparator()
        add(m, "Ajustar a la ventana", self.viewer.fit, "F")
        add(m, "100 %", lambda: self.viewer.set_zoom(1.0), "Ctrl+1")
        m.addSeparator()
        self.dark = QAction("Tema oscuro", self, checkable=True)
        self.dark.setChecked(self.prefs.value("dark", True, bool))
        self.dark.toggled.connect(apply_theme)
        m.addAction(self.dark)
        m = self.menuBar().addMenu("A&yuda")
        add(m, "Atajos y controles", self._help, "F1")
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

        button("", "Frame anterior (←)", lambda: self._step(-1), icons.SP_MediaSeekBackward)
        self.play_btn = button("", "Reproducir (espacio)", self._toggle_play, icons.SP_MediaPlay)
        button("", "Frame siguiente (→)", lambda: self._step(1), icons.SP_MediaSeekForward)
        button("In", "Inicio del rango (I)", lambda: self._mark(0)).setMaximumWidth(44)
        button("Out", "Fin del rango (O)", lambda: self._mark(1)).setMaximumWidth(44)
        button("Todo", "Procesar el clip completo", self._clear_span).setMaximumWidth(56)
        self.span_label = QLabel()
        controls.addWidget(self.span_label)
        controls.addStretch(1)
        self.show_matte = QCheckBox("Matte")
        self.show_points = QCheckBox("Puntos")
        self.false_color = QCheckBox("Falso color")
        for box in (self.show_matte, self.show_points):
            box.setChecked(True)
        for box in (self.show_matte, self.show_points, self.false_color):
            box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            box.toggled.connect(self._refresh)
            controls.addWidget(box)
        self.view = QComboBox()
        self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for text, mode in (("RGB", "rgb"), ("Z", "z"), ("Wipe RGB / Z", "wipe"), ("Mezcla 50 %", "mix")):
            self.view.addItem(text, mode)
        self.view.currentIndexChanged.connect(self._refresh)
        controls.addWidget(QLabel("Vista:"))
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
        head.addWidget(QLabel("<b>Distancias medidas</b>"), 1)
        clear = QPushButton("Borrar todas")
        clear.clicked.connect(lambda: self._set_refs([]))
        head.addWidget(clear)
        col.addLayout(head)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Frame", "X", "Y", "Metros", ""])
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
        col.addWidget(QLabel("<b>Consola</b>"))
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
            b.setAccessibleName(f"Elegir {title.lower()}")
            b.setMaximumWidth(32)
            b.clicked.connect(lambda *_: ask())
            row.addWidget(b)
            form.addRow(title, row)

        # Depth
        col = tab("Depth")
        form = group(col, "Entrada")
        self.source_label = QLabel("Sin plano", wordWrap=True)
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
        self.colorspace.setToolTip("auto: EXR lineal, el resto sRGB. Escribe para buscar en OCIO")
        form.addRow("Colorspace", self.colorspace)
        self.exposure = spin(0, -10, 10, 0.5, 2, " stops")
        self.exposure.setToolTip("Solo cambia lo que ven el modelo y el visor")
        form.addRow("Exposición", self.exposure)
        self.start = spin(1, 0, 9_999_999)
        self.start.setToolTip("Número del primer frame de un video")
        form.addRow("Primer frame", self.start)
        self.missing = QCheckBox("Permitir frames faltantes")
        form.addRow(self.missing)
        self.colorspace.activated.connect(self._queue_reload)
        self.colorspace.lineEdit().editingFinished.connect(self._queue_reload)
        for w in (self.exposure, self.start):
            w.valueChanged.connect(self._queue_reload)
        self.missing.toggled.connect(self._queue_reload)

        form = group(col, "Canal Z")
        self.mode = QComboBox()
        for text, value in MODES:
            self.mode.addItem(text, value)
        self.mode.currentIndexChanged.connect(self._sync)
        form.addRow("Modo", self.mode)
        self.invert = QCheckBox("Invertir (0 = cerca)")
        form.addRow(self.invert)
        self.max_distance = spin(1000, 1, 100_000, 10, 1, " m")
        form.addRow("Distancia máx.", self.max_distance)

        form = group(col, "Cortes")
        self.cuts = QComboBox()
        for text, value in (("Detectar", "auto"), ("Un solo plano", "none"), ("Manual", "manual")):
            self.cuts.addItem(text, value)
        self.cuts.currentIndexChanged.connect(self._sync)
        form.addRow("Planos", self.cuts)
        self.cut_list = QLineEdit(placeholderText="1050, 1100")
        form.addRow("Frames", self.cut_list)
        self.cut_here = QPushButton("Añadir frame actual")
        self.cut_here.clicked.connect(self._add_cut)
        form.addRow(self.cut_here)

        form = group(col, "Calidad")
        self.refine = QCheckBox("Refinar bordes con el RGB", checked=True)
        form.addRow(self.refine)
        self.size_px = spin(518, 140, 1400, 14, None, " px")
        self.size_px.setToolTip("Lado corto para el modelo. Más alto: más detalle, VRAM y tiempo")
        form.addRow("Resolución", self.size_px)
        col.addStretch(1)

        # Cámara
        col = tab("Cámara")
        self.camera_hint = QLabel(
            "Solo se usa en los modos métrico e inverso. Hace falta la focal o una distancia "
            "medida; con ambas el resultado es más preciso.", wordWrap=True,
        )
        col.addWidget(self.camera_hint)
        form = group(col, "Lente")
        self.lens_box = form.parentWidget()
        self.lens = QComboBox()
        for text, value in (
            ("Desconocida", ""), ("Focal en mm", "--focal-mm"),
            ("Focal en píxeles", "--focal-px"), ("FOV horizontal", "--hfov"),
        ):
            self.lens.addItem(text, value)
        self.lens.currentIndexChanged.connect(self._sync)
        form.addRow("Dato", self.lens)
        self.focal = spin(35, 0.1, 100_000, 1, 2)
        form.addRow("Valor", self.focal)
        self.sensor = spin(36, 1, 100, 0.1, 2, " mm")
        form.addRow("Ancho sensor", self.sensor)
        form = group(col, "Añadir distancia medida")
        self.point_box = form.parentWidget()
        self.meters = spin(3, 0.01, 100_000, 0.1, 2, " m")
        form.addRow("Distancia", self.meters)
        hint(form, "Clic izquierdo en el visor: añade un punto a esta distancia de la cámara.")
        col.addStretch(1)

        # Matte
        col = tab("Matte")
        form = group(col, "Matte del sujeto")
        self.matte = QLineEdit(placeholderText="Ninguno")
        path_row(form, "Archivo", self.matte, self._ask_matte)
        self.matte_channel = QLineEdit("auto")
        form.addRow("Canal", self.matte_channel)
        self.matte_offset = spin(0, -999_999, 999_999)
        self.matte_offset.setToolTip("Frame del matte menos frame del plano")
        form.addRow("Offset", self.matte_offset)
        clear = QPushButton("Quitar matte")
        clear.clicked.connect(lambda: (self.matte.clear(), self._queue_matte()))
        form.addRow(clear)
        hint(form, "Define el borde del sujeto en el Z. Se ve en rojo en el visor: comprueba "
                   "que coincide en un frame con movimiento.")
        for w in (self.matte, self.matte_channel):
            w.editingFinished.connect(self._queue_matte)
        self.matte_offset.valueChanged.connect(self._queue_matte)
        col.addStretch(1)

        # Salida
        col = tab("Salida")
        form = group(col, "Archivo")
        self.output = QLineEdit(placeholderText="out/plano.####.exr")
        path_row(form, "EXR", self.output, self._ask_output)
        self.with_rgb = QCheckBox("Incluir canales originales")
        self.with_rgb.setToolTip("RGB, metadatos y Z en un solo EXR")
        form.addRow(self.with_rgb)
        self.preview = QCheckBox("Crear MP4 de revisión")
        form.addRow(self.preview)
        self.overwrite = QCheckBox("Reemplazar EXR existentes")
        form.addRow(self.overwrite)
        folder = QPushButton("Abrir carpeta de salida")
        folder.clicked.connect(self._open_folder)
        form.addRow(folder)
        col.addStretch(1)

        self.generate = QPushButton("Generar Z")
        self.generate.setMinimumHeight(38)
        self.generate.clicked.connect(self.start_run)
        self.cancel = QPushButton("Cancelar", enabled=False)
        self.cancel.setMinimumHeight(38)
        self.cancel.clicked.connect(self.cancel_run)
        self.bar = QProgressBar(textVisible=True, value=0, format="Listo")
        row = QHBoxLayout()
        row.addWidget(self.generate, 2)
        row.addWidget(self.cancel, 1)
        side = QWidget()
        side.setMinimumWidth(330)
        col = QVBoxLayout(side)
        col.setContentsMargins(4, 0, 0, 0)
        col.addWidget(tabs, 1)
        col.addWidget(self.bar)
        col.addLayout(row)
        # La rueda desplaza el panel: no debe cambiar un valor por accidente.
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
        self.cancel.setEnabled(self.proc is not None)

    def log(self, text: str) -> None:
        self.console.appendPlainText(text)

    def error(self, text: str) -> None:
        self.log(f"Error: {text}")
        box = QMessageBox(QMessageBox.Icon.Warning, "zgenerator", text, parent=self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _help(self) -> None:
        box = QMessageBox(QMessageBox.Icon.NoIcon, "Atajos y controles", (
            "Rueda: zoom\nBotón central: desplazar\nF: ajustar\n"
            "Clic izquierdo: añadir distancia medida (métrico o inverso)\n"
            "Arrastrar la línea naranja: wipe\n\nEspacio: reproducir\n← →: frame a frame\n"
            "Inicio / Fin: primer o último frame\nI / O: rango a procesar\n1-4: vista"
        ), parent=self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    # Carga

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
            self.error("Hay un proceso en marcha. Espera a que termine o cancélalo")
            return
        self.source = as_sequence(path)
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
        self.clip = None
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
            self.reload_timer.start()  # el plano no cambia bajo un proceso en marcha
            return
        self.loaded_key = self._input_key()
        self.stop_play()
        self.rgb.clear()
        self.viewer.rgb = None
        self.viewer.message = "Abriendo…"
        self.viewer.update()
        self.source_label.setText(f"Abriendo {Path(self.source).name}…")
        self.old_clip, self.clip = self.clip, None
        self._sync()
        self._start_job("clip", clip_work(*self.loaded_key), self._opened, self._got_rgb, self._loaded)

    def _opened(self, clip) -> None:
        old = self.old_clip
        self.clip = clip
        self.matte_key = None
        if old and old.frames != clip.frames:
            if self.refs or self.span:
                self.log("Cambió la numeración: se quitan los puntos y el rango")
            self.span = None
            self._set_refs([])
            self._stop_job("z")
            self.z.clear()
        keep = self.frame
        self.viewer.size_px = (clip.width, clip.height)
        self.viewer.message = ""
        self.start.setEnabled(clip.is_video)
        self.slider.setRange(0, len(clip) - 1)
        self._goto_frame(keep if keep in clip.frames else clip.frames[0])
        info = f"{clip.width}x{clip.height}, {len(clip)} frames ({clip.frames[0]}-{clip.frames[-1]})"
        self.source_label.setText(f"{clip.path.name}\n{info}\nColor: {clip.colorspace}")
        self.source_label.setToolTip(str(clip.path))
        self.log(f"{clip.path.name}: {info}, color {clip.colorspace}")
        self._update_span()
        self._sync()
        self._show()
        if self.matte.text():
            self._queue_matte()

    def _got_rgb(self, frame: int, jpg) -> None:
        self.rgb[frame] = jpg
        if frame == self.frame:
            self._refresh()
        if not self.proc:
            self.statusBar().showMessage(f"Cargando visor: {len(self.rgb)}/{len(self.clip)}", 1500)

    def _loaded(self) -> None:
        if self.clip is None:
            self.source_label.setText("No se pudo abrir")
            self.viewer.message = "No se pudo abrir el plano"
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
            lambda channel: self.log(f"Matte: canal '{channel}'"), got,
        )

    # Diálogos

    def _ask(self, title: str, exts, save: str | None = None) -> str:
        if save is not None:
            return QFileDialog.getSaveFileName(
                self, title, save, "EXR (*.exr)",
                options=QFileDialog.Option.DontConfirmOverwrite,
            )[0]
        globs = " ".join(f"*{e} *{e.upper()}" for e in sorted(exts))
        folder = self.prefs.value("folder", str(Path.home()))
        return QFileDialog.getOpenFileName(self, title, folder, f"Compatibles ({globs});;Todos (*)")[0]

    def _ask_source(self) -> None:
        if path := self._ask("Abrir video o un frame de la secuencia", VIDEO_EXT | IMAGE_EXT):
            self.open_source(path)

    def _ask_matte(self) -> None:
        if path := self._ask("Abrir un frame del matte", IMAGE_EXT):
            self.matte.setText(as_sequence(path))
            self._queue_matte()

    def _ask_z(self) -> None:
        if self.clip is None:
            self.error("Abre primero el plano")
        elif path := self._ask("Abrir un frame del Z", {".exr"}):
            self.load_z(as_sequence(path))

    def _ask_output(self) -> None:
        if path := self._ask("Guardar Z como", None, self.output.text()):
            p = Path(path)
            stem = p.stem if re.search(r"#|%0?\d*d", p.stem) else f"{p.stem}.####"
            self.output.setText(str(p.with_name(f"{stem}.exr")))

    def _open_folder(self) -> None:
        folder = Path(self.output.text()).expanduser().parent
        if self.output.text() and folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        else:
            self.error("La carpeta de salida aún no existe")

    # Reproducción y rango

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
        if self.clip.frames[i] in self.rgb:  # espera al visor en vez de mostrar huecos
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

    # Puntos medidos

    def _add_point(self, x: int, y: int) -> None:
        if not self.clip:
            return
        if self.mode.currentData() == "relative":
            self.statusBar().showMessage("Las distancias medidas necesitan modo métrico o inverso", 4000)
            return
        self._set_refs([*self.refs, [self.frame, x, self.clip.height - 1 - y, self.meters.value()]])
        self.log(f"Punto: frame {self.frame}, ({x}, {self.clip.height - 1 - y}), {self.meters.value():g} m")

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
            b = QPushButton("Borrar")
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
            self.statusBar().showMessage("La distancia debe ser un número mayor que 0", 4000)
        self._set_refs(self.refs)

    def _add_cut(self) -> None:
        if self.clip:
            cuts = {int(v) for v in re.findall(r"\d+", self.cut_list.text())} | {self.frame}
            self.cut_list.setText(", ".join(map(str, sorted(cuts))))

    # Dibujo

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
            v.message = "" if jpg is not None else "Cargando frame…"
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
            over = np.zeros((*m.shape, 4), np.uint8)  # BGRA premultiplicado
            if v.mode == "rgb" or v.z is None:  # sobre el Z, solo el contorno: no debe teñirlo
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

    # Proceso

    def arguments(self) -> list[str]:
        """La misma línea que se escribiría en la terminal."""
        out = self.output.text().strip()
        if not out:
            raise MediaError("Falta el archivo de salida")
        source, colorspace, exposure, start, missing = self._input_key()
        mode = self.mode.currentData()
        args = [source, f"--output={out}", "--mode", mode, "--colorspace", colorspace]
        if exposure:
            args.append(f"--exposure={exposure:g}")
        if self.clip.is_video:
            args.append(f"--start-frame={start}")
        if missing:
            args.append("--allow-missing")
        if self.span:
            args.append(f"--frames={self.span[0]}-{self.span[1]}")
        cuts = self.cuts.currentData()
        if cuts == "manual":
            cuts = ",".join(re.findall(r"\d+", self.cut_list.text()))
            if not cuts:
                raise MediaError("Cortes en manual: indica al menos un frame")
        args.append(f"--cuts={cuts}")
        if mode == "relative":
            args += ["--invert"] if self.invert.isChecked() else []
        else:
            lens = self.lens.currentData()
            if not lens and not self.refs:
                raise MediaError(
                    "El modo métrico o inverso necesita la focal o una distancia medida. "
                    "Indícala en la pestaña Cámara"
                )
            if lens:
                args.append(f"{lens}={self.focal.value()}")
            if lens == "--focal-mm":
                args.append(f"--sensor-mm={self.sensor.value()}")
            args += [f"--ref-distance={f},{x},{y},{m}" for f, x, y, m in self.refs]
            args.append(f"--max-distance={self.max_distance.value()}")
        if matte := self.matte.text().strip():
            args += [f"--matte={matte}", f"--matte-offset={self.matte_offset.value()}"]
            args.append(f"--matte-channel={self.matte_channel.text().strip() or 'auto'}")
        if not self.refine.isChecked():
            args.append("--no-refine")
        args.append(f"--size={self.size_px.value()}")
        for box, flag in ((self.with_rgb, "--with-rgb"), (self.overwrite, "--overwrite")):
            if box.isChecked():
                args.append(flag)
        if self.preview.isChecked():
            p = Path(out)
            name = re.sub(r"[._-]?(#+|%0?\d*d)", "", p.stem) or "preview"
            args.append(f"--preview={p.with_name(name + '.mp4')}")
        return args

    def start_run(self) -> None:
        if self.proc or self.clip is None:
            return
        if self._input_key() != self.loaded_key:
            self._queue_reload()
            self.statusBar().showMessage("Recargando el plano con los cambios. Vuelve a pulsar", 4000)
            return
        try:
            args = self.arguments()
        except MediaError as e:
            self.error(str(e))
            return
        self._stop_job("z")  # va a reescribirse
        self.z.clear()
        self._refresh()
        self.cancelled, self.tail, self.failure = False, "", ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        # Lo que se procesa, aunque se cambie el rango o la salida mientras corre.
        self.run_output, self.run_frames = self.output.text().strip(), self._work_frames()
        self.log("")
        proc = self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._output)
        proc.finished.connect(self._finished)
        proc.errorOccurred.connect(self._broken)
        self.bar.setValue(0)
        self.bar.setFormat("Iniciando…")
        self._sync()
        proc.start(sys.executable, ["-m", "zgenerator.cli", *args])

    def cancel_run(self) -> None:
        if self.proc:
            self.cancelled = True
            self.cancel.setEnabled(False)
            self.bar.setFormat("Cancelando…")
            self.proc.terminate()

    def _output(self) -> None:
        if not self.proc:
            return
        text = self.tail + self.decoder.decode(bytes(self.proc.readAllStandardOutput()))
        *lines, self.tail = re.split(r"[\r\n]", text)
        for m in PROGRESS.finditer(text):
            if m[1] in PHASES and not self.cancelled:
                base, weight = PHASES[m[1]]
                self.bar.setValue(base + weight * int(m[3]) // max(int(m[4]), 1))
                self.bar.setFormat(f"{m[1]} {m[3]}/{m[4]}")
        for line in lines:
            if line.startswith("Error:"):
                self.failure = line[6:].strip()
            elif line.strip() and "%|" not in line and "f/s]" not in line and "/s]" not in line:
                self.log(line.rstrip())

    def _broken(self, what) -> None:
        if what == QProcess.ProcessError.FailedToStart:
            self._end("No arrancó")
            self.error("No se pudo iniciar zgen")

    def _finished(self, code: int, _status) -> None:
        if not self.proc:
            return
        self._output()
        if self.tail.startswith("Error:"):
            self.failure = self.tail[6:].strip()
        if self.cancelled:
            self._end("Cancelado")
            self.log("Cancelado. Pulsa Generar Z con los mismos ajustes para reanudar.")
        elif code == 0:
            self._end("Terminado", 100)
            self.load_z(self.run_output, self.run_frames)
        else:
            self._end("Error")
            self.error(self.failure or f"zgen terminó con código {code}. Mira la consola")

    def _end(self, text: str, value: int = 0) -> None:
        if self.proc:
            self.proc.deleteLater()
        self.proc = None
        self.bar.setValue(value)
        self.bar.setFormat(text)
        self._sync()

    def closeEvent(self, e) -> None:
        self.stop_play()
        self.reload_timer.stop()
        self.matte_timer.stop()
        if self.proc:
            proc, self.proc = self.proc, None
            proc.terminate()
            if not proc.waitForFinished(10_000):
                proc.kill()
                proc.waitForFinished(2000)
        for name in list(self.jobs):
            self._stop_job(name)
        for job in self.retired:
            job.wait()
        self.prefs.setValue("geometry", self.saveGeometry())
        self.prefs.setValue("dark", self.dark.isChecked())
        super().closeEvent(e)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in ("-h", "--help"):
        print("uso: zgen-gui [video | plano.####.exr | carpeta]")
        return 0
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("zgenerator")
    app.setDesktopFileName("zgenerator")
    app.setStyle("Fusion")
    torch.set_num_threads(1)  # el visor ya reparte los frames entre hilos
    window = Window()
    apply_theme(window.dark.isChecked())
    import OpenImageIO as oiio

    try:
        window.colorspace.addItems(oiio.ColorConfig(_ocio_config()).getColorSpaceNames())
    except MediaError as e:
        window.log(f"Aviso: {e}")
    signal.signal(signal.SIGINT, lambda *_: window.close())
    tick = QTimer(window, interval=250, timeout=lambda: None)  # deja que Python atienda Ctrl+C
    tick.start()
    window.show()
    if args:
        window.open_source(str(Path(args[0]).expanduser().absolute()))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
