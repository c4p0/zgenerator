# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Queue panel of the interface. The work is done by `zgen-queue run` in another process."""

from __future__ import annotations

import os
import queue
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from . import jobs, system
from .i18n import tr, tr_error
from .names import IMAGE_EXT, VIDEO_EXT, as_sequence, discover

RUN = ["-m", "zgenerator.jobs"]
STATES = {
    jobs.PENDING: "Waiting", jobs.RUNNING: "Processing", jobs.DONE: "Done",
    jobs.FAILED: "Failed", jobs.CANCELLED: "Cancelled",
}
COLORS = {jobs.RUNNING: "#d08a00", jobs.DONE: "#2e9e4f", jobs.FAILED: "#e04848"}


class Poller(QThread):
    """Everything that touches the queue folder: a slow network disk must not freeze the window."""

    updated = Signal(object, object, bool, str)  # folder, shots, paused, problem
    failed = Signal(str)
    said = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.queue, self.todo, self.stopped = jobs.Queue(), queue.Queue(), False

    def do(self, func) -> None:
        """func(queue) in this thread. What it returns, if anything, is shown in the console."""
        self.todo.put(func)

    def run(self) -> None:
        while not self.stopped:
            q = self.queue
            try:
                self.updated.emit(q.dir, q.jobs(), q.paused, "")
            except (jobs.QueueError, OSError) as e:
                self.updated.emit(q.dir, [], False, str(e))
            try:
                func = self.todo.get(timeout=1)
            except queue.Empty:
                continue
            while func:
                try:
                    if text := func(self.queue):
                        self.said.emit(text)
                except (jobs.QueueError, OSError, ValueError) as e:
                    self.failed.emit(str(e))
                func = self.todo.get_nowait() if not self.todo.empty() else None


class QueuePanel(QWidget):
    """`window` provides: settings_for(sources), arguments(), source, open_source(), log(), error()."""

    def __init__(self, window) -> None:
        super().__init__()
        self.window_, self.jobs, self.paused = window, [], False
        self.proc: QProcess | None = None
        self.setAcceptDrops(True)
        self.poller = Poller()
        self.poller.updated.connect(self._update)
        self.poller.failed.connect(window.error)
        self.poller.said.connect(window.log)

        self.add_btn, self.more_btn = QPushButton("Add"), QPushButton("Selection")
        self.options_btn = QPushButton("Options")
        self.start_btn, self.pause_btn = QPushButton("Start queue"), QPushButton("Pause")
        self.start_btn.clicked.connect(self.toggle)
        self.pause_btn.clicked.connect(lambda: self.poller.do(lambda q, on=not self.paused: q.pause(on)))
        self.pause_btn.setToolTip("Take no new shots, on any computer. Those running finish")
        self.add_menu, self.more_menu, self.options_menu = QMenu(self), QMenu(self), QMenu(self)
        for button, menu in (
            (self.add_btn, self.add_menu), (self.more_btn, self.more_menu), (self.options_btn, self.options_menu)
        ):
            button.setMenu(menu)
        row = QHBoxLayout()
        for b in (self.add_btn, self.more_btn, self.options_btn):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.pause_btn)
        row.addWidget(self.start_btn)
        for text, slot in (
            ("Current shot", self.add_current), ("Files…", self.ask_files), ("Folder and subfolders…", self.ask_folder)
        ):
            self.add_menu.addAction(text, slot)
        for text, where in (
            ("Move to the top", "top"), ("Move up", "up"), ("Move down", "down"), ("Move to the bottom", "bottom")
        ):
            self.more_menu.addAction(text, lambda w=where: self._move(w))
        self.more_menu.addSeparator()
        self.more_menu.addAction("Retry", lambda: self._each("retry"))
        self.more_menu.addAction("Cancel shot", lambda: self._each("cancel"))
        self.more_menu.addAction("Remove from the queue", lambda: self._each("remove"))
        self.more_menu.addAction("Apply the current settings", self.apply_settings)
        self.more_menu.addSeparator()
        self.more_menu.addAction("Open in the viewer", self.open_shot)
        self.more_menu.addAction("Show messages", self.show_log)
        self.options_menu.addAction("Retry the failed ones", lambda: self._all("retry", jobs.FAILED))
        self.options_menu.addAction("Remove the finished ones", lambda: self._all("remove", jobs.DONE))
        self.options_menu.addSeparator()
        self.options_menu.addAction("Use a shared queue…", self.ask_queue)
        self.options_menu.addAction("Use my private queue", lambda: self.use(None))
        self.options_menu.addSeparator()
        self.devices = []
        for g in jobs.gpus():
            act = self.options_menu.addAction(f"GPU {g}")
            act.setCheckable(True)
            act.setChecked(True)
            self.devices.append((g, act))

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Shot", "State", "Progress", "Where"])
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        for column, width in ((0, 170), (1, 90), (3, 130)):
            self.table.setColumnWidth(column, width)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(
            lambda p: self.more_menu.popup(self.table.viewport().mapToGlobal(p))
        )
        self.table.cellDoubleClicked.connect(lambda *_: self.open_shot())
        self.summary = QLabel()
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 4, 0, 0)
        col.addLayout(row)
        col.addWidget(self.table, 1)
        col.addWidget(self.summary)
        self.poller.start()

    # Showing

    def _update(self, folder, found, paused, problem) -> None:
        if folder != self.poller.queue.dir:
            return  # of the previous queue
        self.jobs, self.paused, self.problem = found, paused, problem
        self.refresh()

    def refresh(self) -> None:
        keep = {j.id for j in self.selected()}
        self.table.setUpdatesEnabled(False)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.jobs))
        for r, j in enumerate(self.jobs):
            if j.status == jobs.RUNNING:
                phase = tr("Cancelling…") if j.cancelling else tr_error(j.beat.get("phase", ""))
                detail = f"{j.percent}%  {phase}"
            elif j.status == jobs.FAILED:
                detail = tr_error(j.result.get("error", ""))
            else:
                detail = f"{j.result['seconds']:.0f} s" if j.status == jobs.DONE and "seconds" in j.result else ""
            for c, text in enumerate((j.name, tr(STATES[j.status]), detail, j.where)):
                item = self.table.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(r, c, item)
                if item.text() != text:
                    item.setText(text)
                    item.setToolTip(text)
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, j.id)
                    item.setToolTip(f"{j.args[0] if j.args else ''}\n{j.output}")
                elif c == 1:
                    color = COLORS.get(j.status)
                    item.setData(Qt.ItemDataRole.ForegroundRole, QColor(color) if color else None)
        self._select(keep)
        self.table.blockSignals(False)
        self.table.setUpdatesEnabled(True)
        count = {s: sum(j.status == s for j in self.jobs) for s in STATES}
        text = tr("Empty queue: add shots with their current settings")
        if self.jobs:
            total = sum(100 if j.status in (jobs.FAILED, jobs.CANCELLED) else j.percent for j in self.jobs)
            text = tr("{done} of {all} done · {failed} failed · {percent}%").format(
                done=count[jobs.DONE], all=len(self.jobs), failed=count[jobs.FAILED],
                percent=total // len(self.jobs),
            )
        if self.paused:
            text += " · " + tr("PAUSED")
        if self.poller.queue.dir != self.private():
            text += f" · {self.poller.queue.dir}"
        self.summary.setText(getattr(self, "problem", "") or text)
        self.pause_btn.setText(tr("Resume") if self.paused else tr("Pause"))
        self.start_btn.setText(tr("Stop here") if self.proc else tr("Start queue"))

    @staticmethod
    def private() -> Path:
        return system.data_folder() / "queue"

    def selected(self) -> list[jobs.Job]:
        rows = {i.row() for i in self.table.selectedIndexes()}
        ids = {self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows if self.table.item(r, 0)}
        return [j for j in self.jobs if j.id in ids]

    def _select(self, ids: set[str]) -> None:
        """The selection follows the shots, not the rows."""
        now = {i.row() for i in self.table.selectedIndexes()}
        want = {r for r, j in enumerate(self.jobs) if j.id in ids}
        if now == want:
            return
        self.table.clearSelection()
        mode = self.table.selectionMode()
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for r in want:
            self.table.selectRow(r)
        self.table.setSelectionMode(mode)

    # Adding

    def add_current(self) -> None:
        try:
            args = self.window_.arguments()
        except RuntimeError as e:
            self.window_.error(str(e))
            return
        except AttributeError:
            self.window_.error("Open the shot first")
            return
        self._add([(jobs.shot_name(args[0]), args)])

    def add_sources(self, sources: list[str], folder: Path | None = None) -> None:
        try:
            shots = self.window_.settings_for(sources)
        except RuntimeError as e:
            self.window_.error(str(e))
            return
        self._add([(jobs.shot_name(s), args) for s, args in zip(sources, shots)])

    def _add(self, shots) -> None:
        self.poller.do(lambda q: tr("Added to the queue: {n}").format(n=len(q.add(shots))) if shots else None)

    def ask_files(self) -> None:
        globs = " ".join(f"*{e} *{e.upper()}" for e in sorted(VIDEO_EXT | IMAGE_EXT))
        folder = self.window_.prefs.value("folder", str(Path.home()))
        paths = QFileDialog.getOpenFileNames(
            self, tr("Add videos or one frame of each sequence"), folder,
            tr("Supported ({globs});;All (*)").format(globs=globs),
        )[0]
        self.add_paths(paths)

    def add_paths(self, paths: list[str]) -> None:
        sources = []
        for p in paths:
            sources += discover(Path(p)) if Path(p).is_dir() else [as_sequence(p)]
        sources = list(dict.fromkeys(sources))
        if sources:
            self.add_sources(sources)
        elif paths:
            self.window_.error("No videos or sequences found")

    def ask_folder(self) -> None:
        start = self.window_.prefs.value("folder", str(Path.home()))
        if path := QFileDialog.getExistingDirectory(self, tr("Add every shot of a folder"), start):
            self.add_paths([path])

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        self.add_paths([p for u in e.mimeData().urls() if (p := u.toLocalFile())])

    # Changing

    def _each(self, action: str) -> None:
        chosen = self.selected()
        self.poller.do(lambda q: [getattr(q, action)(j) for j in chosen] and None)

    def _all(self, action: str, status: str) -> None:
        chosen = [j for j in self.jobs if j.status == status]
        self.poller.do(lambda q: [getattr(q, action)(j) for j in chosen] and None)

    def _move(self, where: str) -> None:
        chosen = self.selected()
        self.poller.do(lambda q: q.move(chosen, where))

    def apply_settings(self) -> None:
        """Mode, camera, quality... of the window, keeping the footage and the output of each shot."""
        chosen = self.selected()
        try:
            new = self.window_.settings_for([j.args[0] for j in chosen], [j.output for j in chosen])
        except RuntimeError as e:
            self.window_.error(str(e))
            return
        self.poller.do(lambda q: [q.replace(j, args) for j, args in zip(chosen, new)] and None)

    def open_shot(self) -> None:
        if chosen := self.selected():
            self.window_.open_source(chosen[0].args[0])
            if chosen[0].status == jobs.DONE:
                self.window_.show_z_when_open(chosen[0].output)

    def show_log(self) -> None:
        if chosen := self.selected():
            def read(q, j=chosen[0]):
                path = q.log_path(j)
                text = path.read_text(errors="replace").rstrip() if path.exists() else tr("No messages yet")
                return f"\n[{j.name}]\n{text}"

            self.poller.do(read)

    # Folder of the queue

    def ask_queue(self) -> None:
        start = str(self.poller.queue.dir)
        if path := QFileDialog.getExistingDirectory(self, tr("Folder of the shared queue"), start):
            self.use(Path(path))

    def use(self, folder: Path | None) -> None:
        if self.proc:
            self.window_.error("The queue is running. Stop it first")
            return
        if folder and any(folder.iterdir()) and not any(
            (p / "job.json").exists() or p.name in ("paused",) for p in folder.iterdir()
        ):
            folder = folder / "zgen_queue"  # never among other files
        jobs.choose_folder(folder)
        self.poller.queue = jobs.Queue(folder or self.private())
        self.jobs = []
        self.refresh()
        self.poller.do(lambda q: tr("Queue folder: {folder}").format(folder=q.dir))

    # Running

    def toggle(self) -> None:
        self.stop() if self.proc else self.start()

    def start(self) -> None:
        chosen = [g for g, act in self.devices if act.isChecked()]
        if self.devices and not chosen:
            self.window_.error("Choose at least one GPU in Options")
            return
        proc = self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.stopper = system.Stopper()
        for name, value in {"ZGEN_PARENT": str(os.getpid()), **self.stopper.env}.items():
            env.insert(name, value)
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._output)
        proc.finished.connect(self._ended)
        args = [*RUN, "--queue", str(self.poller.queue.dir), "run"]
        proc.start(sys.executable, [*args, "--gpus", ",".join(chosen) or "all"])
        if self.paused:
            self.poller.do(lambda q: q.pause(False))
        self.refresh()

    def stop(self) -> None:
        """Only on this computer. The shot goes back to the queue and is resumed later."""
        if self.proc:
            self.start_btn.setEnabled(False)
            self.stopper.ask(self.proc.terminate)

    def _output(self) -> None:
        if self.proc:
            text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace").rstrip()
            if text:
                self.window_.log(text)

    def _ended(self, *_) -> None:
        self._output()
        if self.proc:
            self.proc.deleteLater()
        self.proc = None
        self.start_btn.setEnabled(True)
        self.refresh()
        self.poller.do(lambda q: None)  # read the queue again now

    def close_all(self) -> None:
        proc, self.proc = self.proc, None
        if proc:
            self.stopper.ask(proc.terminate)
            if not proc.waitForFinished(20_000):
                proc.kill()
                proc.waitForFinished(2000)
        self.poller.stopped = True
        self.poller.do(lambda q: None)
        self.poller.wait(5000)
