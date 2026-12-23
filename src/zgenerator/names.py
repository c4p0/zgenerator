# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""File names: patterns, sequences and default outputs. Standard library only, so it loads fast."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

VIDEO_EXT = {".mov", ".mp4", ".mkv", ".avi", ".mxf", ".webm", ".m4v", ".mpg", ".mpeg", ".ts"}
IMAGE_EXT = {".exr", ".dpx", ".cin", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".tga", ".bmp"}


@dataclass(frozen=True)
class Reference:
    """Measured distance from the camera to a point. y from the bottom, as in Nuke."""

    frame: int
    x: float
    y: float
    meters: float


def _from_windows(path: str) -> bool:
    return re.match(r"[A-Za-z]:[\\/]|\\\\", path) is not None


def is_absolute(path: str) -> bool:
    """In any system: the queue may be shared by computers with different ones."""
    return path.startswith("/") or _from_windows(path)


def swap_start(path: str, pairs: list[tuple[str, str]]) -> str:
    """Replaces the start of a path with the first (from, to) that fits. Between systems, also the bars."""
    for a, b in pairs:
        windows = _from_windows(a)
        start = a.rstrip("\\/" if windows else "/")
        head, rest = path[: len(start)], path[len(start) :]
        if windows:  # it does not tell capitals apart, and takes both bars
            start, head, rest = (t.replace("\\", "/") for t in (start, head, rest))
            start, head = start.lower(), head.lower()
        if head != start or not (rest == "" or rest.startswith("/")):
            continue
        if _from_windows(b):
            rest = rest.replace("/", "\\")
        return b.rstrip("\\/" if _from_windows(b) else "/") + rest if rest else b
    return path


def split_pattern(name: str) -> tuple[str, int, str] | None:
    """Splits 'shot.####.exr' or 'shot.%04d.exr' into (prefix, padding, suffix)."""
    # The last group: a folder or a shot name may also contain one, e.g. take#2.####.exr
    m = next(reversed(list(re.finditer(r"#+", name))), None)
    if m:
        return name[: m.start()], len(m.group()), name[m.end() :]
    m = re.search(r"%0?(\d*)d", name)
    if m:
        return name[: m.start()], int(m.group(1) or 1), name[m.end() :]
    return None


def default_output(source: Path) -> Path:
    stem = re.sub(r"[._-]?(#+|%0?\d*d|\d+)?$", "", source.stem) if (
        source.suffix.lower() in IMAGE_EXT
    ) else source.stem
    folder = source if source.is_dir() else source.parent
    return folder / "zgen" / f"{stem or folder.name}_z.####.exr"


def as_sequence(path: str) -> str:
    """shot.1001.exr -> shot.####.exr if there are more frames next to it."""
    p = Path(path)
    m = re.match(r"(.*?)(\d+)(\.[^.]+)\Z", p.name)
    if not m or p.suffix.lower() not in IMAGE_EXT:
        return path
    rx = re.compile(re.escape(m[1]) + r"\d+" + re.escape(m[3]) + r"\Z")
    if sum(1 for q in p.parent.iterdir() if rx.match(q.name)) < 2:
        return path
    return str(p.with_name(f"{m[1]}{'#' * len(m[2])}{m[3]}"))


def _is_result(path: str) -> bool:
    """An EXR written by zgen, in whatever folder it is."""
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(path)
    if inp is None:
        oiio.geterror()  # damaged: it will be reported when processing it
        return False
    mode = inp.spec().getattribute("zgen:mode")
    inp.close()
    return mode is not None


def discover(folder: Path) -> list[str]:
    """Videos and sequences of a folder and its subfolders. Skips hidden ones and zgen's results."""
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d != "zgen" and not d.startswith("."))
        groups: dict[tuple[str, str], list[str]] = {}
        for name in sorted(files):
            ext = os.path.splitext(name)[1].lower()
            if name.startswith("."):
                continue
            if ext in VIDEO_EXT:
                found.append(os.path.join(root, name))
            elif ext in IMAGE_EXT and (m := re.match(r"(.*?)(\d+)(\.[^.]+)\Z", name, re.S)):
                groups.setdefault((m[1], m[3]), []).append(m[2])
        for (prefix, suffix), numbers in groups.items():
            if len(numbers) > 1:  # a single image is a still, not a shot
                if suffix.lower() == ".exr" and _is_result(os.path.join(root, prefix + numbers[0] + suffix)):
                    continue
                found.append(os.path.join(root, f"{prefix}{'#' * len(numbers[0])}{suffix}"))
    return sorted(found)


def outputs_for(sources: list[str], folder: Path | None = None, base: Path | None = None) -> list[Path]:
    """One different output pattern per source. `folder`: all there, keeping subfolders of `base`."""
    outputs, used = [], set()
    for source in map(Path, sources):
        out = default_output(source)
        if folder:
            inside = source.parent.relative_to(base) if base else Path()
            out = folder / inside / out.name
        if out in used:  # a.mov and a.mp4
            out = out.with_name(out.name.replace("_z.", f"_{source.suffix[1:].lower()}_z."))
        stem, n = out.name, 2
        while out in used:
            out, n = out.with_name(stem.replace("_z.", f"_{n}_z.")), n + 1
        used.add(out)
        outputs.append(out)
    return outputs
