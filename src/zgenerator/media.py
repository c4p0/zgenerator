# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Reading of video and image sequences, and color conversion for the model."""

from __future__ import annotations

import functools
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import torch
import torch.nn.functional as F

from .names import IMAGE_EXT, VIDEO_EXT, split_pattern

LINEAR_EXT = {".exr"}
# One packet = one frame: can be counted without decoding, and any frame can be seeked directly.
INTRA_CODECS = {"prores", "dnxhd", "cfhd", "mjpeg", "jpeg2000", "v210", "rawvideo", "ffv1", "qtrle"}


@functools.lru_cache(1)
def _every_frame() -> tuple[str, str]:
    """ffmpeg option that neither drops nor repeats frames. Before 5.1 it had another name."""
    text = subprocess.run(["ffmpeg", "-hide_banner", "-h", "long"], capture_output=True, text=True).stdout
    return ("-fps_mode" if "-fps_mode" in text else "-vsync", "passthrough")


# Start of the paths on this computer and in the queue, when they differ. Set by `serve`.
ALIASES: list[tuple[str, str]] = []


class MediaError(RuntimeError):
    """Input error with a message meant for the user."""


def frame_path(pattern: Path, frame: int) -> Path:
    parts = split_pattern(pattern.name)
    if parts is None:
        raise MediaError(f"The pattern needs #### or %04d: {pattern}")
    prefix, pad, suffix = parts
    return pattern.with_name(f"{prefix}{frame:0{pad}d}{suffix}")


def _format_ranges(nums: list[int]) -> str:
    out: list[str] = []
    start = prev = nums[0]
    for n in [*nums[1:], None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        if n is not None:
            start = prev = n
    return ", ".join(out)


def _scan(folder: Path, prefix: str, suffix: str) -> dict[int, Path]:
    rx = re.compile(re.escape(prefix) + r"(\d+)" + re.escape(suffix) + r"\Z")
    found: dict[int, Path] = {}
    for p in sorted(folder.iterdir()):
        m = rx.match(p.name)
        if m:
            n = int(m.group(1))
            if n in found:
                raise MediaError(f"Duplicate frame {n}: {found[n].name} and {p.name}")
            found[n] = p
    return found


@dataclass
class Clip:
    path: Path
    width: int
    height: int
    frames: list[int]
    fps: str = "24"
    files: list[Path] = field(default_factory=list)  # empty for video
    colorspace: str = "srgb"
    exposure: float = 0.0
    skip: int = 0  # leading video frames to discard
    seekable: bool = False
    warned: bool = False
    matrix: str = ""  # scale option for video without a declared YUV matrix

    @property
    def is_video(self) -> bool:
        return not self.files

    def __len__(self) -> int:
        return len(self.frames)

    def fingerprint(self) -> list:
        """Identifies the content: if a file changes, the cache is no longer valid."""
        srcs = self.files or [self.path]
        stats = [_identity(p) for p in srcs]
        # The same name may mean something else in another OCIO config.
        config = None if self.colorspace in ("srgb", "linear") else _ocio_config()
        return [stats, self.frames, self.skip, self.colorspace, self.exposure, config]

    def read(self, size: tuple[int, int] | None = None) -> Iterator[np.ndarray]:
        """Unconverted RGB frames (uint16 or float32), in order and with read-ahead.

        `size` (w, h) downscales video inside ffmpeg; sequences ignore it.
        """
        return prefetch(self._read_video(size) if self.is_video else self._read_files())

    def subset(self, indices: list[int]) -> Clip:
        """Clip that reads only those frames. For video, from the first to the last."""
        if self.is_video:
            a, b = indices[0], indices[-1] + 1
            return replace(self, frames=self.frames[a:b], skip=self.skip + a)
        return replace(
            self, frames=[self.frames[i] for i in indices], files=[self.files[i] for i in indices]
        )

    def transform(self, device: str = "cpu") -> DisplayTransform:
        return DisplayTransform(self.colorspace, self.exposure, device)

    def _read_files(self) -> Iterator[np.ndarray]:
        return _in_order(self._load, self.files)

    def _load(self, path: Path) -> np.ndarray:
        buf = oiio.ImageBuf(str(path))
        # Forced read: otherwise a truncated file silently returns black pixels.
        if not buf.read(force=True) or buf.has_error:
            raise MediaError(f"Could not read {path}: {buf.geterror() or 'damaged file'}")
        if path.suffix.lower() in (".jpg", ".jpeg"):
            # libjpeg fills missing data with gray without failing: look for the end marker.
            with open(path, "rb") as f:
                f.seek(max(0, path.stat().st_size - 65536))
                if b"\xff\xd9" not in f.read():
                    raise MediaError(f"Could not read {path}: incomplete JPEG")
        spec = buf.spec()
        # An EXR's data window may differ from its display window: work in the display window.
        if buf.roi != buf.roi_full:
            buf = oiio.ImageBufAlgo.crop(buf, buf.roi_full)
        names = list(spec.channelnames)
        order = ("R", "G", "B") if {"R", "G", "B"} <= set(names) else None
        if order is None:
            order = (0, 1, 2) if len(names) >= 3 else (0, 0, 0)
        buf = oiio.ImageBufAlgo.channels(buf, order)
        img = buf.get_pixels(oiio.FLOAT)
        if img is None or buf.has_error:
            raise MediaError(f"Could not read {path}: {buf.geterror()}")
        if img.shape[:2] != (self.height, self.width):
            raise MediaError(
                f"{path.name} is {img.shape[1]}x{img.shape[0]} and the others are "
                f"{self.width}x{self.height}"
            )
        return img

    def _report(self, errors) -> None:
        """ffmpeg conceals what it cannot decode: without this warning it would pass as good."""
        with errors:
            errors.seek(0)
            lines = errors.read().decode("utf-8", "replace").strip().splitlines()
        if lines and not self.warned:
            self.warned = True
            print(
                f"\nWarning: {self.path.name} has decoding errors; check the result. "
                f"ffmpeg: {lines[0][:200]}",
                file=sys.stderr,
            )

    def _read_video(self, scale: tuple[int, int] | None) -> Iterator[np.ndarray]:
        w, h = scale or (self.width, self.height)
        skip, cmd = self.skip, ["ffmpeg", "-v", "error", "-nostdin"]
        trim = ""
        if skip and self.seekable:
            num, _, den = self.fps.partition("/")
            # A quarter of a frame earlier, so rounding never lands on the next one. Not half: MXF
            # timestamps are whole frames, and half would round to the previous one.
            cmd += ["-ss", f"{(skip - 0.25) * float(den or 1) / float(num):.6f}"]
        elif skip:
            # Still decoded, but not converted or sent through the pipe.
            trim = f"trim=start_frame={skip},"
        flags = "area" if w < self.width else "bicubic"
        cmd += ["-i", str(self.path), "-map", "0:v:0", *_every_frame()]
        cmd += ["-vf", f"{trim}scale={w}:{h}:flags={flags}{self.matrix}"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]
        size = w * h * 6
        # Own session: Ctrl+C must reach zgen, not kill ffmpeg on its own.
        errors = tempfile.TemporaryFile()
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=errors, bufsize=size, start_new_session=True
        )
        assert proc.stdout
        try:
            for frame in self.frames:
                img = np.empty((h, w, 3), "<u2")
                if proc.stdout.readinto(img.data.cast("B")) < size:
                    raise MediaError(f"The video ended earlier than expected (frame {frame})")
                yield img
        finally:
            proc.kill()  # before closing the pipe, so ffmpeg does not report "Broken pipe"
            proc.stdout.close()
            proc.wait()
            self._report(errors)


def _in_order(load, items: list, ahead: int = 6) -> Iterator:
    """Parallel map() that only runs a few items ahead."""
    with ThreadPoolExecutor(4) as pool:
        pending = [pool.submit(load, x) for x in items[:ahead]]
        for i in range(len(items)):
            value = pending.pop(0).result()
            if i + ahead < len(items):
                pending.append(pool.submit(load, items[i + ahead]))
            yield value


@dataclass
class Matte:
    """Matte sequence with the same numbering as the clip."""

    files: list[Path]
    channel: str

    def read(self, indices: list[int]) -> Iterator[np.ndarray]:
        return _in_order(self._load, [self.files[i] for i in indices])

    def _load(self, path: Path) -> np.ndarray:
        buf = _open_matte(path)
        names = list(buf.spec().channelnames)
        if self.channel not in names:
            raise MediaError(f"{path.name} has no channel '{self.channel}'")
        c = names.index(self.channel)
        if not buf.read(0, 0, c, c + 1, True, oiio.FLOAT):
            raise MediaError(f"Could not read {path}: {buf.geterror() or 'damaged file'}")
        if buf.roi != buf.roi_full:
            buf = oiio.ImageBufAlgo.crop(buf, buf.roi_full)
        px = np.nan_to_num(buf.get_pixels(oiio.FLOAT)[..., 0], nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(px, 0, 1)

    def fingerprint(self) -> list:
        stats = [_identity(p) for p in self.files]
        return [stats, self.channel]


def _open_matte(path: Path) -> oiio.ImageBuf:
    buf = oiio.ImageBuf(str(path))
    if buf.has_error:
        raise MediaError(f"Could not read {path}: {buf.geterror()}")
    return buf


def open_matte(source: str, clip: Clip, channel: str = "auto", offset: int = 0) -> Matte:
    """`offset`: matte frame minus clip frame."""
    found = {n - offset: p for n, p in _find_sequence(Path(source).expanduser()).items()}
    if not found:
        raise MediaError(f"No mattes match {source}")
    missing = sorted(set(clip.frames) - set(found))
    if missing:
        have = f"{min(found)}-{max(found)}" if found else "none"
        raise MediaError(
            f"The matte is missing frames {_format_ranges(missing)} (it has {have}). "
            "Check --start-frame or --matte-offset."
        )
    files = [found[f] for f in clip.frames]
    roi = _open_matte(files[0]).roi_full
    if abs(roi.width / roi.height * clip.height / clip.width - 1) > 0.02:
        raise MediaError(
            f"The matte is {roi.width}x{roi.height} and the plate {clip.width}x{clip.height}: "
            "the aspect ratio does not match"
        )
    if channel == "auto":
        names = _open_matte(files[0]).spec().channelnames
        channel = names[0] if len(names) == 1 else _matte_channel(files)
    return Matte(files, channel)


def _matte_channel(files: list[Path]) -> str:
    """Alpha if it has content; otherwise the first channel that does."""
    varies: dict[str, bool] = {}
    for k in sorted({0, len(files) // 4, len(files) // 2, 3 * len(files) // 4, len(files) - 1}):
        buf = _open_matte(files[k])
        stats = oiio.ImageBufAlgo.computePixelStats(buf)
        for name, lo, hi in zip(buf.spec().channelnames, stats.min, stats.max):
            varies[name] = varies.get(name, False) or hi - lo > 0.5
    good = [n for n, ok in varies.items() if ok]
    if not good:
        raise MediaError("No matte channel has any content. Set --matte-channel")
    alpha = [n for n in good if n.lower() in ("a", "alpha") or n.lower().endswith((".a", ".alpha"))]
    return (alpha or good)[0]


def prefetch(source: Iterator, ahead: int = 4) -> Iterator:
    """Reads ahead in a thread, to overlap it with the GPU."""
    items: queue.Queue = queue.Queue(ahead)
    stop, end = threading.Event(), object()

    def put(value) -> bool:
        while not stop.is_set():
            try:
                items.put(value, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def work() -> None:
        last: object = end
        try:
            for item in source:
                if not put(item):
                    break
        except BaseException as e:  # re-raised in the main thread
            last = e
        finally:
            source.close()
        put(last)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while (item := items.get()) is not end:
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        thread.join()


class DisplayTransform:
    """Converts the image to sRGB [0,1] on the GPU. Only the model sees it; it is not written to the output."""

    LUT = 65
    BAND = {"cuda": 540, "cpu": 45}  # rows per band

    def __init__(self, colorspace: str, exposure: float = 0.0, device: str = "cpu") -> None:
        self.kind, self.gain, self.device = "display", 2.0**exposure, device
        if colorspace == "srgb":
            if exposure:
                self.kind = "srgb"
            return
        # The space is probed with OCIO and the most exact form that reproduces it is used:
        # matrix (linear spaces), 1D curve + matrix (camera log) or, failing that, a 3D LUT.
        probe = np.concatenate([np.eye(3), np.eye(3) * 8, [[0.02, 0.3, 4.0]]]).astype(np.float32)
        out = _ocio_to_linear(probe, colorspace)
        matrix = out[:3]
        if np.allclose(probe @ matrix, out, rtol=1e-3, atol=1e-4):
            self.kind = "matrix"
            self.matrix = torch.from_numpy(matrix.copy()).to(device)
            return
        ramp = np.linspace(0, 1, 8192, dtype=np.float32)
        curve = _ocio_to_linear(np.repeat(ramp[:, None], 3, 1), colorspace)[:, 1]
        test = np.random.default_rng(0).random((4000, 3)).astype(np.float32)
        want = _ocio_to_linear(test, colorspace)
        linear = np.interp(test, ramp, curve)
        weight = 1 / (np.abs(want).max(1, keepdims=True) + 0.01)  # so highlights do not dominate
        matrix = np.linalg.lstsq(linear * weight, want * weight, rcond=None)[0]
        if np.abs((linear @ matrix - want) * weight).max() < 2e-3:
            self.kind = "curve"
            self.curve = torch.from_numpy(curve.copy()).to(device)
            # The curve already evaluated for each 16-bit value, for video.
            self.curve16 = self._curve(torch.arange(65536, device=device).float() / 65535.0)
            self.matrix = torch.from_numpy(matrix.astype(np.float32)).to(device)
            return
        self.kind = "lut"
        axis = np.linspace(0, 1, self.LUT, dtype=np.float32)
        b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
        grid = _ocio_to_linear(np.stack([r, g, b], -1).reshape(-1, 3), colorspace)
        lut = self._tone(torch.from_numpy(grid.copy()))
        self.lut = lut.reshape(1, self.LUT, self.LUT, self.LUT, 3).permute(0, 4, 1, 2, 3).to(device)

    def _tone(self, x: torch.Tensor) -> torch.Tensor:
        x = (x * self.gain).clamp_min(0)
        # Soft shoulder: highlights are not clipped to flat white.
        x = torch.where(x <= 0.8, x, 1 - 0.2 * torch.exp(-(x - 0.8) / 0.2))
        return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-9) ** (1 / 2.4) - 0.055)

    @torch.inference_mode()
    def __call__(self, img: np.ndarray) -> torch.Tensor:
        """HxWx3 uint16 or float -> 3xHxW float32 on the device."""
        band = self.BAND[self.device]
        if self.kind != "display" and len(img) > band:
            # In bands: same result with less memory and better cache use.
            return torch.cat(
                [self._convert(img[a : a + band]) for a in range(0, len(img), band)], dim=1
            )
        return self._convert(img)

    def _curve(self, x: torch.Tensor) -> torch.Tensor:
        pos = x.clamp(0, 1) * (len(self.curve) - 1)
        i = pos.long().clamp_max(len(self.curve) - 2)
        return torch.lerp(self.curve[i], self.curve[i + 1], pos - i)

    def _convert(self, img: np.ndarray) -> torch.Tensor:
        if img.dtype == np.uint16:
            # Torch barely supports uint16: upload as int16 and undo the sign.
            raw = torch.from_numpy(img.view(np.int16)).to(self.device)
            raw = raw.int() & 0xFFFF
            if self.kind == "curve":
                return self._finish(self._tone(self.curve16[raw] @ self.matrix))
            x = raw.float() / 65535.0
        else:
            x = torch.from_numpy(np.ascontiguousarray(img, np.float32)).to(self.device)
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=0.0)
        if self.kind == "matrix":
            x = self._tone(x @ self.matrix)
        elif self.kind == "srgb":
            x = x.clamp_min(0)
            x = self._tone(torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4))
        elif self.kind == "curve":
            x = self._tone(self._curve(x) @ self.matrix)
        elif self.kind == "lut":
            grid = x.clamp(0, 1).mul(2).sub(1)[None, None]
            x = F.grid_sample(self.lut, grid, mode="bilinear", align_corners=True)
            return x[0, :, 0].clamp(0, 1)
        return self._finish(x)

    @staticmethod
    def _finish(x: torch.Tensor) -> torch.Tensor:
        return x.clamp(0, 1).permute(2, 0, 1).contiguous()


def to_display(img: np.ndarray, colorspace: str, exposure: float = 0.0) -> np.ndarray:
    """CPU version, HxWx3 -> HxWx3."""
    return DisplayTransform(colorspace, exposure)(img).permute(1, 2, 0).numpy()


def _ocio_to_linear(rgb: np.ndarray, colorspace: str) -> np.ndarray:
    if colorspace == "linear":
        return rgb
    src = oiio.ImageBuf(np.ascontiguousarray(rgb[None], np.float32))
    dst = oiio.ImageBufAlgo.colorconvert(
        src, colorspace, "lin_rec709_scene", True, "", "", _ocio_config()
    )
    if dst.has_error:
        raise MediaError(f"Colorspace '{colorspace}': {dst.geterror()}")
    return dst.get_pixels(oiio.FLOAT)[0]


def _identity(path: Path) -> tuple[str, int, int]:
    """The same on every computer that shares the disks, so that any of them can resume a shot.

    Links are not resolved: they may lead to a different folder on each one. Dates in microseconds:
    network disks do not keep the nanoseconds.
    """
    name, info = os.path.abspath(path), path.stat()
    for here, there in ALIASES:
        if name.startswith(here.rstrip("/") + "/"):
            name = there.rstrip("/") + name[len(here.rstrip("/")) :]
            break
    return name, info.st_size, info.st_mtime_ns // 1000


def _ocio_config() -> str:
    config = os.environ.get("OCIO") or "ocio://studio-config-latest"
    if not config.startswith("ocio://") and not Path(config).is_file():
        raise MediaError(f"The OCIO config set in $OCIO does not exist: {config}")
    return config


def _resolve_colorspace(requested: str, ext: str, spec: oiio.ImageSpec | None) -> str:
    if requested == "auto":
        if ext not in LINEAR_EXT:
            return "srgb"
        chroma = spec.getattribute("chromaticities") if spec else None
        # AP1: red primary at x=0.713
        if chroma and abs(chroma[0] - 0.713) < 0.002:
            return "ACEScg"
        return "linear"
    if requested.lower() in ("srgb", "linear"):
        return requested.lower()
    if requested.lower() == "acescg":
        return "ACEScg"
    names = oiio.ColorConfig(_ocio_config()).getColorSpaceNames()
    if requested not in names:
        raise MediaError(f"Unknown colorspace: '{requested}'. See 'zgen --list-colorspaces'")
    return requested


def open_clip(
    source: str,
    colorspace: str = "auto",
    exposure: float = 0.0,
    frame_range: tuple[int, int] | None = None,
    start_frame: int = 1,
    allow_missing: bool = False,
) -> Clip:
    path = Path(source).expanduser()
    _check_name(path)
    if path.suffix.lower() in VIDEO_EXT:
        # With a range, counting up to its end is enough.
        limit = frame_range[1] - start_frame + 1 if frame_range else None
        if limit is not None and limit < 1:
            raise MediaError(f"The video starts at frame {start_frame}. Check the range")
        clip = _open_video(path, start_frame, limit)
        ext, spec = path.suffix.lower(), None
        if frame_range:
            keep = [f for f in clip.frames if frame_range[0] <= f <= frame_range[1]]
            if not keep:
                raise MediaError(f"The range does not overlap frames {clip.frames[0]}-{clip.frames[-1]}")
            clip.skip, clip.frames = keep[0] - clip.frames[0], keep
    else:
        found = _find_sequence(path)
        if frame_range:
            found = {n: p for n, p in found.items() if frame_range[0] <= n <= frame_range[1]}
        if not found:
            raise MediaError(f"No images match {source}")
        nums = sorted(found)
        first, last = frame_range or (nums[0], nums[-1])
        missing = sorted(set(range(first, last + 1)) - set(nums))
        if missing and not allow_missing:
            raise MediaError(
                f"Missing {len(missing)} frames: {_format_ranges(missing)}. "
                "Use --allow-missing to process the existing ones."
            )
        files = [found[n] for n in nums]
        inp = oiio.ImageInput.open(str(files[0]))
        if inp is None:
            raise MediaError(f"Could not read {files[0]}: {oiio.geterror()}")
        spec = inp.spec()
        inp.close()
        clip = Clip(path, spec.full_width, spec.full_height, nums, files=files)
        ext = files[0].suffix.lower()
    clip.colorspace = _resolve_colorspace(colorspace, ext, spec)
    clip.exposure = exposure
    return clip


def _check_name(path: Path) -> None:
    try:
        str(path).encode()
    except UnicodeEncodeError as e:  # OpenImageIO only takes UTF-8
        name = os.fsencode(path).decode("utf-8", "replace")
        raise MediaError(f"The path is not valid UTF-8, rename it: {name}") from e


def _find_sequence(path: Path) -> dict[int, Path]:
    _check_name(path)
    if path.is_dir():
        groups: dict[tuple[str, str], int] = {}
        for p in path.iterdir():
            m = re.match(r"(.*?)(\d+)(\.[^.]+)\Z", p.name)
            # Hidden ones do not count: macOS leaves a "._" file for each image on shared disks.
            if m and p.suffix.lower() in IMAGE_EXT and not p.name.startswith("."):
                key = (m.group(1), m.group(3))
                groups[key] = groups.get(key, 0) + 1
        if len(groups) != 1:
            listing = ", ".join(f"{a}####{b} ({n})" for (a, b), n in sorted(groups.items()))
            raise MediaError(f"{path} must contain a single sequence. Found: {listing or 'none'}")
        prefix, suffix = next(iter(groups))
        return _scan(path, prefix, suffix)
    parts = split_pattern(path.name)
    if parts:
        if not path.parent.is_dir():
            raise MediaError(f"Folder does not exist: {path.parent}")
        return _scan(path.parent, parts[0], parts[2])
    if not path.is_file():
        raise MediaError(f"Does not exist: {path}")
    if path.suffix.lower() not in IMAGE_EXT:
        raise MediaError(f"Unsupported format: {path.suffix or path.name}")
    m = re.search(r"(\d+)\.[^.]+\Z", path.name)
    return {int(m.group(1)) if m else 1: path}


def _open_video(path: Path, start_frame: int, limit: int | None = None) -> Clip:
    if not path.is_file():
        raise MediaError(f"Does not exist: {path}")
    if missing := [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]:
        raise MediaError(f"Not installed: {', '.join(missing)}")
    # All the fields: ffprobe 4 does not know the name of the section that holds the rotation.
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json", "-show_streams", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    streams = json.loads(res.stdout or "{}").get("streams") if res.returncode == 0 else None
    if not streams:
        raise MediaError(f"ffprobe found no video in {path}: {res.stderr.strip()}")
    st = streams[0]
    w, h = st["width"], st["height"]
    rot = next((d["rotation"] for d in st.get("side_data_list", []) if "rotation" in d), 0)
    if abs(int(rot)) % 180 == 90:
        w, h = h, w  # ffmpeg applies the rotation when decoding
    fps = st["avg_frame_rate"]
    if fps.startswith("0/") or fps.endswith("/0"):
        fps = st["r_frame_rate"]
    if fps.startswith("0/") or fps.endswith("/0"):
        fps = "24"  # not declared by the container; only affects playback
    # Intra and constant fps: the container's counter is valid and frames can be seeked.
    # Otherwise it may not match what is decoded, so frames are really counted.
    seekable = st["codec_name"] in INTRA_CODECS and fps == st["r_frame_rate"]
    # AVI: with audio, both its counter and its timestamps are one frame off.
    seekable = seekable and path.suffix.lower() != ".avi"
    declared = st.get("nb_frames", "")
    counted = seekable and declared.isdecimal()
    if counted:
        # A clip trimmed without re-encoding stores more frames than it shows.
        num, _, den = fps.partition("/")
        shown = float(st.get("duration") or 0) * float(num) / float(den or 1)
        counted = seekable = abs(int(declared) - shown) < 0.05
    n = int(declared) if counted else _count_frames(path, limit)
    if n == 0:
        raise MediaError(f"Could not decode any frame of {path}")
    # Without a declared matrix swscale assumes BT.601; for HD and above BT.709 is the norm.
    unknown = st.get("color_space", "unknown") in ("unknown", "unspecified") and min(w, h) >= 720
    frames = list(range(start_frame, start_frame + n))
    matrix = ":in_color_matrix=bt709" if unknown else ""
    return Clip(path, w, h, frames, fps=fps, seekable=seekable, matrix=matrix)


def _count_frames(path: Path, limit: int | None = None) -> int:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0"]
    cmd += ["-frames:v", str(limit)] if limit else []
    cmd += [*_every_frame(), "-progress", "-", "-f", "null", "-"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    counts = re.findall(r"^frame=\s*(\d+)", out, flags=re.M)
    return int(counts[-1]) if counts else 0
