# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Lectura de video y secuencias de imágenes, y conversión de color para el modelo."""

from __future__ import annotations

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

VIDEO_EXT = {".mov", ".mp4", ".mkv", ".avi", ".mxf", ".webm", ".m4v", ".mpg", ".mpeg", ".ts"}
IMAGE_EXT = {".exr", ".dpx", ".cin", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".tga", ".bmp"}
LINEAR_EXT = {".exr"}
# Un paquete = un frame: se puede contar sin decodificar y saltar directo a cualquier frame.
INTRA_CODECS = {"prores", "dnxhd", "cfhd", "mjpeg", "jpeg2000", "v210", "rawvideo", "ffv1", "qtrle"}


class MediaError(RuntimeError):
    """Error de entrada con un mensaje pensado para el usuario."""


def split_pattern(name: str) -> tuple[str, int, str] | None:
    """Separa 'plano.####.exr' o 'plano.%04d.exr' en (prefijo, padding, sufijo)."""
    m = re.search(r"#+", name)
    if m:
        return name[: m.start()], len(m.group()), name[m.end() :]
    m = re.search(r"%0?(\d*)d", name)
    if m:
        return name[: m.start()], int(m.group(1) or 1), name[m.end() :]
    return None


def frame_path(pattern: Path, frame: int) -> Path:
    parts = split_pattern(pattern.name)
    if parts is None:
        raise MediaError(f"El patrón necesita #### o %04d: {pattern}")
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
                raise MediaError(f"Frame {n} duplicado: {found[n].name} y {p.name}")
            found[n] = p
    return found


@dataclass
class Clip:
    path: Path
    width: int
    height: int
    frames: list[int]
    fps: str = "24"
    files: list[Path] = field(default_factory=list)  # vacío si es video
    colorspace: str = "srgb"
    exposure: float = 0.0
    skip: int = 0  # frames iniciales de video a descartar
    seekable: bool = False
    warned: bool = False
    matrix: str = ""  # opción de scale para video sin matriz YUV declarada

    @property
    def is_video(self) -> bool:
        return not self.files

    def __len__(self) -> int:
        return len(self.frames)

    def fingerprint(self) -> list:
        """Identifica el contenido: si cambia un archivo, la cache deja de ser válida."""
        srcs = self.files or [self.path]
        stats = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in srcs]
        # Un mismo nombre puede significar otra cosa en otro config de OCIO.
        config = None if self.colorspace in ("srgb", "linear") else _ocio_config()
        return [stats, self.frames, self.skip, self.colorspace, self.exposure, config]

    def read(self, size: tuple[int, int] | None = None) -> Iterator[np.ndarray]:
        """Frames RGB sin convertir (uint16 o float32), en orden y con lectura anticipada.

        `size` (w, h) reduce el video dentro de ffmpeg; las secuencias la ignoran.
        """
        return prefetch(self._read_video(size) if self.is_video else self._read_files())

    def subset(self, indices: list[int]) -> Clip:
        """Clip para leer solo esos frames. En video, desde el primero hasta el último."""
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
        # Lectura forzada: si no, un archivo truncado devuelve píxeles negros sin avisar.
        if not buf.read(force=True) or buf.has_error:
            raise MediaError(f"No se pudo leer {path}: {buf.geterror() or 'archivo dañado'}")
        if path.suffix.lower() in (".jpg", ".jpeg"):
            # libjpeg rellena de gris lo que falta sin dar error: se busca la marca de fin.
            with open(path, "rb") as f:
                f.seek(max(0, path.stat().st_size - 65536))
                if b"\xff\xd9" not in f.read():
                    raise MediaError(f"No se pudo leer {path}: JPEG incompleto")
        spec = buf.spec()
        # La data window de un EXR puede diferir de la display window: se trabaja en la display.
        if buf.roi != buf.roi_full:
            buf = oiio.ImageBufAlgo.crop(buf, buf.roi_full)
        names = list(spec.channelnames)
        order = ("R", "G", "B") if {"R", "G", "B"} <= set(names) else None
        if order is None:
            order = (0, 1, 2) if len(names) >= 3 else (0, 0, 0)
        buf = oiio.ImageBufAlgo.channels(buf, order)
        img = buf.get_pixels(oiio.FLOAT)
        if img is None or buf.has_error:
            raise MediaError(f"No se pudo leer {path}: {buf.geterror()}")
        if img.shape[:2] != (self.height, self.width):
            raise MediaError(
                f"{path.name} mide {img.shape[1]}x{img.shape[0]} y el resto "
                f"{self.width}x{self.height}"
            )
        return img

    def _report(self, errors) -> None:
        """ffmpeg disimula lo que no puede decodificar: sin este aviso pasaría por bueno."""
        with errors:
            errors.seek(0)
            lines = errors.read().decode("utf-8", "replace").strip().splitlines()
        if lines and not self.warned:
            self.warned = True
            print(
                f"\nAviso: {self.path.name} tiene errores de decodificación; revisa el resultado. "
                f"ffmpeg: {lines[0][:200]}",
                file=sys.stderr,
            )

    def _read_video(self, scale: tuple[int, int] | None) -> Iterator[np.ndarray]:
        w, h = scale or (self.width, self.height)
        skip, cmd = self.skip, ["ffmpeg", "-v", "error", "-nostdin"]
        trim = ""
        if skip and self.seekable:
            num, _, den = self.fps.partition("/")
            # Medio frame antes: el redondeo del timestamp nunca cae en el frame siguiente.
            cmd += ["-ss", f"{(skip - 0.5) * float(den or 1) / float(num):.6f}"]
        elif skip:
            # Se decodifican igual, pero sin convertirlos ni pasarlos por el pipe.
            trim = f"trim=start_frame={skip},"
        flags = "area" if w < self.width else "bicubic"
        cmd += ["-i", str(self.path), "-map", "0:v:0", "-fps_mode", "passthrough"]
        cmd += ["-vf", f"{trim}scale={w}:{h}:flags={flags}{self.matrix}"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]
        size = w * h * 6
        # Sesión propia: Ctrl+C debe llegar a zgen, no cortar ffmpeg por su cuenta.
        errors = tempfile.TemporaryFile()
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=errors, bufsize=size, start_new_session=True
        )
        assert proc.stdout
        try:
            for frame in self.frames:
                img = np.empty((h, w, 3), "<u2")
                if proc.stdout.readinto(img.data.cast("B")) < size:
                    raise MediaError(f"El video terminó antes de lo esperado (frame {frame})")
                yield img
        finally:
            proc.kill()  # antes de cerrar el pipe, para que ffmpeg no avise de "Broken pipe"
            proc.stdout.close()
            proc.wait()
            self._report(errors)


def _in_order(load, items: list, ahead: int = 6) -> Iterator:
    """map() en paralelo que solo adelanta unos pocos elementos."""
    with ThreadPoolExecutor(4) as pool:
        pending = [pool.submit(load, x) for x in items[:ahead]]
        for i in range(len(items)):
            value = pending.pop(0).result()
            if i + ahead < len(items):
                pending.append(pool.submit(load, items[i + ahead]))
            yield value


@dataclass
class Matte:
    """Secuencia de mattes con la misma numeración que el clip."""

    files: list[Path]
    channel: str

    def read(self, indices: list[int]) -> Iterator[np.ndarray]:
        return _in_order(self._load, [self.files[i] for i in indices])

    def _load(self, path: Path) -> np.ndarray:
        buf = _open_matte(path)
        names = list(buf.spec().channelnames)
        if self.channel not in names:
            raise MediaError(f"{path.name} no tiene el canal '{self.channel}'")
        c = names.index(self.channel)
        if not buf.read(0, 0, c, c + 1, True, oiio.FLOAT):
            raise MediaError(f"No se pudo leer {path}: {buf.geterror() or 'archivo dañado'}")
        if buf.roi != buf.roi_full:
            buf = oiio.ImageBufAlgo.crop(buf, buf.roi_full)
        px = np.nan_to_num(buf.get_pixels(oiio.FLOAT)[..., 0], nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(px, 0, 1)

    def fingerprint(self) -> list:
        stats = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in self.files]
        return [stats, self.channel]


def _open_matte(path: Path) -> oiio.ImageBuf:
    buf = oiio.ImageBuf(str(path))
    if buf.has_error:
        raise MediaError(f"No se pudo leer {path}: {buf.geterror()}")
    return buf


def open_matte(source: str, clip: Clip, channel: str = "auto", offset: int = 0) -> Matte:
    """`offset`: frame del matte menos frame del clip."""
    found = {n - offset: p for n, p in _find_sequence(Path(source).expanduser()).items()}
    if not found:
        raise MediaError(f"No hay mattes que coincidan con {source}")
    missing = sorted(set(clip.frames) - set(found))
    if missing:
        have = f"{min(found)}-{max(found)}" if found else "ninguno"
        raise MediaError(
            f"El matte no tiene los frames {_format_ranges(missing)} (tiene {have}). "
            "Revisa --start-frame o --matte-offset."
        )
    files = [found[f] for f in clip.frames]
    roi = _open_matte(files[0]).roi_full
    if abs(roi.width / roi.height * clip.height / clip.width - 1) > 0.02:
        raise MediaError(
            f"El matte mide {roi.width}x{roi.height} y el plano {clip.width}x{clip.height}: "
            "la proporción no coincide"
        )
    if channel == "auto":
        names = _open_matte(files[0]).spec().channelnames
        channel = names[0] if len(names) == 1 else _matte_channel(files)
    return Matte(files, channel)


def _matte_channel(files: list[Path]) -> str:
    """Alpha si tiene contenido; si no, el primer canal que lo tenga."""
    varies: dict[str, bool] = {}
    for k in sorted({0, len(files) // 4, len(files) // 2, 3 * len(files) // 4, len(files) - 1}):
        buf = _open_matte(files[k])
        stats = oiio.ImageBufAlgo.computePixelStats(buf)
        for name, lo, hi in zip(buf.spec().channelnames, stats.min, stats.max):
            varies[name] = varies.get(name, False) or hi - lo > 0.5
    good = [n for n, ok in varies.items() if ok]
    if not good:
        raise MediaError("Ningún canal del matte tiene contenido. Indica --matte-channel")
    alpha = [n for n in good if n.lower() in ("a", "alpha") or n.lower().endswith((".a", ".alpha"))]
    return (alpha or good)[0]


def prefetch(source: Iterator, ahead: int = 4) -> Iterator:
    """Adelanta la lectura en un hilo, para solaparla con la GPU."""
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
        except BaseException as e:  # se relanza en el hilo principal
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
    """Lleva la imagen a sRGB [0,1] en GPU. Solo la ve el modelo; no se escribe en la salida."""

    LUT = 65
    BAND = {"cuda": 540, "cpu": 45}  # filas por banda

    def __init__(self, colorspace: str, exposure: float = 0.0, device: str = "cpu") -> None:
        self.kind, self.gain, self.device = "display", 2.0**exposure, device
        if colorspace == "srgb":
            if exposure:
                self.kind = "srgb"
            return
        # Se sondea el espacio con OCIO y se usa la forma más exacta que lo reproduzca:
        # matriz (lineales), curva 1D + matriz (log de cámara) o, si no, una LUT 3D.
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
        weight = 1 / (np.abs(want).max(1, keepdims=True) + 0.01)  # que las luces no dominen
        matrix = np.linalg.lstsq(linear * weight, want * weight, rcond=None)[0]
        if np.abs((linear @ matrix - want) * weight).max() < 2e-3:
            self.kind = "curve"
            self.curve = torch.from_numpy(curve.copy()).to(device)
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
        # Shoulder suave: las altas luces no se recortan a blanco plano.
        x = torch.where(x <= 0.8, x, 1 - 0.2 * torch.exp(-(x - 0.8) / 0.2))
        return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-9) ** (1 / 2.4) - 0.055)

    @torch.inference_mode()
    def __call__(self, img: np.ndarray) -> torch.Tensor:
        """HxWx3 uint16 o float -> 3xHxW float32 en el dispositivo."""
        band = self.BAND[self.device]
        if self.kind != "display" and len(img) > band:
            # Por bandas: mismo resultado con menos memoria y mejor uso de la cache.
            return torch.cat(
                [self._convert(img[a : a + band]) for a in range(0, len(img), band)], dim=1
            )
        return self._convert(img)

    def _convert(self, img: np.ndarray) -> torch.Tensor:
        if img.dtype == np.uint16:
            # Torch apenas opera con uint16: se sube como int16 y se recupera el signo.
            raw = torch.from_numpy(img.view(np.int16)).to(self.device)
            x = (raw.int() & 0xFFFF).float() / 65535.0
        else:
            x = torch.from_numpy(np.ascontiguousarray(img, np.float32)).to(self.device)
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=0.0)
        if self.kind == "matrix":
            x = self._tone(x @ self.matrix)
        elif self.kind == "srgb":
            x = x.clamp_min(0)
            x = self._tone(torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4))
        elif self.kind == "curve":
            pos = x.clamp(0, 1) * (len(self.curve) - 1)
            i = pos.long().clamp_max(len(self.curve) - 2)
            x = self._tone(torch.lerp(self.curve[i], self.curve[i + 1], pos - i) @ self.matrix)
        elif self.kind == "lut":
            grid = x.clamp(0, 1).mul(2).sub(1)[None, None]
            x = F.grid_sample(self.lut, grid, mode="bilinear", align_corners=True)
            return x[0, :, 0].clamp(0, 1)
        return x.clamp(0, 1).permute(2, 0, 1).contiguous()


def to_display(img: np.ndarray, colorspace: str, exposure: float = 0.0) -> np.ndarray:
    """Versión CPU, HxWx3 -> HxWx3."""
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


def _ocio_config() -> str:
    config = os.environ.get("OCIO") or "ocio://studio-config-latest"
    if not config.startswith("ocio://") and not Path(config).is_file():
        raise MediaError(f"No existe el config de OCIO indicado en $OCIO: {config}")
    return config


def _resolve_colorspace(requested: str, ext: str, spec: oiio.ImageSpec | None) -> str:
    if requested == "auto":
        if ext not in LINEAR_EXT:
            return "srgb"
        chroma = spec.getattribute("chromaticities") if spec else None
        # AP1: primario rojo en x=0.713
        if chroma and abs(chroma[0] - 0.713) < 0.002:
            return "ACEScg"
        return "linear"
    if requested in ("srgb", "linear"):
        return requested
    if requested.lower() == "acescg":
        return "ACEScg"
    names = oiio.ColorConfig(_ocio_config()).getColorSpaceNames()
    if requested not in names:
        raise MediaError(f"Colorspace desconocido: '{requested}'. Ver 'zgen --list-colorspaces'")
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
    if path.suffix.lower() in VIDEO_EXT:
        # Con un rango basta contar hasta su final.
        limit = frame_range[1] - start_frame + 1 if frame_range else None
        if limit is not None and limit < 1:
            raise MediaError(f"El video empieza en el frame {start_frame}. Revisa el rango")
        clip = _open_video(path, start_frame, limit)
        ext, spec = path.suffix.lower(), None
        if frame_range:
            keep = [f for f in clip.frames if frame_range[0] <= f <= frame_range[1]]
            if not keep:
                raise MediaError(f"El rango no toca los frames {clip.frames[0]}-{clip.frames[-1]}")
            clip.skip, clip.frames = keep[0] - clip.frames[0], keep
    else:
        found = _find_sequence(path)
        if frame_range:
            found = {n: p for n, p in found.items() if frame_range[0] <= n <= frame_range[1]}
        if not found:
            raise MediaError(f"No hay imágenes que coincidan con {source}")
        nums = sorted(found)
        first, last = frame_range or (nums[0], nums[-1])
        missing = sorted(set(range(first, last + 1)) - set(nums))
        if missing and not allow_missing:
            raise MediaError(
                f"Faltan {len(missing)} frames: {_format_ranges(missing)}. "
                "Usa --allow-missing para procesar los existentes."
            )
        files = [found[n] for n in nums]
        inp = oiio.ImageInput.open(str(files[0]))
        if inp is None:
            raise MediaError(f"No se pudo leer {files[0]}: {oiio.geterror()}")
        spec = inp.spec()
        inp.close()
        clip = Clip(path, spec.full_width, spec.full_height, nums, files=files)
        ext = files[0].suffix.lower()
    clip.colorspace = _resolve_colorspace(colorspace, ext, spec)
    clip.exposure = exposure
    return clip


def _find_sequence(path: Path) -> dict[int, Path]:
    if path.is_dir():
        groups: dict[tuple[str, str], int] = {}
        for p in path.iterdir():
            m = re.match(r"(.*?)(\d+)(\.[^.]+)\Z", p.name)
            if m and p.suffix.lower() in IMAGE_EXT:
                key = (m.group(1), m.group(3))
                groups[key] = groups.get(key, 0) + 1
        if len(groups) != 1:
            listing = ", ".join(f"{a}####{b} ({n})" for (a, b), n in sorted(groups.items()))
            raise MediaError(f"{path} debe tener una sola secuencia. Hay: {listing or 'ninguna'}")
        prefix, suffix = next(iter(groups))
        return _scan(path, prefix, suffix)
    parts = split_pattern(path.name)
    if parts:
        if not path.parent.is_dir():
            raise MediaError(f"No existe la carpeta {path.parent}")
        return _scan(path.parent, parts[0], parts[2])
    if not path.is_file():
        raise MediaError(f"No existe: {path}")
    if path.suffix.lower() not in IMAGE_EXT:
        raise MediaError(f"Formato no soportado: {path.suffix or path.name}")
    m = re.search(r"(\d+)\.[^.]+\Z", path.name)
    return {int(m.group(1)) if m else 1: path}


def _open_video(path: Path, start_frame: int, limit: int | None = None) -> Clip:
    if not path.is_file():
        raise MediaError(f"No existe: {path}")
    if missing := [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]:
        raise MediaError(f"Falta instalar: {', '.join(missing)}")
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json"]
    cmd += ["-show_entries", "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,color_space,nb_frames"]
    cmd += ["-show_entries", "stream_side_data=rotation", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    streams = json.loads(res.stdout or "{}").get("streams") if res.returncode == 0 else None
    if not streams:
        raise MediaError(f"ffprobe no encontró video en {path}: {res.stderr.strip()}")
    st = streams[0]
    w, h = st["width"], st["height"]
    rot = next((d["rotation"] for d in st.get("side_data_list", []) if "rotation" in d), 0)
    if abs(int(rot)) % 180 == 90:
        w, h = h, w  # ffmpeg aplica la rotación al decodificar
    fps = st["avg_frame_rate"]
    if fps.startswith("0/") or fps.endswith("/0"):
        fps = st["r_frame_rate"]
    if fps.startswith("0/") or fps.endswith("/0"):
        fps = "24"  # el contenedor no lo declara; solo afecta a la reproducción
    # Intra y fps constante: vale el contador del contenedor y se puede saltar a un frame.
    # En el resto puede no coincidir con lo decodificado, así que se cuenta de verdad.
    seekable = st["codec_name"] in INTRA_CODECS and fps == st["r_frame_rate"]
    declared = st.get("nb_frames", "")
    n = int(declared) if seekable and declared.isdecimal() else _count_frames(path, limit)
    if n == 0:
        raise MediaError(f"No se pudo decodificar ningún frame de {path}")
    # Sin matriz declarada swscale asume BT.601; en HD y superior lo normal es BT.709.
    unknown = st.get("color_space", "unknown") in ("unknown", "unspecified") and min(w, h) >= 720
    frames = list(range(start_frame, start_frame + n))
    matrix = ":in_color_matrix=bt709" if unknown else ""
    return Clip(path, w, h, frames, fps=fps, seekable=seekable, matrix=matrix)


def _count_frames(path: Path, limit: int | None = None) -> int:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0"]
    cmd += ["-frames:v", str(limit)] if limit else []
    cmd += ["-fps_mode", "passthrough", "-progress", "-", "-f", "null", "-"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    counts = re.findall(r"^frame=\s*(\d+)", out, flags=re.M)
    return int(counts[-1]) if counts else 0
