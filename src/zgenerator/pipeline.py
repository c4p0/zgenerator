# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Orquesta: ingesta → disparidad por plano → escala métrica → refinado y escritura EXR."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import __version__, models, refine, shots
from .media import VIDEO_EXT, Clip, Matte, MediaError, frame_path, prefetch, split_pattern

KEY_ATTR = "zgen:key"
LOSSY = ("dwa", "b44", "pxr24")


@dataclass(frozen=True)
class Reference:
    """Distancia medida desde la cámara a un punto. y desde abajo, como en Nuke."""

    frame: int
    x: float
    y: float
    meters: float


@dataclass
class Settings:
    output: Path
    mode: str = "relative"  # relative | inverse | metric
    invert: bool = False
    focal_ratio: float | None = None  # focal en px / ancho de imagen en px
    refs: tuple[Reference, ...] = ()
    max_distance: float = 1000.0
    matte: Matte | None = None
    cuts: str = "auto"  # auto | none | "1050,1100"
    refine: bool = True
    with_rgb: bool = False
    preview: Path | None = None
    overwrite: bool = False
    keep_cache: bool = False
    short_side: int = 518
    device: str = "cuda"


class Cache:
    """Resultados intermedios en disco. Permite reanudar y mantiene acotada la RAM."""

    def __init__(self, root: Path, key: str, n: int, h: int, w: int) -> None:
        self.dir = root / key
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = open(self.dir / "lock", "w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self.lock.close()
            raise MediaError("Otro zgen ya está procesando este material en esa salida") from e
        self.state_file = self.dir / "state.json"
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        try:
            self.rgb = self._open("rgb.npy", np.uint8, (n, h, w, 3))
            self.disp = self._open("disp.npy", np.float32, (n, h, w))
        except OSError as e:
            if not self.state:  # recién creada: no se deja ocupando el disco
                self.rgb = self.disp = None
                self.remove()
            self.close()
            need = n * h * w * 7 / 1e9
            raise MediaError(f"No se pudo crear la cache ({need:.1f} GB) en {root}: {e}") from e

    def _open(self, name: str, dtype, shape):
        path = self.dir / name
        if path.exists() and self.state:
            return np.lib.format.open_memmap(path, mode="r+")
        array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        # Reserva real: si no cabe falla aquí, y no con un SIGBUS a mitad del proceso.
        with open(path, "r+b") as f:
            os.posix_fallocate(f.fileno(), 0, path.stat().st_size)
        return array

    def save(self, **values) -> None:
        self.rgb.flush()
        self.disp.flush()
        self.state.update(values)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.state_file)

    def close(self) -> None:
        self.lock.close()

    def remove(self) -> None:
        del self.rgb, self.disp
        for name in ("rgb.npy", "disp.npy", "state.json", "lock"):
            (self.dir / name).unlink(missing_ok=True)
        for d in (self.dir, self.dir.parent):
            try:
                d.rmdir()
            except OSError:
                pass  # contiene algo más: no es nuestro, se deja


def _hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def _read_key(path: Path) -> str | None:
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        oiio.geterror()
        return None
    try:
        return inp.spec().getattribute(KEY_ATTR)
    finally:
        inp.close()


def _write_exr(path: Path, z: np.ndarray, attrs: dict, rgb: np.ndarray | None = None) -> None:
    h, w = z.shape
    pixels = z[..., None]
    if rgb is None:
        spec = oiio.ImageSpec(w, h, 1, oiio.FLOAT)
        spec.channelnames = ("Z",)
        spec.z_channel = 0
    else:
        if rgb.dtype == np.uint16:
            rgb = rgb.astype(np.float32) / 65535.0
        pixels = np.concatenate([rgb, pixels], axis=2)
        spec = oiio.ImageSpec(w, h, 4, oiio.FLOAT)
        spec.channelnames = ("R", "G", "B", "Z")
        spec.channelformats = tuple(
            oiio.TypeDesc(t) for t in (oiio.HALF, oiio.HALF, oiio.HALF, oiio.FLOAT)
        )
        spec.alpha_channel, spec.z_channel = -1, 3
    spec.attribute("compression", "zip")
    _save(path, spec, pixels, attrs)


def _save(path: Path, spec: oiio.ImageSpec, pixels: np.ndarray, attrs: dict) -> None:
    for name, value in attrs.items():
        spec.attribute(name, value)
    tmp = path.with_name(f".{path.stem}.tmp.exr")
    out = oiio.ImageOutput.create(str(tmp))
    ok = out is not None and out.open(str(tmp), spec)
    ok = ok and out.write_image(pixels)
    ok = ok and out.close()
    if not ok:
        err = out.geterror() if out else oiio.geterror()
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"No se pudo escribir {path}: {err}")
    os.replace(tmp, path)  # atómico: nunca queda un EXR a medias con el nombre final


def _write_combined(path: Path, z: np.ndarray, attrs: dict, source: Path) -> None:
    """Copia el EXR original con todos sus canales y metadatos, y le añade Z."""
    inp = oiio.ImageInput.open(str(source))
    if inp is None:
        raise MediaError(f"No se pudo leer {source}: {oiio.geterror()}")
    spec = inp.spec()
    pixels = inp.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)
    inp.close()
    if pixels is None:
        raise MediaError(f"No se pudo leer {source}: {inp.geterror()}")
    # Z se calcula en la display window; el EXR guarda la data window, que puede ser menor o
    # tener overscan. Fuera de la imagen se repite el borde.
    ys = np.clip(np.arange(spec.height) + spec.y - spec.full_y, 0, z.shape[0] - 1)
    xs = np.clip(np.arange(spec.width) + spec.x - spec.full_x, 0, z.shape[1] - 1)
    pixels = np.concatenate([pixels, z[np.ix_(ys, xs)][..., None]], axis=2)

    formats = list(spec.channelformats) or [spec.format] * spec.nchannels
    out = spec.copy()
    out.nchannels += 1
    out.channelnames = (*spec.channelnames, "Z")
    out.channelformats = (*formats, oiio.TypeDesc(oiio.FLOAT))
    out.z_channel = spec.nchannels
    out.tile_width = out.tile_height = out.tile_depth = 0
    if str(spec.getattribute("compression") or "").startswith(LOSSY):
        out.attribute("compression", "zip")  # recomprimir con pérdida degradaría el original
    _save(path, out, pixels, attrs)


def _check_combinable(files: list[Path]) -> None:
    for path in {files[0], files[-1]}:
        inp = oiio.ImageInput.open(str(path))
        if inp is None:
            raise MediaError(f"No se pudo leer {path}: {oiio.geterror()}")
        spec = inp.spec()
        formats = [str(f) for f in spec.channelformats] or [str(spec.format)]
        problem = None
        if spec.deep:
            problem = "es deep"
        elif inp.seek_subimage(1, 0):
            problem = "es multipart"
        elif "Z" in spec.channelnames:
            problem = "ya tiene un canal Z"
        elif any(f not in ("half", "float") for f in formats):
            problem = "tiene canales enteros"
        inp.close()
        if problem:
            raise MediaError(f"--with-rgb: {path.name} {problem}. Genera el Z por separado")


def _parse_cuts(value: str, clip: Clip, rgb) -> list[int]:
    if value == "none":
        return []
    if value == "auto":
        return shots.find_cuts(rgb)
    index = {f: i for i, f in enumerate(clip.frames)}
    try:
        cuts = sorted({index[int(v)] for v in value.split(",")})
    except (ValueError, KeyError) as e:
        raise MediaError(f"--cuts espera frames del clip separados por comas: {e}") from e
    return [c for c in cuts if c > 0]


def run(clip: Clip, cfg: Settings, log=print) -> None:
    if cfg.output.suffix.lower() != ".exr" or split_pattern(cfg.output.name) is None:
        raise MediaError("La salida debe ser un patrón EXR, p. ej. out/plano.####.exr")
    if cfg.mode != "relative" and not cfg.focal_ratio and not cfg.refs:
        raise MediaError(
            f"--mode {cfg.mode} necesita la focal (--focal-mm con --sensor-mm, --hfov o "
            "--focal-px) o una distancia medida (--ref-distance)"
        )
    if cfg.mode == "relative" and cfg.refs:
        raise MediaError("--ref-distance solo aplica a --mode metric o inverse")
    from_exr = cfg.with_rgb and not clip.is_video and clip.files[0].suffix.lower() == ".exr"
    if from_exr:
        _check_combinable(clip.files)
    elif cfg.with_rgb:
        log("RGB se guarda con los valores del original, sin convertir: asigna su colorspace al leer")
    if cfg.matte and not cfg.refine:
        raise MediaError("--matte no es compatible con --no-refine")
    for ref in cfg.refs:
        if ref.frame not in clip.frames:
            raise MediaError(f"--ref-distance: el frame {ref.frame} no está en el rango procesado")
        if not (0 <= ref.x < clip.width and 0 <= ref.y < clip.height):
            raise MediaError(f"--ref-distance: ({ref.x:g}, {ref.y:g}) está fuera de la imagen")
    if cfg.mode != "relative" and cfg.invert:
        raise MediaError("--invert solo aplica a --mode relative")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise MediaError("No hay GPU CUDA disponible. Usa --device cpu (mucho más lento)")

    outputs = [frame_path(cfg.output, f) for f in clip.frames]
    inputs = {p.resolve() for p in clip.files or [clip.path]}
    if cfg.matte:
        inputs |= {p.resolve() for p in cfg.matte.files}
    if inputs & {p.resolve() for p in outputs}:
        raise MediaError("La salida sobrescribiría el material de entrada")
    if cfg.preview:
        if cfg.preview.suffix.lower() not in VIDEO_EXT:
            raise MediaError("--preview debe ser un video, p. ej. out/plano.mp4")
        if cfg.preview.resolve() in inputs:
            raise MediaError("--preview sobrescribiría el material de entrada")

    w, h = models.model_size(clip.width, clip.height, cfg.short_side)
    source_key = _hash(clip.fingerprint(), w, h, models.VDA_REV, __version__)
    out_key = _hash(
        source_key, cfg.mode, cfg.invert, cfg.focal_ratio, cfg.max_distance, cfg.cuts, cfg.refine,
        [str(r) for r in cfg.refs], cfg.matte.fingerprint() if cfg.matte else None,
        cfg.with_rgb,
    )
    todo = []
    for i, p in enumerate(outputs):
        if p.exists() and not cfg.overwrite:
            if _read_key(p) == out_key:
                continue
            raise MediaError(f"{p} ya existe y es de otro proceso. Usa --overwrite o cambia -o")
        todo.append(i)
    if not todo and (cfg.preview is None or cfg.preview.exists()):
        log("Nada que hacer: todos los frames ya están escritos.")
        return
    if len(todo) < len(clip):
        log(f"Reanudando: quedan {len(todo)} de {len(clip)} frames.")

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    cache = Cache(cfg.output.parent / ".zgen_cache", source_key, len(clip), h, w)

    try:
        _process(clip, cfg, cache, outputs, todo, out_key, log)
        if not cfg.keep_cache:
            cache.remove()
    finally:
        cache.close()


def _process(clip: Clip, cfg: Settings, cache: Cache, outputs, todo, out_key: str, log) -> None:
    n, h, w = cache.disp.shape
    if not cache.state.get("ingested"):
        to_display = clip.transform(cfg.device)
        for i, img in enumerate(tqdm(clip.read((w, h)), total=n, desc="Leyendo", unit="f")):
            small = _resize(to_display(img), h, w)
            small = (small.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0)
            cache.rgb[i] = small.cpu().numpy()
        cache.save(ingested=True)

    ranges = shots.to_shots(_parse_cuts(cfg.cuts, clip, cache.rgb), len(clip))
    if len(ranges) > 1:
        starts = ", ".join(str(clip.frames[a]) for a, _ in ranges[1:])
        log(f"{len(ranges)} planos; cortes en: {starts}. La escala es independiente por plano.")

    _infer(cache, ranges, cfg)
    maps = _output_maps(clip, cache, ranges, cfg, w, log)
    _render(clip, cache, ranges, maps, outputs, todo, out_key, cfg)
    if cfg.preview:
        _preview(clip, cache, ranges, cfg.preview)
        log(f"Preview: {cfg.preview}")


def _resize(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if x.shape[1:] == (h, w):
        return x
    # Bilineal con antialias: equivale a un filtro de área al reducir, y sirve para ampliar.
    return F.interpolate(x[None], size=(h, w), mode="bilinear", antialias=True)[0]


def _infer(cache: Cache, ranges, cfg: Settings) -> None:
    done = {tuple(r) for r in cache.state.get("shots", [])}
    pending = [r for r in ranges if r not in done]
    if not pending:
        return
    # Los rangos que se solapan con otros anteriores (otro --cuts) dejan de ser válidos.
    done = {d for d in done if d in ranges}
    cache.save(shots=sorted(done))
    net = models.load_vda(cfg.device)
    with tqdm(total=sum(b - a for a, b in pending), desc="Depth", unit="f") as bar:
        for a, b in pending:
            get = lambda i, a=a: cache.rgb[a + i]  # noqa: E731
            for i, d in models.infer_disparity(net, get, b - a, cfg.device):
                cache.disp[a + i] = d
                bar.update()
            done.add((a, b))
            cache.save(shots=sorted(done))
    del net
    if cfg.device == "cuda":
        torch.cuda.empty_cache()


def _output_maps(clip: Clip, cache: Cache, ranges, cfg: Settings, w: int, log) -> list[dict]:
    """Por plano: cómo pasar de disparidad a valor de salida. Nunca por frame."""
    if cfg.mode == "relative":
        maps = []
        for a, b in ranges:
            lo = min(float(cache.disp[i].min()) for i in range(a, b))
            hi = max(float(cache.disp[i].max()) for i in range(a, b))
            maps.append({"lo": lo, "hi": hi})
        return maps
    refs = [[r for r in cfg.refs if r.frame in clip.frames[a:b]] for a, b in ranges]
    if cfg.refs and not cfg.focal_ratio and not all(refs):
        raise MediaError(
            f"Sin focal, cada plano necesita su --ref-distance y hay {len(ranges)} planos"
        )
    # La focal solo multiplica la escala: con una distancia medida, su valor da igual.
    focal = cfg.focal_ratio or 1.0
    net = models.load_metric(cfg.device)
    maps = []
    for a, b in tqdm(ranges, desc="Escala métrica", unit="plano"):
        idx = np.unique(np.linspace(a, b - 1, min(16, b - a)).round().astype(int))
        disp, zs, skies = [], [], []
        for i in idx:
            z, sky = models.infer_metric(net, cache.rgb[i], focal * w, cfg.device)
            disp.append(torch.from_numpy(np.array(cache.disp[i])).to(cfg.device))
            zs.append(z)
            skies.append(sky)
        try:
            scale, shift, err = models.fit_metric(disp, zs, skies)
        except RuntimeError as e:
            raise MediaError(f"Plano en índice {a}: {e}") from e
        log(f"Plano {len(maps) + 1}: desacuerdo mediano entre modelos {err:.1%}")
        shot_refs = refs[len(maps)]
        if shot_refs:
            k = _reference_factor(clip, cache, cfg, shot_refs, scale, shift, len(maps) + 1, log)
            scale, shift = scale / k, shift / k
        elif cfg.refs:
            log(f"Plano {len(maps) + 1}: sin distancia de referencia, escala sin corregir")
        maps.append({"scale": scale, "shift": shift})
    del net
    if cfg.device == "cuda":
        torch.cuda.empty_cache()
    return maps


def _reference_factor(clip, cache, cfg, refs, scale, shift, shot, log) -> float:
    """Factor que lleva el Z estimado a las distancias medidas (media geométrica)."""
    _, h, w = cache.disp.shape
    factors = []
    for r in refs:
        x = int(r.x * w / clip.width)
        y = int((clip.height - 1 - r.y) * h / clip.height)
        patch = cache.disp[clip.frames.index(r.frame)][max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
        inv = float(np.median(patch)) * scale + shift
        if inv <= 1e-6:
            raise MediaError(f"--ref-distance: el punto ({r.x:g}, {r.y:g}) cae en cielo o infinito")
        z = r.meters
        if cfg.focal_ratio:
            # La cinta mide en línea recta; Z es la distancia a lo largo del eje de cámara.
            dx = (r.x + 0.5) / clip.width - 0.5
            dy = ((r.y + 0.5) - clip.height / 2) / clip.width
            z /= float(np.sqrt(1 + (dx * dx + dy * dy) / cfg.focal_ratio**2))
        factors.append(z * inv)
    k = float(np.exp(np.mean(np.log(factors))))
    if cfg.focal_ratio:
        log(f"Plano {shot}: escala corregida x{k:.3f} con {len(refs)} distancia(s) medida(s)")
    if len(refs) > 1:
        worst = max(abs(k / f - 1) for f in factors)
        log(f"Plano {shot}: las distancias medidas concuerdan con un error máximo de {worst:.1%}")
    return k


def _apply(disp: torch.Tensor, m: dict, cfg: Settings) -> torch.Tensor:
    if cfg.mode == "relative":
        v = ((disp - m["lo"]) / max(m["hi"] - m["lo"], 1e-6)).clamp(0, 1)
        return 1 - v if cfg.invert else v
    inv = (disp * m["scale"] + m["shift"]).clamp_min(1.0 / cfg.max_distance)
    return inv if cfg.mode == "inverse" else 1.0 / inv


_CONVENTION = {
    "relative": "disparidad 0-1 por plano, 1=cerca",
    "inverse": "1/Z en 1/metros, mayor=cerca",
    "metric": "Z en metros",
}


def _render(clip: Clip, cache, ranges, maps, outputs, todo, key, cfg: Settings) -> None:
    if not todo:
        return
    shot_of = [s for s, (a, b) in enumerate(ranges) for _ in range(a, b)]
    from_exr = cfg.with_rgb and not clip.is_video and clip.files[0].suffix.lower() == ".exr"
    # Sin refinado ni RGB no hace falta volver a leer el material.
    need = cfg.refine or (cfg.with_rgb and not from_exr)
    to_display = clip.transform(cfg.device) if cfg.refine else None
    gains = [refine.guide_gain(cache.rgb[a:b]) for a, b in ranges] if cfg.refine else []

    def load():
        """(índice, original, guía) de cada frame pendiente."""
        if not need:
            yield from ((i, None, None) for i in todo)
            return
        part, wanted = clip.subset(todo), set(todo)
        indices = range(todo[0], todo[-1] + 1) if clip.is_video else todo
        source = part.read()
        try:
            for i, img in zip(indices, source):
                if i in wanted:
                    guide = to_display(img) * gains[shot_of[i]] if to_display else None
                    yield i, img, guide
        finally:
            source.close()

    # La subida a GPU y el color van en otro hilo: se solapan con el refinado.
    frames = prefetch(load(), ahead=2)
    mattes = prefetch(cfg.matte.read(todo)) if cfg.matte else None
    writes = []
    with ThreadPoolExecutor(8) as pool, tqdm(total=len(todo), desc="Escribiendo", unit="f") as bar:
        for i, img, guide in frames:
            disp = torch.from_numpy(np.array(cache.disp[i])).to(cfg.device)
            size = (clip.height, clip.width)
            if mattes:
                matte = torch.from_numpy(next(mattes)).to(cfg.device)
                if matte.shape != size:
                    matte = _resize(matte[None], *size)[0].clamp(0, 1)
                full = refine.upscale_matted(disp, guide, matte, size)
            else:
                full = refine.upscale(disp, guide, size)
            m = maps[shot_of[i]]
            z = _apply(full, m, cfg)
            if not torch.isfinite(z).all():
                raise RuntimeError(f"Valores no finitos en el frame {clip.frames[i]}")
            z = z.cpu().numpy()
            attrs = {
                KEY_ATTR: key,
                "zgen:version": __version__,
                "zgen:mode": cfg.mode,
                "zgen:convention": "disparidad 0-1 por plano, 0=cerca"
                if cfg.invert
                else _CONVENTION[cfg.mode],
                "zgen:model": models.VDA_REPO
                + ("" if cfg.mode == "relative" else f" + {models.DA3_REPO}"),
                "zgen:shot": shot_of[i] + 1,
                **{f"zgen:{k}": float(v) for k, v in m.items()},
            }
            if from_exr:
                job = pool.submit(_write_combined, outputs[i], z, attrs, clip.files[i])
            else:
                rgb = img if cfg.with_rgb else None
                job = pool.submit(_write_exr, outputs[i], z, attrs, rgb)
            writes.append(job)
            if len(writes) >= 16:
                writes.pop(0).result()
            bar.update()
        for f in writes:
            f.result()


def _preview(clip: Clip, cache: Cache, ranges, path: Path) -> None:
    """MP4 con RGB a la izquierda y Z (claro = cerca) a la derecha."""
    n, h, w = cache.disp.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", f"{2 * w}x{h}", "-r", clip.fps, "-i", "-", "-c:v", "libx264", "-crf", "16"]
    # Se escribe aparte: si se interrumpe, no queda un video a medias con el nombre final.
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    cmd += ["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(tmp.absolute())]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True)
    try:
        for a, b in ranges:
            lo = min(float(cache.disp[i].min()) for i in range(a, b))
            hi = max(float(cache.disp[i].max()) for i in range(a, b))
            for i in range(a, b):
                g = (cache.disp[i] - lo) / max(hi - lo, 1e-6)
                g = np.repeat((g * 255 + 0.5).astype(np.uint8)[..., None], 3, axis=2)
                proc.stdin.write(np.concatenate([cache.rgb[i], g], axis=1).tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    except BaseException:
        proc.kill()
        proc.wait()
        tmp.unlink(missing_ok=True)
        raise
    if proc.wait() != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg no pudo escribir {path}")
    os.replace(tmp, path)


def have_tools() -> list[str]:
    return [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
