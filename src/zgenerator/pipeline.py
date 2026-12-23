# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Orchestrates: ingest → per-shot disparity → metric scale → refinement and EXR writing."""

from __future__ import annotations

import contextlib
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

from . import __version__, models, refine, shots, system
from .media import Clip, Matte, MediaError, frame_path, prefetch
from .names import Reference, split_pattern

KEY_ATTR = "zgen:key"
HALF_MAX = 65504.0
PREVIEW_EXT = {".mp4", ".mov", ".mkv", ".m4v"}  # the ones that take H.264
LOSSY = ("dwa", "b44", "pxr24")


@dataclass
class Settings:
    output: Path
    mode: str = "relative"  # relative | inverse | metric
    invert: bool = False
    focal_ratio: float | None = None  # focal length in px / image width in px
    refs: tuple[Reference, ...] = ()
    max_distance: float = 1000.0
    matte: Matte | None = None
    cuts: str = "auto"  # auto | none | "1050,1100"
    refine: bool = True
    with_rgb: bool = False
    half: bool = False  # Z in 16-bit float
    preview: Path | None = None
    overwrite: bool = False
    keep_cache: bool = False
    short_side: int = 518
    device: str = "auto"


class Cache:
    """Intermediate results on disk. Allows resuming and keeps RAM bounded."""

    def __init__(self, root: Path, key: str, n: int, h: int, w: int) -> None:
        self.dir = root / key
        self._lock()
        self.state_file = self.dir / "state.json"
        arrays = {"rgb": (np.dtype(np.uint8), (n, h, w, 3)), "disp": (np.dtype(np.float32), (n, h, w))}
        self.state = self._read_state()
        if not all(self._intact(name, *a) for name, a in arrays.items()):
            self.state = {}  # files damaged or deleted by hand: start again
        self.rgb = self.disp = None
        try:
            self.rgb = self._open("rgb", *arrays["rgb"])
            self.disp = self._open("disp", *arrays["disp"])
        except OSError as e:
            if not self.state:  # just created: do not leave it taking up disk space
                self.remove()
            self.close()
            need = n * h * w * 7 / 1e9
            raise MediaError(f"Could not create the cache ({need:.1f} GB) in {root}: {e}") from e

    def _lock(self) -> None:
        while True:
            self.dir.mkdir(parents=True, exist_ok=True)
            try:
                self.lock = open(self.dir / "lock", "a")
            except FileNotFoundError:
                continue  # another process has just finished and removed the folder
            try:
                system.lock(self.lock)
            except OSError as e:
                self.lock.close()
                raise MediaError("Another zgen is already processing this footage to that output") from e
            try:
                if os.path.samestat(os.fstat(self.lock.fileno()), os.stat(self.dir / "lock")):
                    return
            except FileNotFoundError:
                pass
            self.lock.close()  # it was removed between opening it and locking it

    def _read_state(self) -> dict:
        try:
            state = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return {}
        return state if isinstance(state, dict) else {}

    def _intact(self, name: str, dtype, shape) -> bool:
        # Checked before mapping it: numpy extends a truncated file with zeros without failing.
        try:
            with open(self.dir / f"{name}.npy", "rb") as f:
                np.lib.format.read_magic(f)
                found = np.lib.format.read_array_header_1_0(f)
                size = f.tell() + dtype.itemsize * int(np.prod(shape))
                return found == (shape, False, dtype) and os.fstat(f.fileno()).st_size == size
        except (OSError, ValueError):
            return False

    def _open(self, name: str, dtype, shape):
        path = self.dir / f"{name}.npy"
        if self.state:
            return np.lib.format.open_memmap(path, mode="r+")
        array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        # Real allocation: if it does not fit it fails here, not with a SIGBUS halfway through.
        try:
            system.allocate(path)
        except OSError:
            del array  # Windows does not delete a file in use
            raise
        return array

    def save(self, **values) -> None:
        self.rgb.flush()
        self.disp.flush()
        self.state.update(values)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        system.replace(tmp, self.state_file)

    def close(self) -> None:
        self.lock.close()

    def remove(self) -> None:
        self.rgb = self.disp = None
        if system.WINDOWS:
            self.lock.close()  # an open file cannot be deleted
        for name in ("rgb.npy", "disp.npy", "state.json", "lock"):
            with contextlib.suppress(PermissionError):  # Windows: another zgen has just taken the folder
                (self.dir / name).unlink(missing_ok=True)
        for d in (self.dir, self.dir.parent):
            try:
                d.rmdir()
            except OSError:
                pass  # contains something else: not ours, leave it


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


def _write_exr(
    path: Path, z: np.ndarray, attrs: dict, rgb: np.ndarray | None = None, half: bool = False
) -> None:
    h, w = z.shape
    z_type = oiio.HALF if half else oiio.FLOAT
    pixels = z[..., None]
    if rgb is None:
        spec = oiio.ImageSpec(w, h, 1, z_type)
        spec.channelnames = ("Z",)
        spec.z_channel = 0
    else:
        if rgb.dtype == np.uint16:
            rgb = rgb.astype(np.float32) / 65535.0
        pixels = np.concatenate([rgb, pixels], axis=2)
        spec = oiio.ImageSpec(w, h, 4, oiio.FLOAT)
        spec.channelnames = ("R", "G", "B", "Z")
        spec.channelformats = tuple(
            oiio.TypeDesc(t) for t in (oiio.HALF, oiio.HALF, oiio.HALF, z_type)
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
        system.unlink(tmp)
        raise RuntimeError(f"Could not write {path}: {err}")
    system.replace(tmp, path)  # atomic: never leaves a partial EXR under the final name


def _write_combined(
    path: Path, z: np.ndarray, attrs: dict, source: Path, half: bool = False
) -> None:
    """Copies the source EXR with all its channels and metadata, and adds Z."""
    inp = oiio.ImageInput.open(str(source))
    if inp is None:
        raise MediaError(f"Could not read {source}: {oiio.geterror()}")
    spec = inp.spec()
    pixels = inp.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)
    inp.close()
    if pixels is None:
        raise MediaError(f"Could not read {source}: {inp.geterror()}")
    # Z is computed in the display window; the EXR stores the data window, which may be smaller
    # or have overscan. Outside the image the edge is repeated.
    ys = np.clip(np.arange(spec.height) + spec.y - spec.full_y, 0, z.shape[0] - 1)
    xs = np.clip(np.arange(spec.width) + spec.x - spec.full_x, 0, z.shape[1] - 1)
    pixels = np.concatenate([pixels, z[np.ix_(ys, xs)][..., None]], axis=2)

    formats = list(spec.channelformats) or [spec.format] * spec.nchannels
    out = spec.copy()
    out.nchannels += 1
    out.channelnames = (*spec.channelnames, "Z")
    out.channelformats = (*formats, oiio.TypeDesc(oiio.HALF if half else oiio.FLOAT))
    out.z_channel = spec.nchannels
    out.tile_width = out.tile_height = out.tile_depth = 0
    if str(spec.getattribute("compression") or "").startswith(LOSSY):
        out.attribute("compression", "zip")  # lossy recompression would degrade the source
    _save(path, out, pixels, attrs)


def _check_combinable(files: list[Path]) -> None:
    for path in {files[0], files[-1]}:
        inp = oiio.ImageInput.open(str(path))
        if inp is None:
            raise MediaError(f"Could not read {path}: {oiio.geterror()}")
        spec = inp.spec()
        formats = [str(f) for f in spec.channelformats] or [str(spec.format)]
        problem = None
        if spec.deep:
            problem = "is deep"
        elif inp.seek_subimage(1, 0):
            problem = "is multipart"
        elif "Z" in spec.channelnames:
            problem = "already has a Z channel"
        elif any(f not in ("half", "float") for f in formats):
            problem = "has integer channels"
        inp.close()
        if problem:
            raise MediaError(f"--with-rgb: {path.name} {problem}. Generate the Z separately")


def _parse_cuts(value: str, clip: Clip, rgb) -> list[int]:
    if value == "none":
        return []
    if value == "auto":
        return shots.find_cuts(rgb)
    index = {f: i for i, f in enumerate(clip.frames)}
    try:
        cuts = sorted({index[int(v)] for v in value.split(",")})
    except (ValueError, KeyError) as e:
        raise MediaError(f"--cuts expects comma-separated frames of the clip: {e}") from e
    return [c for c in cuts if c > 0]


def run(clip: Clip, cfg: Settings, log=print) -> None:
    if cfg.output.suffix.lower() != ".exr" or split_pattern(cfg.output.name) is None:
        raise MediaError("The output must be an EXR pattern, e.g. out/shot.####.exr")
    if cfg.mode != "relative" and not cfg.focal_ratio and not cfg.refs:
        raise MediaError(
            f"--mode {cfg.mode} needs the focal length (--focal-mm with --sensor-mm, --hfov or "
            "--focal-px) or a measured distance (--ref-distance)"
        )
    if cfg.mode == "relative" and cfg.refs:
        raise MediaError("--ref-distance only applies to --mode metric or inverse")
    from_exr = cfg.with_rgb and not clip.is_video and clip.files[0].suffix.lower() == ".exr"
    if from_exr:
        _check_combinable(clip.files)
    elif cfg.with_rgb:
        log("RGB is stored with the source values, unconverted: assign its colorspace when reading")
    if cfg.matte and not cfg.refine:
        raise MediaError("--matte is not compatible with --no-refine")
    for ref in cfg.refs:
        if ref.frame not in clip.frames:
            raise MediaError(f"--ref-distance: frame {ref.frame} is not in the processed range")
        if not (0 <= ref.x < clip.width and 0 <= ref.y < clip.height):
            raise MediaError(f"--ref-distance: ({ref.x:g}, {ref.y:g}) is outside the image")
    if cfg.mode != "relative" and cfg.invert:
        raise MediaError("--invert only applies to --mode relative")
    if cfg.half and cfg.mode == "metric" and cfg.max_distance > HALF_MAX:
        raise MediaError(f"--half cannot store more than {HALF_MAX:g} m: lower --max-distance")
    cfg.device = models.pick_device(cfg.device)

    outputs = [frame_path(cfg.output, f) for f in clip.frames]
    inputs = {p.resolve() for p in clip.files or [clip.path]}
    if cfg.matte:
        inputs |= {p.resolve() for p in cfg.matte.files}
    if inputs & {p.resolve() for p in outputs}:
        raise MediaError("The output would overwrite the input footage")
    if cfg.preview:
        if cfg.preview.suffix.lower() not in PREVIEW_EXT:
            raise MediaError("--preview must be a video, e.g. out/shot.mp4")
        if cfg.preview.resolve() in inputs:
            raise MediaError("--preview would overwrite the input footage")

    w, h = models.model_size(clip.width, clip.height, cfg.short_side)
    source_key = _hash(clip.fingerprint(), w, h, models.VDA_REV, __version__)
    out_key = _hash(
        source_key, cfg.mode, cfg.invert, cfg.focal_ratio, cfg.max_distance, cfg.cuts, cfg.refine,
        [str(r) for r in cfg.refs], cfg.matte.fingerprint() if cfg.matte else None,
        cfg.with_rgb, cfg.half,
    )
    todo = []
    for i, p in enumerate(outputs):
        if p.exists() and not cfg.overwrite:
            if _read_key(p) == out_key:
                continue
            raise MediaError(f"{p} already exists and belongs to another run. Use --overwrite or change -o")
        todo.append(i)
    if not todo and (cfg.preview is None or cfg.preview.exists()):
        log("Nothing to do: all frames are already written.")
        return
    if len(todo) < len(clip):
        log(f"Resuming: {len(todo)} of {len(clip)} frames left.")

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    _check_space(clip, cfg, len(todo), len(clip) * h * w * 7)
    cache = Cache(cfg.output.parent / ".zgen_cache", source_key, len(clip), h, w)

    try:
        _process(clip, cfg, cache, outputs, todo, out_key, log)
        if not cfg.keep_cache:
            cache.remove()
    finally:
        cache.close()


KEEP: dict | None = None  # models that stay loaded between shots, only in `serve`


def _kept(name: str, load):
    if KEEP is None:
        return load()
    if name not in KEEP:
        KEEP[name] = load()
    return KEEP[name]


def _ram_copy(net: torch.nn.Module):
    """Returns the function that takes it out of the GPU. Copying it back would take 0.4 s per shot."""
    params = [(p, p.data) for p in net.parameters()]
    buffers = [(m, k, b) for m in net.modules() for k, b in m._buffers.items()]

    def leave():
        for p, data in params:
            p.data = data
        for m, k, b in buffers:
            m._buffers[k] = b

    return leave


class Nets:
    """Models loaded in another thread while the footage is read."""

    def __init__(self, cfg: Settings, ahead: bool) -> None:
        # The metric one waits in RAM: in VRAM it would coincide with the other one's inference.
        self.loaders = {"vda": lambda: _kept("vda" + cfg.device, lambda: models.load_vda(cfg.device))}
        if cfg.mode != "relative":
            self.loaders["metric"] = lambda: _kept("metric", lambda: models.load_metric("cpu"))
        self.pool = ThreadPoolExecutor(1)
        # Never while downloading: cancelling would have to wait until it ends.
        self.jobs = {}
        if ahead and models.downloaded(cfg.mode != "relative"):
            self.jobs = {name: self.pool.submit(load) for name, load in self.loaders.items()}

    def take(self, name: str) -> torch.nn.Module:
        job = self.jobs.pop(name, None)
        return job.result() if job else self.loaders[name]()


def _check_space(clip: Clip, cfg: Settings, n: int, cache: int) -> None:
    """Before hours of work. A low estimate: it must not reject what would fit."""
    pixel = 0.1 if cfg.half else 1.2  # bytes, compressed
    if cfg.with_rgb:
        pixel += 2.5
    need = cache + n * clip.width * clip.height * pixel
    free = shutil.disk_usage(cfg.output.parent).free
    if (cfg.output.parent / ".zgen_cache").exists():
        need -= cache  # it may be from the run that is being resumed
    if free < need:
        raise MediaError(
            f"Not enough disk space in {cfg.output.parent}: about {need / 1e9:.1f} GB are needed "
            f"and {free / 1e9:.1f} GB are free"
        )


def _process(clip: Clip, cfg: Settings, cache: Cache, outputs, todo, out_key: str, log) -> None:
    n, h, w = cache.disp.shape
    nets = Nets(cfg, ahead=not cache.state.get("ingested"))
    if not cache.state.get("ingested"):
        to_display = clip.transform(cfg.device)
        for i, img in enumerate(tqdm(clip.read((w, h)), total=n, desc="Reading", unit="f")):
            small = _resize(to_display(img), h, w)
            small = (small.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0)
            cache.rgb[i] = small.cpu().numpy()
        cache.save(ingested=True)

    ranges = shots.to_shots(_parse_cuts(cfg.cuts, clip, cache.rgb), len(clip))
    if len(ranges) > 1:
        starts = ", ".join(str(clip.frames[a]) for a, _ in ranges[1:])
        log(f"{len(ranges)} shots; cuts at: {starts}. Scale is independent per shot.")

    _infer(cache, ranges, cfg, nets)
    maps = _output_maps(clip, cache, ranges, cfg, w, nets, log)
    _render(clip, cache, ranges, maps, outputs, todo, out_key, cfg)
    if cfg.preview:
        _preview(clip, cache, ranges, cfg.preview)
        log(f"Preview: {cfg.preview}")


def _resize(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if x.shape[1:] == (h, w):
        return x
    # Bilinear with antialias: equivalent to an area filter when reducing, and works for enlarging.
    return F.interpolate(x[None], size=(h, w), mode="bilinear", antialias=True)[0]


def _infer(cache: Cache, ranges, cfg: Settings, nets: Nets) -> None:
    done = {tuple(r) for r in cache.state.get("shots", [])}
    pending = [r for r in ranges if r not in done]
    if not pending:
        return
    # Ranges that overlap earlier ones (different --cuts) are no longer valid.
    done = {d for d in done if d in ranges}
    cache.save(shots=sorted(done))
    net = nets.take("vda")
    with tqdm(total=sum(b - a for a, b in pending), desc="Depth", unit="f") as bar:
        for a, b in pending:
            get = lambda i, a=a: cache.rgb[a + i]  # noqa: E731
            for i, d in models.infer_disparity(net, get, b - a, cfg.device):
                cache.disp[a + i] = d
                bar.update()
            done.add((a, b))
            cache.save(shots=sorted(done))
    del net
    models.free_gpu(cfg.device)


def _output_maps(clip: Clip, cache: Cache, ranges, cfg: Settings, w: int, nets: Nets, log) -> list[dict]:
    """Per shot: how to map disparity to the output value. Never per frame."""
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
            f"Without focal length every shot needs its own --ref-distance, and there are {len(ranges)} shots"
        )
    # The focal length only multiplies the scale: with a measured distance its value is irrelevant.
    focal = cfg.focal_ratio or 1.0
    net = nets.take("metric")
    leave = _ram_copy(net) if KEEP is not None else None
    net.to(cfg.device)
    maps = []
    for a, b in tqdm(ranges, desc="Metric scale", unit="shot"):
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
            raise MediaError(f"Shot at index {a}: {e}") from e
        log(f"Shot {len(maps) + 1}: median disagreement between models {err:.1%}")
        shot_refs = refs[len(maps)]
        if shot_refs:
            k = _reference_factor(clip, cache, cfg, shot_refs, scale, shift, len(maps) + 1, log)
            scale, shift = scale / k, shift / k
        elif cfg.refs:
            log(f"Shot {len(maps) + 1}: no reference distance, scale not corrected")
        maps.append({"scale": scale, "shift": shift})
    if leave:
        leave()
    del net
    models.free_gpu(cfg.device)
    return maps


def _reference_factor(clip, cache, cfg, refs, scale, shift, shot, log) -> float:
    """Factor that maps the estimated Z to the measured distances (geometric mean)."""
    _, h, w = cache.disp.shape
    factors = []
    for r in refs:
        x = int(r.x * w / clip.width)
        y = int((clip.height - 1 - r.y) * h / clip.height)
        patch = cache.disp[clip.frames.index(r.frame)][max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
        inv = float(np.median(patch)) * scale + shift
        if inv <= 1e-6:
            raise MediaError(f"--ref-distance: point ({r.x:g}, {r.y:g}) falls on sky or infinity")
        z = r.meters
        if cfg.focal_ratio:
            # A tape measures in a straight line; Z is the distance along the camera axis.
            dx = (r.x + 0.5) / clip.width - 0.5
            dy = ((r.y + 0.5) - clip.height / 2) / clip.width
            z /= float(np.sqrt(1 + (dx * dx + dy * dy) / cfg.focal_ratio**2))
        factors.append(z * inv)
    k = float(np.exp(np.mean(np.log(factors))))
    if cfg.focal_ratio:
        log(f"Shot {shot}: scale corrected x{k:.3f} with {len(refs)} measured distance(s)")
    if len(refs) > 1:
        worst = max(abs(k / f - 1) for f in factors)
        log(f"Shot {shot}: the measured distances agree with a maximum error of {worst:.1%}")
    return k


def _apply(disp: torch.Tensor, m: dict, cfg: Settings) -> torch.Tensor:
    if cfg.mode == "relative":
        v = ((disp - m["lo"]) / max(m["hi"] - m["lo"], 1e-6)).clamp(0, 1)
        return 1 - v if cfg.invert else v
    inv = (disp * m["scale"] + m["shift"]).clamp_min(1.0 / cfg.max_distance)
    return inv if cfg.mode == "inverse" else 1.0 / inv


_CONVENTION = {
    "relative": "disparity 0-1 per shot, 1=near",
    "inverse": "1/Z in 1/meters, higher=nearer",
    "metric": "Z in meters",
}


def _render(clip: Clip, cache, ranges, maps, outputs, todo, key, cfg: Settings) -> None:
    if not todo:
        return
    shot_of = [s for s, (a, b) in enumerate(ranges) for _ in range(a, b)]
    from_exr = cfg.with_rgb and not clip.is_video and clip.files[0].suffix.lower() == ".exr"
    # Without refinement or RGB there is no need to read the footage again.
    need = cfg.refine or (cfg.with_rgb and not from_exr)
    to_display = clip.transform(cfg.device) if cfg.refine else None
    gains = [refine.guide_gain(cache.rgb[a:b]) for a, b in ranges] if cfg.refine else []

    def load():
        """(index, source, guide) for each pending frame."""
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

    # GPU upload and color run in another thread: they overlap with the refinement.
    frames = prefetch(load(), ahead=2)
    mattes = prefetch(cfg.matte.read(todo)) if cfg.matte else None
    writes = []
    with ThreadPoolExecutor(8) as pool, tqdm(total=len(todo), desc="Writing", unit="f") as bar:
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
                raise RuntimeError(f"Non-finite values in frame {clip.frames[i]}")
            if cfg.half:
                z = z.clamp_max(HALF_MAX)
            z = z.cpu().numpy()
            attrs = {
                KEY_ATTR: key,
                "zgen:version": __version__,
                "zgen:mode": cfg.mode,
                "zgen:convention": "disparity 0-1 per shot, 0=near"
                if cfg.invert
                else _CONVENTION[cfg.mode],
                "zgen:model": models.VDA_REPO
                + ("" if cfg.mode == "relative" else f" + {models.DA3_REPO}"),
                "zgen:shot": shot_of[i] + 1,
                **{f"zgen:{k}": float(v) for k, v in m.items()},
            }
            if from_exr:
                job = pool.submit(_write_combined, outputs[i], z, attrs, clip.files[i], cfg.half)
            else:
                rgb = img if cfg.with_rgb else None
                job = pool.submit(_write_exr, outputs[i], z, attrs, rgb, cfg.half)
            writes.append(job)
            if len(writes) >= 16:
                writes.pop(0).result()
            bar.update()
        for f in writes:
            f.result()


def _preview(clip: Clip, cache: Cache, ranges, path: Path) -> None:
    """MP4 with RGB on the left and Z (bright = near) on the right."""
    n, h, w = cache.disp.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", f"{2 * w}x{h}", "-r", clip.fps, "-i", "-", "-c:v", "libx264", "-crf", "16"]
    # Written separately: if interrupted, no partial video is left under the final name.
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    cmd += ["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(tmp.absolute())]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, **system.APART)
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
        with contextlib.suppress(OSError):
            proc.stdin.close()  # in Windows, `ffmpeg` may be a launcher of the real one, which ends with this
        system.unlink(tmp)
        raise
    if proc.wait() != 0:
        system.unlink(tmp)
        raise RuntimeError(f"ffmpeg could not write {path}")
    system.replace(tmp, path)


def have_tools() -> list[str]:
    return [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
