# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Línea de comandos: zgen input.mov -o out/plano.####.exr"""

from __future__ import annotations

import argparse
import math
import re
import signal
import sys
from pathlib import Path

from .media import VIDEO_EXT, MediaError, open_clip, open_matte


def _range(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", text)
    if not m:
        raise argparse.ArgumentTypeError("usa INICIO-FIN, p. ej. 1001-1100")
    a, b = int(m.group(1)), int(m.group(2) or m.group(1))
    if b < a:
        raise argparse.ArgumentTypeError("el final es menor que el inicio")
    return a, b


def _positive(text: str) -> float:
    v = float(text)
    if not (v > 0 and math.isfinite(v)):
        raise argparse.ArgumentTypeError("debe ser mayor que 0")
    return v


def _frame(text: str) -> int:
    if not text.isdecimal():
        raise argparse.ArgumentTypeError("debe ser un entero desde 0")
    return int(text)


def _reference(text: str):
    from .pipeline import Reference

    try:
        frame, x, y, meters = text.split(",")
        ref = Reference(int(frame), float(x), float(y), float(meters))
    except ValueError:
        ref = None
    if ref is None or not (ref.meters > 0 and math.isfinite(ref.meters)):
        raise argparse.ArgumentTypeError("usa FRAME,X,Y,METROS, p. ej. 1001,1920,1080,3.5")
    return ref


class _ListColorspaces(argparse.Action):
    def __call__(self, parser, *_):
        import OpenImageIO as oiio

        from .media import _ocio_config

        try:
            print("\n".join(oiio.ColorConfig(_ocio_config()).getColorSpaceNames()))
        except MediaError as e:
            parser.error(str(e))
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zgen",
        description="Genera un canal Z (EXR 32-bit float) desde un video o una secuencia.",
    )
    p.add_argument("input", help="video, plano.####.exr, plano.%%04d.png, carpeta o imagen")
    p.add_argument("-o", "--output", required=True, type=Path, help="p. ej. out/plano.####.exr")
    p.add_argument(
        "--mode",
        choices=("relative", "inverse", "metric"),
        default="relative",
        help="relative: 0-1, 1=cerca (default) | inverse: 1/Z en 1/m | metric: Z en metros",
    )
    p.add_argument("--invert", action="store_true", help="relative con 0=cerca, 1=lejos")
    p.add_argument(
        "--with-rgb",
        action="store_true",
        help="añade Z a los canales originales, en un solo EXR",
    )
    p.add_argument("--preview", type=Path, help="MP4 con RGB y Z lado a lado")

    g = p.add_argument_group("entrada")
    g.add_argument("--frames", type=_range, metavar="A-B", help="procesa solo este rango")
    g.add_argument("--start-frame", type=_frame, default=1, help="primer frame de un video (1)")
    g.add_argument("--allow-missing", action="store_true", help="continúa si faltan frames")
    g.add_argument(
        "--colorspace",
        default="auto",
        help="auto | srgb | linear | acescg | nombre OCIO (auto: EXR lineal, resto sRGB)",
    )
    g.add_argument("--exposure", type=float, default=0.0, help="stops, solo para el modelo")
    g.add_argument("--cuts", default="auto", help="auto | none | frames separados por comas")
    g.add_argument("--list-colorspaces", action=_ListColorspaces, nargs=0, help="y termina")

    g = p.add_argument_group("cámara (inverse y metric necesitan la focal o --ref-distance)")
    x = g.add_mutually_exclusive_group()
    x.add_argument("--focal-mm", type=_positive)
    x.add_argument("--focal-px", type=_positive, help="a la resolución original")
    x.add_argument("--hfov", type=_positive, help="campo de visión horizontal en grados")
    g.add_argument("--sensor-mm", type=_positive, default=36.0, help="ancho de sensor (36)")
    g.add_argument(
        "--ref-distance",
        type=_reference,
        action="append",
        default=[],
        metavar="FRAME,X,Y,METROS",
        help="distancia medida de la cámara a un píxel (y desde abajo, como Nuke). Repetible",
    )
    g.add_argument("--max-distance", type=_positive, default=1000.0, help="tope de Z en m (1000)")

    g = p.add_argument_group("proceso")
    g.add_argument("--matte", help="secuencia de mattes del sujeto: define su borde en el Z")
    g.add_argument("--matte-channel", default="auto", help="canal del matte (auto)")
    g.add_argument(
        "--matte-offset", type=int, default=0, help="frame del matte menos frame del clip (0)"
    )
    g.add_argument("--no-refine", action="store_true", help="upscale bilineal, sin guía RGB")
    g.add_argument("--size", type=int, default=518, help="lado corto para el modelo (518)")
    g.add_argument("--overwrite", action="store_true", help="reemplaza EXR existentes")
    g.add_argument("--keep-cache", action="store_true", help="conserva .zgen_cache")
    g.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if a.hfov and a.hfov >= 180:
        parser.error("--hfov debe ser menor que 180")
    if a.size < 140:
        parser.error("--size debe ser al menos 140")

    from .pipeline import Settings, have_tools, run

    try:
        # Cancelar desde Nuke (SIGTERM) equivale a Ctrl+C: cierra limpio y se puede reanudar.
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        missing = have_tools()
        if missing and (a.preview or Path(a.input).suffix.lower() in VIDEO_EXT):
            raise MediaError(f"Falta instalar: {', '.join(missing)}")
        clip = open_clip(
            a.input, a.colorspace, a.exposure, a.frames, a.start_frame, a.allow_missing
        )
        print(
            f"{clip.path.name}: {clip.width}x{clip.height}, {len(clip)} frames "
            f"({clip.frames[0]}-{clip.frames[-1]}), color {clip.colorspace}"
        )
        ratio = None
        if a.focal_mm:
            ratio = a.focal_mm / a.sensor_mm
        elif a.focal_px:
            ratio = a.focal_px / clip.width
        elif a.hfov:
            ratio = 0.5 / math.tan(math.radians(a.hfov) / 2)
        matte = None
        if a.matte:
            matte = open_matte(a.matte, clip, a.matte_channel, a.matte_offset)
            print(f"Matte: canal '{matte.channel}'")
        run(
            clip,
            Settings(
                output=a.output.expanduser(),
                mode=a.mode,
                invert=a.invert,
                focal_ratio=ratio,
                refs=tuple(a.ref_distance),
                max_distance=a.max_distance,
                matte=matte,
                cuts=a.cuts,
                refine=not a.no_refine,
                with_rgb=a.with_rgb,
                preview=a.preview and a.preview.expanduser(),
                overwrite=a.overwrite,
                keep_cache=a.keep_cache,
                short_side=a.size,
                device=a.device,
            ),
        )
    except KeyboardInterrupt:
        print("\nInterrumpido. Repite el mismo comando para reanudar.", file=sys.stderr)
        return 130
    except (MediaError, RuntimeError, OSError) as e:
        if type(e).__name__ == "OutOfMemoryError":
            e = (
                "La GPU se quedó sin memoria. Cierra otros programas que la usen y repite el mismo "
                "comando para reanudar, o usa un --size menor"
            )
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"Listo: {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
