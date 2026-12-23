# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Command line: zgen input.mov -o out/shot.####.exr"""

from __future__ import annotations

import argparse
import math
import re
import signal
import sys
from pathlib import Path

from . import system
from .names import VIDEO_EXT


def _range(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", text)
    if not m:
        raise argparse.ArgumentTypeError("use START-END, e.g. 1001-1100")
    a, b = int(m.group(1)), int(m.group(2) or m.group(1))
    if b < a:
        raise argparse.ArgumentTypeError("the end is before the start")
    return a, b


def _positive(text: str) -> float:
    v = float(text)
    if not (v > 0 and math.isfinite(v)):
        raise argparse.ArgumentTypeError("must be greater than 0")
    return v


def _stops(text: str) -> float:
    v = float(text)
    if not abs(v) <= 100:
        raise argparse.ArgumentTypeError("must be between -100 and 100")
    return v


def _frame(text: str) -> int:
    if not text.isdecimal():
        raise argparse.ArgumentTypeError("must be an integer, 0 or higher")
    return int(text)


def _reference(text: str):
    from .names import Reference

    try:
        frame, x, y, meters = text.split(",")
        ref = Reference(int(frame), float(x), float(y), float(meters))
    except ValueError:
        ref = None
    if ref is None or not (ref.meters > 0 and math.isfinite(ref.meters)):
        raise argparse.ArgumentTypeError("use FRAME,X,Y,METERS, e.g. 1001,1920,1080,3.5")
    return ref


class _ListColorspaces(argparse.Action):
    def __call__(self, parser, *_):
        import OpenImageIO as oiio

        from .media import MediaError, _ocio_config

        try:
            print("\n".join(oiio.ColorConfig(_ocio_config()).getColorSpaceNames()))
        except MediaError as e:
            parser.error(str(e))
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zgen",
        description="Generates a Z channel (EXR, 32-bit float by default) from a video or an image sequence.",
    )
    p.add_argument("input", help="video, shot.####.exr, shot.%%04d.png, folder or image")
    p.add_argument("-o", "--output", required=True, type=Path, help="e.g. out/shot.####.exr")
    p.add_argument(
        "--mode",
        choices=("relative", "inverse", "metric"),
        default="relative",
        help="relative: 0-1, 1=near (default) | inverse: 1/Z in 1/m | metric: Z in meters",
    )
    p.add_argument("--invert", action="store_true", help="relative with 0=near, 1=far")
    p.add_argument(
        "--with-rgb",
        action="store_true",
        help="add Z to the original channels, in a single EXR",
    )
    p.add_argument(
        "--half",
        action="store_true",
        help="Z in 16-bit float: much smaller files, with less precision in distant Z",
    )
    p.add_argument("--preview", type=Path, help="MP4 with RGB and Z side by side")

    g = p.add_argument_group("input")
    g.add_argument("--frames", type=_range, metavar="A-B", help="process only this range")
    g.add_argument("--start-frame", type=_frame, default=1, help="first frame of a video (1)")
    g.add_argument("--allow-missing", action="store_true", help="continue if frames are missing")
    g.add_argument(
        "--colorspace",
        default="auto",
        help="auto | srgb | linear | acescg | OCIO name (auto: EXR linear, others sRGB)",
    )
    g.add_argument("--exposure", type=_stops, default=0.0, help="stops, only for the model")
    g.add_argument("--cuts", default="auto", help="auto | none | comma-separated frames")
    g.add_argument("--list-colorspaces", action=_ListColorspaces, nargs=0, help="list the available colorspaces and exit")

    g = p.add_argument_group("camera (inverse and metric need the focal length or --ref-distance)")
    x = g.add_mutually_exclusive_group()
    x.add_argument("--focal-mm", type=_positive)
    x.add_argument("--focal-px", type=_positive, help="at the original resolution")
    x.add_argument("--hfov", type=_positive, help="horizontal field of view in degrees")
    g.add_argument("--sensor-mm", type=_positive, default=36.0, help="sensor width (36)")
    g.add_argument(
        "--ref-distance",
        type=_reference,
        action="append",
        default=[],
        metavar="FRAME,X,Y,METERS",
        help="measured distance from the camera to a pixel (y from the bottom, like Nuke). Repeatable",
    )
    g.add_argument("--max-distance", type=_positive, default=1000.0, help="maximum Z in m (1000)")

    g = p.add_argument_group("processing")
    g.add_argument("--matte", help="matte sequence of the subject: defines its edge in the Z")
    g.add_argument("--matte-channel", default="auto", help="matte channel (auto)")
    g.add_argument(
        "--matte-offset", type=int, default=0, help="matte frame minus clip frame (0)"
    )
    g.add_argument("--no-refine", action="store_true", help="bilinear upscale, without RGB guide")
    g.add_argument("--size", type=int, default=518, help="short side for the model (518)")
    g.add_argument("--overwrite", action="store_true", help="overwrite existing EXRs")
    g.add_argument("--keep-cache", action="store_true", help="keep .zgen_cache")
    g.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    return p


def check(parser: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    if a.hfov and a.hfov >= 180:
        parser.error("--hfov must be less than 180")
    if a.size < 140:
        parser.error("--size must be at least 140")


def main(argv: list[str] | None = None) -> int:
    system.console()
    parser = build_parser()
    a = parser.parse_args(argv)
    check(parser, a)

    from .media import MediaError, open_clip, open_matte
    from .pipeline import Settings, have_tools, run

    try:
        # Cancelling from Nuke (SIGTERM) equals Ctrl+C: it closes cleanly and can be resumed.
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        system.listen()
        missing = have_tools()
        if missing and (a.preview or Path(a.input).suffix.lower() in VIDEO_EXT):
            raise MediaError(f"Not installed: {', '.join(missing)}")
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
            print(f"Matte: channel '{matte.channel}'")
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
                half=a.half,
                preview=a.preview and a.preview.expanduser(),
                overwrite=a.overwrite,
                keep_cache=a.keep_cache,
                short_side=a.size,
                device=a.device,
            ),
        )
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to resume.", file=sys.stderr)
        return 130
    except (MediaError, RuntimeError, OSError, MemoryError) as e:
        if type(e).__name__ == "OutOfMemoryError":
            e = (
                "The GPU ran out of memory. Close other programs that use it and run the same "
                "command again to resume, or use a smaller --size"
            )
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"Done: {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
