# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""OpenFX plugin, inside a minimal host that is compiled here (ofx_host.cpp)."""

import os
import random
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest

from zgenerator import cli

ROOT = Path(__file__).parents[1]
WIN, MAC = sys.platform == "win32", sys.platform == "darwin"
CXX = shutil.which(os.environ.get("CXX", "c++" if MAC else "g++"))
ZLIB = os.environ.get("ZLIB")  # in Windows: the folder made by ofx/zlib.sh
D = "C:" if WIN else ""  # a full path needs it
pytestmark = pytest.mark.skipif(
    not CXX or not (sys.platform == "linux" or MAC or WIN and ZLIB), reason="needs g++, and in Windows $ZLIB"
)


@pytest.fixture(scope="session")
def binary(tmp_path_factory):
    exe = tmp_path_factory.mktemp("ofx") / ("host.exe" if WIN else "host")
    base = [CXX, "-std=c++17", "-O1", "-g", "-I", ROOT / "ofx/include", ROOT / "tests/ofx_host.cpp", "-o", exe]
    sanitizers = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    options = ["-static", "-I", ZLIB, Path(ZLIB) / "libz.a"] if WIN else [*sanitizers, "-lz", "-pthread"]
    r = subprocess.run([*base, *options], capture_output=True, text=True)
    if r.returncode and ("zlib.h" in r.stderr or "-lz" in r.stderr):
        pytest.skip("needs zlib1g-dev")
    assert r.returncode == 0, r.stderr
    return exe


class Host:
    def __init__(self, exe, **env):
        self.p = subprocess.Popen(
            [exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", env={**os.environ, **env}
        )

    def __call__(self, *a):
        self.p.stdin.write("\t".join(map(str, a)) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        assert line, "the host has crashed"
        return line.rstrip("\n").split("\t")

    def set(self, **values):
        for k, v in values.items():
            self("set", k, *(v if isinstance(v, tuple) else (v,)))

    def render(self, out, time=1, scale=1.0, size=(37, 23), channels=4, multi=1, tile=1000):
        w, h = size
        status, *rod = self("render", out, time, scale, w, h, channels, multi, tile)
        data = np.fromfile(out, np.float32).reshape(h, w * channels + 3)
        assert (data[:, -3:] == -7).all()  # does not write past the row
        return int(status), [float(x) for x in rod], data[::-1, :-3].reshape(h, w, channels)

    def close(self):
        self.p.stdin.close()
        assert self.p.wait(10) == 0


@pytest.fixture
def host(binary):
    h = Host(binary)
    yield h
    h.close()


def exr(path, z, compression="zip", half=False, data=None, extra=()):
    h, w = z.shape
    spec = oiio.ImageSpec(w, h, 1 + len(extra), "half" if half else "float")
    spec.channelnames = (*extra, "Z")
    spec["compression"] = compression
    if data:
        spec.x, spec.y, spec.full_width, spec.full_height = data
    path.parent.mkdir(exist_ok=True)
    out = oiio.ImageOutput.create(str(path))
    assert out.open(str(path), spec)
    pixels = np.dstack([np.full_like(z, 9)] * len(extra) + [z])
    assert out.write_image(pixels)
    out.close()


def plane(w=37, h=23, seed=1):
    return np.random.default_rng(seed).random((h, w), np.float32) * 50


@pytest.mark.parametrize("compression", ["none", "zips", "zip"])
@pytest.mark.parametrize("half", [False, True])
def test_reads_the_same_as_openexr(host, tmp_path, compression, half):
    host.set(output=tmp_path / "z.####.exr")
    z = plane()
    z[3:9] = 0  # blocks that do compress
    z[0, :4] = [65504, 6e-8, -2.5, 0]
    exr(tmp_path / "z.0001.exr", z, compression, half, extra=("A", "B") if half else ())
    want = oiio.ImageBuf(str(tmp_path / "z.0001.exr")).get_pixels(oiio.FLOAT)[..., -1]
    status, rod, got = host.render(tmp_path / "o")
    assert status == 0 and rod == [37, 23]
    for c in range(3):
        np.testing.assert_array_equal(got[..., c], want)
    assert (got[..., 3] == 1).all()


def test_data_window_smaller_and_bigger_than_the_image(host, tmp_path):
    host.set(output=tmp_path / "z.####.exr")
    z = plane(10, 8)
    exr(tmp_path / "z.0001.exr", z, data=(5, 4, 37, 23))
    want = np.zeros((23, 37), np.float32)
    want[4:12, 5:15] = z
    np.testing.assert_array_equal(host.render(tmp_path / "o")[2][..., 0], want)
    big = plane(41, 27)
    exr(tmp_path / "z.0002.exr", big, data=(-2, -2, 37, 23))
    np.testing.assert_array_equal(host.render(tmp_path / "o", 2)[2][..., 0], big[2:25, 2:39])


def test_unsupported_and_damaged_files_do_not_crash(host, tmp_path):
    good = tmp_path / "a.exr"
    exr(good, plane())
    exr(tmp_path / "piz.exr", plane(), "piz")
    assert "ZIP" in host("read", tmp_path / "piz.exr")[0]
    data, bad, rng = good.read_bytes(), tmp_path / "bad.exr", random.Random(3)
    for i in range(600):
        b = bytearray(data)
        if i % 3 == 0:
            b = b[: rng.randrange(len(b))]
        else:
            for _ in range(rng.choice([1, 4])):
                b[rng.randrange(len(b) if i % 3 == 1 else 400)] = rng.choice([0, 1, 127, 128, 255])
        bad.write_bytes(b)
        host("read", bad)
    assert host("read", good)[:2] == ["37", "23"]


def test_proxy_tiles_threads_and_components(host, tmp_path):
    host.set(output=tmp_path / "z.####.exr")
    z = plane(64, 48)
    exr(tmp_path / "z.0001.exr", z)
    whole = host.render(tmp_path / "o", size=(64, 48))[2]
    np.testing.assert_array_equal(host.render(tmp_path / "o", size=(64, 48), tile=9)[2], whole)
    status, rod, half = host.render(tmp_path / "o", scale=0.5, size=(32, 24))
    assert rod == [64, 48]
    assert np.isin(half[..., 0], z).all()  # never depths in between
    np.testing.assert_array_equal(half[..., 0], z[::2, 1::2])
    assert host.render(tmp_path / "o", size=(64, 48), channels=1)[2][5, 7, 0] == z[5, 7]
    assert host.render(tmp_path / "o", size=(64, 48), channels=3)[2].shape == (48, 64, 3)
    wide = host.render(tmp_path / "o", size=(70, 50))[2]  # the frame of the comp is bigger
    assert (wide[:2] == 0).all() and (wide[:, 64:] == 0).all()
    np.testing.assert_array_equal(wide[2:, :64, 0], z)


def test_host_with_one_size_gets_the_z_scaled(host, tmp_path):
    host.set(output=tmp_path / "z.####.exr")
    z = plane(20, 10)
    exr(tmp_path / "z.0001.exr", z)
    status, rod, got = host.render(tmp_path / "o", size=(40, 20), multi=0)
    assert rod[0] == -1
    np.testing.assert_array_equal(got[..., 0], z.repeat(2, 0).repeat(2, 1))
    for size, bands in (((40, 30), np.s_[5:25, :]), ((60, 20), np.s_[:, 10:50])):  # keeps the proportions
        got = host.render(tmp_path / "o", size=size, multi=0)[2][..., 0]
        np.testing.assert_array_equal(got[bands], z.repeat(2, 0).repeat(2, 1))
        got[bands] = 0
        assert (got == 0).all()


def test_resolve(binary, tmp_path):
    host = Host(binary, AS_RESOLVE="1")
    host.set(output=tmp_path / "z.####.exr")
    exr(tmp_path / "z.0001.exr", plane())
    status, _, got = host.render(tmp_path / "o", multi=0)
    assert status == 0
    np.testing.assert_array_equal(got[..., 0], plane())
    # After a failure it would go on with the Z of another frame.
    status, _, got = host.render(tmp_path / "o", 2, multi=0)
    assert status == 0 and (got == 0).all()
    host.close()


def test_source_rgb_with_z_in_alpha(host, tmp_path):
    host.set(output=tmp_path / "z.####.exr", show=1)
    z = plane()
    exr(tmp_path / "z.0001.exr", z)
    got = host.render(tmp_path / "o")[2]
    np.testing.assert_array_equal(got[..., 3], z)
    source = np.arange((37 * 4 + 3) * 23, dtype=np.float32).reshape(23, -1)[::-1, :-3].reshape(23, 37, 4)
    np.testing.assert_array_equal(got[..., :3], source[..., :3])


def test_missing_frames_and_reload(host, tmp_path):
    host.set(output=tmp_path / "z.####.exr", frameOffset=1000)
    assert host.render(tmp_path / "o")[0] != 0
    host.set(missing=1)
    status, _, got = host.render(tmp_path / "o")
    assert status == 0 and (got == 0).all()
    exr(tmp_path / "z.1001.exr", plane())
    np.testing.assert_array_equal(host.render(tmp_path / "o")[2][..., 0], plane())
    exr(tmp_path / "z.1001.exr", plane(seed=2))  # another run, same name
    np.testing.assert_array_equal(host.render(tmp_path / "o")[2][..., 0], plane(seed=2))


@pytest.mark.parametrize(
    "path, output, sequence, frame",
    [
        ("/s/p.1001.png", "", "/s/p.####.png", "/s/p.0007.png"),
        ("/s/p.####.png", "/s/zgen/p_z.####.exr", "/s/p.####.png", "/s/p.0007.png"),
        ("/s/p_%05d.png", "/s/zgen/p_z.####.exr", "/s/p_%05d.png", "/s/p_00007.png"),
        ("/s/take2.mov", "/s/zgen/take2_z.####.exr", "/s/take2.mov", "/s/take2.mov"),
        ("/s/v2.0/still.exr", "/s/v2.0/zgen/still_z.####.exr", "/s/v2.0/still.exr", "/s/v2.0/still.exr"),
        ("/s/100%/a b_.mp4", "/s/100%/zgen/a b__z.####.exr", "/s/100%/a b_.mp4", "/s/100%/a b_.mp4"),
    ],
)
def test_names(host, path, output, sequence, frame, monkeypatch):
    got = host("output", path, 7)
    assert got[1:] == [sequence, frame]
    if output:
        assert got[0] == output
        monkeypatch.setitem(sys.modules, "nuke", types.ModuleType("nuke"))
        monkeypatch.syspath_prepend(ROOT / "nuke")
        import zgen_nuke

        assert zgen_nuke.default_output(path).replace("%04d", "####") == output


def test_arguments_are_valid_for_zgen(host, tmp_path):
    parse = lambda: cli.build_parser().parse_args([x for x in host("args") if x])  # noqa: E731
    host.set(source=f"{D}/s/-p.1001.png", output=f"{D}/o/z.####.exr")
    a = parse()
    assert (Path(a.input), Path(a.output)) == (Path(f"{D}/s/-p.####.png"), Path(f"{D}/o/z.####.exr"))
    assert (a.mode, a.frames, a.no_refine) == ("relative", None, False)
    assert not a.ref_distance
    host.set(source=f"{D}/s/a.mov", startFrame=5, useRange=1, firstFrame=3, lastFrame=12, mode=1, focal=35.5, refDistance=3.25)
    host.set(refPoint=(960.5, 300), refFrame=2, matte=f"{D}/m/m.0001.exr", matteOffset=-4, refine=0, half=1, overwrite=1)
    host.set(cuts="auto", colorspace="ACEScg", allowMissing=1, size=700)
    a = parse()
    assert (a.start_frame, a.mode, a.focal_mm, a.sensor_mm, a.size) == (5, "metric", 35.5, 36, 700)
    assert (Path(a.matte), a.matte_offset, a.cuts, a.colorspace) == (Path(f"{D}/m/m.####.exr"), -4, "auto", "ACEScg")
    assert a.half and a.overwrite and a.allow_missing and a.no_refine
    words = host("args")
    assert "--frames=3-12" in words and "--ref-distance=2,960.5,300,3.25" in words
    host.set(focal=0, refDistance=0)
    assert "focal length" in host("args")[0]
    host.set(source="a.mov")
    assert "full path" in host("args")[0]


FAKE = """#!/bin/bash
echo "$LD_LIBRARY_PATH|$PYTHONHOME|$PYTHONPATH|$OCIO|$*" > "{log}"
trap 'echo term >> "{log}"; exit 143' TERM
if [ -n "$FAIL" ]; then echo "Error: 100% wrong"; exit 1; fi
for i in 0 50 100; do printf '\\rWriting: %3d%%|#| 1/2' $i >&2; sleep 0.2; done
if [ -n "$SLOW" ]; then for i in $(seq 100); do sleep 0.1; done; fi
echo end >> "{log}"
"""


FAKE_WINDOWS = """
import os, signal, sys, time
from zgenerator import system
log = open(sys.argv[1], "w")
def note(text): print(text, file=log, flush=True)
def term(*_): note("term"); os._exit(143)
signal.signal(signal.SIGTERM, term)
system.listen()
note("|".join(os.environ.get(k, "") for k in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH", "OCIO")) + "|" + " ".join(sys.argv[2:]))
if os.environ.get("FAIL"): print("Error: 100% wrong"); sys.exit(1)
for i in (0, 50, 100): print(f"\\rWriting: {i:3d}%|#| 1/2", end="", file=sys.stderr, flush=True); time.sleep(0.2)
for i in range(100 if os.environ.get("SLOW") else 0): time.sleep(0.1)
note("end")
"""


@pytest.fixture
def fake(tmp_path):
    if WIN:
        (tmp_path / "fake.py").write_text(FAKE_WINDOWS)
        for name in ("zgen", "zgen-queue"):
            (tmp_path / f"{name}.cmd").write_text(f'@"{sys.executable}" "{tmp_path}\\fake.py" "{tmp_path}\\{name}.log" %*\n')
        config = r"C:\host\Resources\OpenColorIO-Configs\aces\config.ocio"
        return dict(ZGEN_BIN=str(tmp_path / "zgen.cmd"), PYTHONHOME="C:/host", PYTHONPATH="C:/host", OCIO=config)
    for name in ("zgen", "zgen-queue"):
        f = tmp_path / name
        f.write_text(FAKE.format(log=tmp_path / f"{name}.log"))
        f.chmod(0o755)
    config = "/opt/host/Resources/OpenColorIO-Configs/aces/config.ocio"
    return dict(ZGEN_BIN=str(tmp_path / "zgen"), LD_LIBRARY_PATH="", PYTHONHOME="/host", PYTHONPATH="/host", OCIO=config)


def test_generate_progress_queue_and_environment(binary, fake, tmp_path):
    host = Host(binary, **fake)
    host.set(source=f"{D}/s/a.mov")
    assert host("click", "generate") == ["1", ""]
    first, last = (tmp_path / "zgen.log").read_text().splitlines()
    assert first.startswith(f"||||{D}/s/a.mov --output={D}/s/zgen/a_z.####.exr") and last == "end"
    assert host("get", "status")[0].startswith("Done")
    host("click", "queue")
    assert (tmp_path / "zgen-queue.log").read_text().startswith(f"||||add -- {D}/s/a.mov --output=")
    assert "queue" in host("get", "status")[0]
    host.close()


def test_cancel_and_errors(binary, fake, tmp_path):
    host = Host(binary, SLOW="1", **fake)
    host.set(source=f"{D}/s/a.mov")
    host("click", "generate", 3)
    assert (tmp_path / "zgen.log").read_text().splitlines()[1:] == ["term"]
    assert host("get", "status")[0].startswith("Cancelled")
    host.close()
    host = Host(binary, FAIL="1", **fake)
    assert "Choose" in host("click", "generate")[1]
    host.set(source=f"{D}/s/a.mov")
    assert host("click", "generate")[1] == "100% wrong"
    host.close()
    host = Host(binary, **{**fake, "ZGEN_BIN": "/nowhere/zgen"})
    host.set(source=f"{D}/s/a.mov")
    assert "/nowhere/zgen" in host("click", "generate")[1]
    host.close()


def test_names_with_accents_and_spaces(host, tmp_path):
    folder = tmp_path / "año 日本"
    exr(folder / "z.0001.exr", plane())
    host.set(output=folder / "z.####.exr")
    np.testing.assert_array_equal(host.render(tmp_path / "o")[2][..., 0], plane())


@pytest.mark.skipif(not WIN, reason="Windows only")
def test_windows_paths(host):
    host.set(source='"C:\\Users\\José\\a b.1001.png"')  # as copied from Explorer
    assert host("args")[:2] == ["C:/Users/José/a b.####.png", "--output=C:/Users/José/zgen/a b_z.####.exr"]
    host.set(source=r"\\server\shots\a.mov")
    assert host("args")[0] == "//server/shots/a.mov"


@pytest.mark.skipif(not MAC, reason="macOS only")
def test_build_script_macos(tmp_path):
    r = subprocess.run([ROOT / "ofx/build-macos.sh", tmp_path / "with space"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    plugin = tmp_path / "with space/ZGen.ofx.bundle/Contents/MacOS/ZGen.ofx"
    out = lambda *a: subprocess.run([*a, plugin], capture_output=True, text=True, check=True).stdout  # noqa: E731
    assert sorted(out("lipo", "-archs").split()) == ["arm64", "x86_64"]
    for arch in ("arm64", "x86_64"):
        assert sorted(out("nm", "-gUj", "-arch", arch).split()) == ["_OfxGetNumberOfPlugins", "_OfxGetPlugin"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_build_script(tmp_path):
    r = subprocess.run([ROOT / "ofx/build.sh", tmp_path / "with space"], capture_output=True, text=True)
    if r.returncode and ("zlib.h" in r.stderr or "libz.a" in r.stderr):
        pytest.skip("needs zlib1g-dev")
    assert r.returncode == 0 and not r.stderr, r.stderr
    contents = tmp_path / "with space/ZGen.ofx.bundle/Contents"
    plugin = contents / "Linux-x86-64/ZGen.ofx"
    assert (contents / "Resources/zgen_folder").read_text().strip() == str(ROOT / ".venv/bin")
    names = subprocess.run(["nm", "-D", "--defined-only", plugin], capture_output=True, text=True).stdout.split()[2::3]
    assert sorted(names) == ["OfxGetNumberOfPlugins", "OfxGetPlugin"]
    # The .deb is built on one system and used on older ones, and the hosts bring their own libstdc++.
    table = subprocess.run(["objdump", "-T", plugin], capture_output=True, text=True).stdout
    newest = lambda lib: max(tuple(map(int, v.split("."))) for v in re.findall(rf"\({lib}_([\d.]+)\)", table))  # noqa: E731
    assert newest("GLIBC") <= (2, 34)
    assert newest("GLIBCXX") <= (3, 4, 25)
