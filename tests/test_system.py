# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""What each operating system does in its own way. These run in the three of them."""

import os
import signal
import subprocess
import sys
import time

import pytest

from zgenerator import jobs, names, system


@pytest.mark.parametrize("path, pairs, expected", [
    ("/net/a/b.mov", [("/net", "/mnt")], "/mnt/a/b.mov"),
    ("/net", [("/net/", "/mnt/")], "/mnt/"),
    ("/network/b.mov", [("/net", "/mnt")], "/network/b.mov"),
    ("/a", [("/", "/mnt")], "/mnt/a"),
    ("/net/a/b.mov", [("/net", "Z:\\")], "Z:\\a\\b.mov"),
    ("/net/a/b.mov", [("/net", r"\\server\disk")], r"\\server\disk\a\b.mov"),
    (r"Z:\a\b.mov", [("Z:\\", "/net")], "/net/a/b.mov"),
    (r"z:\A\b.mov", [("Z:/a", "/net/")], "/net/b.mov"),
    (r"\\server\disk\a.mov", [(r"\\SERVER\disk", "Z:/")], r"Z:\a.mov"),
    (r"Z:\ab\c.mov", [(r"Z:\a", "/net")], r"Z:\ab\c.mov"),
    ("/net/a\\b.mov", [("/net", "/mnt")], "/mnt/a\\b.mov"),
])
def test_swap_start(path, pairs, expected):
    assert names.swap_start(path, pairs) == expected


def test_maps_of_the_environment(monkeypatch):
    for text, expected in (
        ("/a=/b:/c=/d", [("/a", "/b"), ("/c", "/d")]),
        (r"/a=Z:\b;/c=/d", [("/a", r"Z:\b"), ("/c", "/d")]),
        (r"Z:\b=/a:Y:\c=/d", [(r"Z:\b", "/a"), (r"Y:\c", "/d")]),
        ("Z:/b=/a", [("Z:/b", "/a")]),
    ):
        monkeypatch.setenv("ZGEN_QUEUE_MAP", text)
        assert jobs._maps([]) == expected
    with pytest.raises(jobs.QueueError):
        jobs._maps(["a=/b"])


def test_folders(monkeypatch):
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.delenv("XDG_DATA_HOME")
    for folder in (system.config_folder(), system.data_folder()):
        assert folder.is_absolute() and folder.name == "zgenerator"


def test_lock_and_replace(tmp_path):
    code = "import sys; from zgenerator import system; system.lock(open(sys.argv[1], 'a')); print('mine')"
    cmd = [sys.executable, "-c", code, str(tmp_path / "lock")]
    with open(tmp_path / "lock", "a") as f:
        system.lock(f)
        assert subprocess.run(cmd, capture_output=True).returncode
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    (tmp_path / "a").write_text("new")
    (tmp_path / "b").write_text("old")
    system.replace(tmp_path / "a", tmp_path / "b")
    assert system.read_text(tmp_path / "b") == "new"


def test_allocate(tmp_path):
    path = tmp_path / "big"
    size = (9 << 20) + 5
    with open(path, "wb") as f:
        f.write(b"header")
        f.truncate(size)
    system.allocate(path)
    data = path.read_bytes()
    assert len(data) == size and data[:6] == b"header" and not any(data[6:])
    if not system.WINDOWS:
        assert path.stat().st_blocks * 512 >= size - 4096


def test_identity():
    me = jobs.identity()
    assert me["machine"] and me["started"] and me == jobs.identity()
    p = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        assert system.started(p.pid)
        assert system.started(p.pid) != me["started"] or system.MAC  # macOS: whole seconds
    finally:
        p.communicate(b"\n")
    assert system.started(p.pid) == ""


CHILD = """
import signal, sys, time
from zgenerator import system
def stop(*_):
    print("saved", flush=True)
    sys.exit(7)
signal.signal(signal.SIGTERM, stop)
system.listen()
alive = system.end_with_parent()
print("ready", alive, flush=True)
while alive:
    time.sleep(0.05)
"""


def test_stop_a_child():
    stopper = system.Stopper()
    p = subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.PIPE, text=True,
                         env={**os.environ, **stopper.env}, **system.APART)
    assert p.stdout.readline() == "ready True\n"
    stopper.ask(p.terminate)
    assert p.communicate(timeout=20)[0] == "saved\n" and p.returncode == 7


def test_the_child_ends_with_its_parent(tmp_path):
    out = tmp_path / "out"
    parent = f"""
import os, subprocess, sys, time
env = {{**os.environ, "ZGEN_PARENT": str(os.getpid())}}
subprocess.Popen([sys.executable, "-c", {CHILD!r}], stdout=open({str(out)!r}, "w"), env=env)
time.sleep(60)
"""
    p = subprocess.Popen([sys.executable, "-c", parent])

    def wait_for(text):
        end = time.monotonic() + 20
        while time.monotonic() < end:
            if out.exists() and text in out.read_text():
                return True
            time.sleep(0.05)

    try:
        assert wait_for("ready True")
    finally:
        p.kill()
        p.wait()
    assert wait_for("saved")


@pytest.mark.skipif(system.WINDOWS, reason="signals")
def test_sigterm_is_a_plain_one():
    assert system.Stopper().env == {} and signal.SIGTERM == 15


def test_device(monkeypatch):
    import torch

    from zgenerator import models

    def have(cuda, mps):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    have(True, False)
    assert models.pick_device() == "cuda" and models.pick_device("cpu") == "cpu"
    have(False, True)
    assert models.pick_device() == "mps"
    with pytest.raises(RuntimeError, match="No CUDA GPU"):
        models.pick_device("cuda")
    have(False, False)
    with pytest.raises(RuntimeError, match="No supported GPU"):
        models.pick_device()


@pytest.mark.skipif(not system.MAC, reason="GPU of Apple")
def test_the_gpu_of_apple_gives_the_same_as_the_cpu():
    """Real networks with random weights: every operation, without downloading the models."""
    import numpy as np
    import torch

    from zgenerator import models, refine
    from zgenerator.media import DisplayTransform
    from zgenerator.vendor.video_depth_anything.video_depth import VideoDepthAnything

    if not torch.backends.mps.is_available():
        pytest.skip("no GPU in this computer")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (models.WINDOW, 70, 126, 3), dtype=np.uint8)
    net = VideoDepthAnything("vits", features=64, out_channels=[48, 96, 192, 384]).eval()
    metric = models.MetricNet().eval()
    x = torch.from_numpy(rng.random((70, 126), dtype=np.float32))
    guide = torch.from_numpy(rng.random((3, 200, 360), dtype=np.float32))
    plate = rng.integers(0, 65535, (200, 360, 3), dtype=np.uint16)
    out = {}
    for d in ("cpu", "mps"):
        depth = np.stack([z for _, z in models.infer_disparity(net.to(d), lambda i: rgb[i], models.WINDOW, d)])
        z, _ = models.infer_metric(metric.to(d), rgb[0], 100.0, d)
        up = refine.upscale(x.to(d), guide.to(d), (200, 360))
        color = [DisplayTransform(s, 0.5, d)(plate).cpu().numpy() for s in ("srgb", "ACEScg", "ARRI LogC4")]
        out[d] = [depth, z.cpu().numpy(), up.cpu().numpy(), *color]
    for a, b in zip(out["cpu"], out["mps"]):
        assert np.isfinite(b).all()
        assert np.abs(a - b).mean() <= 0.01 * max(np.ptp(a), 1e-6)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_visual_c_runtime_of_qt():
    """A clean Windows has no msvcp140.dll, and PyTorch does not load without it."""
    code = (
        "import ctypes, zgenerator\n"
        "k = ctypes.WinDLL('kernel32'); k.GetModuleHandleW.restype = ctypes.c_void_p\n"
        "k.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]\n"
        "path = ctypes.create_unicode_buffer(1000)\n"
        "k.GetModuleFileNameW(k.GetModuleHandleW('msvcp140.dll'), path, 1000); print(ascii(path.value))\n"
        "import torch\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "PySide6" in out
