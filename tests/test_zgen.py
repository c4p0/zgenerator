# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""I/O and logic tests. No GPU or weights needed: the network is replaced by a fake one."""

import os
import shutil
import subprocess
import sys

import numpy as np
import OpenImageIO as oiio
import pytest
import torch

from zgenerator import cli, media, models, pipeline, refine, shots, viewer

W, H = 160, 90


def write(path, img):
    spec = oiio.ImageSpec(img.shape[1], img.shape[0], img.shape[2], oiio.FLOAT)
    out = oiio.ImageOutput.create(str(path))
    assert out.open(str(path), spec) and out.write_image(img.astype(np.float32)) and out.close()


def read(path):
    b = oiio.ImageBuf(str(path))
    return b.get_pixels(oiio.FLOAT), b.spec()


def image(i, base=0.2):
    img = np.full((H, W, 3), base, np.float32)
    img[20:60, 10 + i : 50 + i] = (0.8, 0.5, 0.1)
    return img


@pytest.fixture
def seq(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    for i in range(40):
        write(d / f"p.{1001 + i}.exr", image(i))
    return d


class FakeNet(torch.nn.Module):
    """Disparity = normalized red channel, with a different scale in each window."""

    calls = 0

    def forward(self, x):
        FakeNet.calls += 1
        return (x[:, :, 0] + 3.0) * (1.0 + 0.5 * (FakeNet.calls % 3))


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    FakeNet.calls = 0
    monkeypatch.setattr(models, "load_vda", lambda device: FakeNet())


def run(seq, out, *args):
    return cli.main([str(seq), "-o", str(out), "--device", "cpu", "--size", "140", *args])


def test_sequence_numbering_size_and_format(seq, tmp_path):
    out = tmp_path / "out"
    assert run(seq / "p.####.exr", out / "z.######.exr") == 0
    assert sorted(p.name for p in out.iterdir()) == [f"z.{1001 + i:06d}.exr" for i in range(40)]
    for p in out.iterdir():
        px, spec = read(p)
        assert (spec.width, spec.height) == (W, H)
        assert list(spec.channelnames) == ["Z"] and spec.format == oiio.FLOAT
        assert np.isfinite(px).all() and px.min() >= 0 and px.max() <= 1


def test_windows_are_aligned(seq, tmp_path):
    """Despite the scale change between windows, the background stays stable over the whole shot."""
    assert run(seq, tmp_path / "o/z.####.exr") == 0
    bg = [read(p)[0][80, 150, 0] for p in sorted((tmp_path / "o").glob("*.exr"))]
    assert np.ptp(bg) < 1e-3


@pytest.mark.parametrize("n", [1, 2, 22, 23, 32, 33, 54, 55])
def test_every_frame_once(n):
    rgb = np.random.default_rng(0).integers(0, 255, (n, 14, 14, 3), np.uint8)
    got = [i for i, _ in models.infer_disparity(FakeNet(), lambda i: rgb[i], n, "cpu")]
    assert got == list(range(n))


def test_missing_frames(seq, tmp_path, capsys):
    (seq / "p.1005.exr").unlink()
    (seq / "p.1006.exr").unlink()
    assert run(seq, tmp_path / "o/z.####.exr") == 1
    assert "1005-1006" in capsys.readouterr().err
    assert run(seq, tmp_path / "o/z.####.exr", "--allow-missing") == 0
    assert not (tmp_path / "o/z.1005.exr").exists() and (tmp_path / "o/z.1007.exr").exists()


def test_resume_and_no_silent_overwrite(seq, tmp_path, capsys):
    out = tmp_path / "o/z.####.exr"
    assert run(seq, out) == 0
    keep, gone = tmp_path / "o/z.1001.exr", tmp_path / "o/z.1010.exr"
    stamp, before = keep.stat().st_mtime_ns, read(gone)[0]
    gone.unlink()
    assert run(seq, out) == 0
    assert keep.stat().st_mtime_ns == stamp
    np.testing.assert_allclose(read(gone)[0], before, atol=1e-5)
    assert run(seq, out, "--invert") == 1  # other parameters: neither mixes nor overwrites
    assert "--overwrite" in capsys.readouterr().err
    assert run(seq, out, "--invert", "--overwrite") == 0
    np.testing.assert_allclose(read(gone)[0], 1 - before, atol=1e-5)


def test_interrupted_run_resumes_from_cache(seq, tmp_path, monkeypatch):
    out = tmp_path / "o/z.####.exr"
    real = pipeline._render
    monkeypatch.setattr(pipeline, "_render", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    assert run(seq, out) == 130
    monkeypatch.setattr(pipeline, "_render", real)
    monkeypatch.setattr(models, "load_vda", lambda device: pytest.fail("must not recompute"))
    assert run(seq, out) == 0
    assert len(list((tmp_path / "o").glob("*.exr"))) == 40
    assert not (tmp_path / "o/.zgen_cache").exists()


@pytest.mark.parametrize("ext", ["exr", "png", "dpx", "tif", "jpg"])
def test_truncated_file_is_an_error(tmp_path, capsys, ext):
    noise = np.random.default_rng(0).random((H, W, 3)).astype(np.float32)
    for i in (1, 2):
        buf = oiio.ImageBuf(noise)
        assert buf.write(str(tmp_path / f"p.{i}.{ext}"), oiio.HALF if ext == "exr" else oiio.UINT8)
    bad = tmp_path / f"p.2.{ext}"
    bad.write_bytes(bad.read_bytes()[: bad.stat().st_size // 2])
    assert run(tmp_path / f"p.#.{ext}", tmp_path / "o/z.#.exr") == 1
    assert "p.2" in capsys.readouterr().err


def test_refuses_to_overwrite_input(seq, capsys):
    assert run(seq, seq / "p.####.exr", "--overwrite") == 1
    assert "input" in capsys.readouterr().err


def test_metric_needs_focal(seq, tmp_path, capsys):
    assert run(seq, tmp_path / "o/z.####.exr", "--mode", "metric") == 1
    assert "--focal-mm" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["metric", "inverse"])
def test_metric_modes(seq, tmp_path, monkeypatch, mode):
    monkeypatch.setattr(models, "load_metric", lambda device: torch.nn.Identity())

    def fake_metric(net, rgb, focal, device):
        assert focal == pytest.approx(28 / 36 * rgb.shape[1])
        x = models._normalize(rgb[None], device)[0, 0] + 3.0
        return 1 / (0.1 * x), torch.zeros_like(x, dtype=torch.bool)

    monkeypatch.setattr(models, "infer_metric", fake_metric)
    out = tmp_path / "o/z.####.exr"
    assert run(seq, out, "--mode", mode, "--focal-mm", "28", "--no-refine") == 0
    px = read(tmp_path / "o/z.1001.exr")[0]
    disp = (float(media.to_display(np.full((1, 1, 3), 0.2, np.float32), "linear")[0, 0, 0]) - 0.485) / 0.229 + 3.0
    want = 0.1 * disp
    assert px[80, 150, 0] == pytest.approx(want if mode == "inverse" else 1 / want, rel=0.02)


def test_fit_metric_ignores_sky_and_outliers():
    d = torch.linspace(0.1, 5, 40000).view(200, 200)
    z = 1 / (0.2 * d + 0.03)
    sky = torch.zeros_like(d, dtype=torch.bool)
    sky[:40] = True
    z[:40] = 5.0
    z[150:160] *= 3
    a, b, _ = models.fit_metric([d], [z], [sky])
    assert a == pytest.approx(0.2, rel=0.03) and b == pytest.approx(0.03, abs=0.01)


def test_cuts_ignore_flash_and_motion():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 120, (90, 160, 3), np.uint8)
    b = rng.integers(130, 255, (90, 160, 3), np.uint8)
    clip = [a] * 10 + [b] * 10
    assert shots.find_cuts(clip) == [10]
    flash = [a] * 10 + [np.full_like(a, 255)] + [a] * 10
    assert shots.find_cuts(flash) == []
    grad = np.tile(np.linspace(0, 255, 160, dtype=np.uint8)[None, :, None], (90, 1, 3))
    assert shots.find_cuts([np.roll(grad, 12 * i, 1) for i in range(20)]) == []


def test_upscale_stays_in_range_and_sharpens():
    d = torch.zeros(20, 30)
    d[:, 15:] = 1
    g = torch.zeros(3, 80, 120)
    g[:, :, 60:] = 1
    up = refine.upscale(d, g, (80, 120))
    assert up.min() >= 0 and up.max() <= 1
    assert up[:, :60].max() < 0.02 and up[:, 60:].min() > 0.98


def test_guide_gain_only_lifts_dark_shots():
    assert refine.guide_gain(np.full((5, 80, 80, 3), 230, np.uint8)) == 1.0
    assert refine.guide_gain(np.full((5, 80, 80, 3), 51, np.uint8)) == pytest.approx(4.0)
    assert refine.guide_gain(np.zeros((1, 80, 80, 3), np.uint8)) == 8.0


def test_color():
    x = np.float32([[[0.18, 0.18, 0.18], [50.0, np.nan, -1.0]]])
    y = media.to_display(x, "linear")
    assert y[0, 0, 0] == pytest.approx(0.461, abs=0.002)
    assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1
    grey = media.to_display(np.full((2, 2, 3), 0.18, np.float32), "ACEScg")
    np.testing.assert_allclose(grey, 0.461, atol=0.003)


def test_camera_log(monkeypatch):
    monkeypatch.delenv("OCIO", raising=False)
    name = media._resolve_colorspace("S-Log3 S-Gamut3.Cine", ".mov", None)
    # S-Log3 middle gray: 420/1023 -> 0.18 linear
    grey = media.to_display(np.full((2, 2, 3), 420 / 1023, np.float32), name)
    np.testing.assert_allclose(grey, 0.461, atol=0.005)


@pytest.mark.parametrize("cs", ["S-Log3 S-Gamut3.Cine", "ARRI LogC4", "V-Log V-Gamut", "ACEScg"])
def test_transform_matches_ocio(monkeypatch, cs):
    """The baked LUT or matrix against OCIO pixel by pixel, weighted towards shadows."""
    monkeypatch.delenv("OCIO", raising=False)
    x = np.random.default_rng(0).random((200, 200, 3)).astype(np.float32) ** 2
    t = media.DisplayTransform(cs)
    exact = media._ocio_to_linear(x.reshape(-1, 3), cs)
    exact = t._tone(torch.from_numpy(exact.copy())).clamp(0, 1).numpy().reshape(x.shape)
    err = np.abs(media.to_display(x, cs) - exact)
    assert t.kind == ("matrix" if cs == "ACEScg" else "curve")
    assert err.max() < 0.004


def test_uint16_matches_float():
    x = np.uint16([[[0, 32767, 32768], [65535, 1, 40000]]])
    np.testing.assert_allclose(
        media.to_display(x, "srgb"), x.astype(np.float32) / 65535, atol=1e-6
    )


def test_prefetch_propagates_errors_and_stops():
    def bad():
        yield 1
        raise media.MediaError("roto")

    with pytest.raises(media.MediaError, match="roto"):
        list(media.prefetch(bad()))
    closed = []

    def endless():
        try:
            while True:
                yield 0
        finally:
            closed.append(True)

    it = media.prefetch(endless())
    next(it)
    it.close()
    assert closed == [True]


def test_second_process_is_rejected(seq, tmp_path, capsys, monkeypatch):
    out = tmp_path / "o/z.####.exr"
    real = pipeline._process

    def nested(*a):
        monkeypatch.setattr(pipeline, "_process", real)
        assert run(seq, out) == 1
        assert "Another zgen" in capsys.readouterr().err
        real(*a)

    monkeypatch.setattr(pipeline, "_process", nested)
    assert run(seq, out) == 0
    assert not (tmp_path / "o/.zgen_cache").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
@pytest.mark.parametrize("rate", ["25", "24000/1001"])
def test_seek_is_frame_accurate(tmp_path, rate):
    v = tmp_path / "v.mov"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r={rate}:d=4"]
    subprocess.run([*cmd, "-c:v", "prores_ks", str(v)], check=True)
    clip = media.open_clip(str(v))
    whole = list(clip.read())
    assert clip.seekable and len(whole) == len(clip)
    for a in (2, 37, len(clip) - 2):
        part = list(media.open_clip(str(v), frame_range=(a, a + 2)).read())
        np.testing.assert_array_equal(np.stack(part), np.stack(whole[a - 1 : a + 2]))


def test_data_window(tmp_path):
    spec = oiio.ImageSpec(W - 20, H - 10, 3, oiio.FLOAT)
    spec.x, spec.y, spec.full_x, spec.full_y = 10, 5, 0, 0
    spec.full_width, spec.full_height = W, H
    p = tmp_path / "a.1.exr"
    out = oiio.ImageOutput.create(str(p))
    assert out.open(str(p), spec)
    assert out.write_image(np.ones((H - 10, W - 20, 3), np.float32)) and out.close()
    img = next(media.open_clip(str(p)).read())
    assert img.shape == (H, W, 3) and img[0, 0, 0] == 0 and img[20, 20, 0] > 0.9


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_video_range_and_preview(tmp_path):
    v = tmp_path / "v.mp4"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=25:d=2"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", str(v)], check=True)
    clip = media.open_clip(str(v), start_frame=1001)
    assert (len(clip), clip.frames[0], clip.fps) == (50, 1001, "25/1")
    whole = list(clip.read())
    part = media.open_clip(str(v), start_frame=1001, frame_range=(1011, 1015))
    np.testing.assert_array_equal(np.stack(list(part.read())), np.stack(whole[10:15]))
    mp4 = tmp_path / "prev/p.mp4"
    assert run(v, tmp_path / "o/z.####.exr", "--frames", "1-5", "--preview", str(mp4)) == 0
    assert len(list((tmp_path / "o").glob("*.exr"))) == 5
    assert len(media.open_clip(str(mp4))) == 5


def test_viewer(seq, tmp_path):
    import threading
    import urllib.error
    import urllib.request

    from zgenerator import viewer

    assert run(seq, tmp_path / "o/z.####.exr", "--frames", "1003-1006") == 0
    frames, rgb, z, fps = viewer.load_frames(str(seq), str(tmp_path / "o/z.####.exr"))
    assert frames == [1003, 1004, 1005, 1006] and len(rgb) == len(z) == 4
    srv = viewer.make_server(frames, rgb, z, fps)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    assert urllib.request.urlopen(base + "/z/3").read() == z[3]
    for bad in ("/z/4", "/z/-1", "/../etc/passwd"):
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + bad)
    srv.shutdown()


@pytest.fixture
def metric(monkeypatch):
    """Fake DA3: Z = 1/(0.1·x), proportional to the focal length like the real one."""
    monkeypatch.setattr(models, "load_metric", lambda device: torch.nn.Identity())

    def infer(net, rgb, focal, device):
        x = models._normalize(rgb[None], device)[0, 0] + 3.0
        return focal / 100 / (0.1 * x), torch.zeros_like(x, dtype=torch.bool)

    monkeypatch.setattr(models, "infer_metric", infer)


@pytest.mark.parametrize("focal", [[], ["--focal-mm", "28"], ["--focal-mm", "80"]])
def test_reference_distance(seq, tmp_path, metric, focal):
    out = tmp_path / "o/z.####.exr"
    # Square in rows 20-59 from the top; y=50 from the bottom falls inside.
    args = ["--mode", "metric", "--no-refine", "--ref-distance", "1010,40,50,7.5"]
    assert run(seq, out, *args, *focal) == 0
    z = read(tmp_path / "o/z.1010.exr")[0][H - 1 - 50, 40, 0]
    want = 7.5
    if focal:
        f = float(focal[1]) / 36
        want /= ((((40.5) / W - 0.5) ** 2 + ((50.5 - H / 2) / W) ** 2) / f**2 + 1) ** 0.5
    assert z == pytest.approx(want, rel=0.01)


@pytest.mark.parametrize(
    "args, message",
    [
        (["--mode", "metric", "--ref-distance", "5,1,1,2"], "is not in the processed range"),
        (["--mode", "metric", "--ref-distance", "1001,999,1,2"], "outside the image"),
        (["--ref-distance", "1001,1,1,2"], "only applies"),
        (["--mode", "metric", "--ref-distance", "1001,1,1,2", "--cuts", "1020"], "every shot"),
    ],
)
def test_reference_errors(seq, tmp_path, metric, capsys, args, message):
    assert run(seq, tmp_path / "o/z.####.exr", *args) == 1
    assert message in capsys.readouterr().err


def test_reference_syntax(seq, tmp_path):
    for bad in ("1,2,3", "1,2,3,0", "a,b,c,d", "1,2,3,nan"):
        with pytest.raises(SystemExit):
            run(seq, tmp_path / "o/z.####.exr", "--ref-distance", bad)


def write_mattes(folder, frames, channels=("R", "G", "B", "0")):
    folder.mkdir()
    for k, f in enumerate(frames):
        px = np.zeros((H, W, len(channels)), np.float32)
        px[20:60, 10 + k : 50 + k, -1] = 1
        spec = oiio.ImageSpec(W, H, len(channels), oiio.HALF)
        spec.channelnames = channels
        out = oiio.ImageOutput.create(str(folder / f"m.{f}.exr"))
        assert out.open(str(folder / f"m.{f}.exr"), spec) and out.write_image(px) and out.close()


def test_matte_channel_and_result(seq, tmp_path, capsys):
    write_mattes(tmp_path / "m", range(1001, 1041))
    assert run(seq, tmp_path / "o/z.####.exr", "--matte", str(tmp_path / "m")) == 0
    assert "channel '0'" in capsys.readouterr().out
    z = read(tmp_path / "o/z.1001.exr")[0][..., 0]
    assert z[40, 11] == pytest.approx(z[40, 30], abs=0.02)  # inner edge = subject
    assert z[40, 8] == pytest.approx(z[80, 150], abs=0.02)  # just outside = background


def test_matte_missing_frames(seq, tmp_path, capsys):
    write_mattes(tmp_path / "m", range(1001, 1031))
    assert run(seq, tmp_path / "o/z.####.exr", "--matte", str(tmp_path / "m")) == 1
    assert "1031-1040" in capsys.readouterr().err


def test_matte_removes_contaminated_border():
    """The model draws the subject 3 px smaller and with a ramp; the matte fixes it."""
    x = torch.arange(100.0)
    disp = ((x - 49) / 4).clamp(0, 1).expand(60, 100).clone()
    matte = (torch.arange(400) >= 200).float().expand(240, 400)
    up = refine.upscale_matted(disp, torch.zeros(3, 240, 400), matte, (240, 400))
    assert up[:, :199].max() < 0.1 and up[:, 201:].min() > 0.9
    for flat in (0.0, 1.0):  # no subject, or all subject
        out = refine.upscale_matted(
            disp, torch.zeros(3, 240, 400), torch.full((240, 400), flat), (240, 400)
        )
        assert torch.isfinite(out).all()


def test_matte_offset(seq, tmp_path):
    write_mattes(tmp_path / "m", range(0, 40))
    args = ["--matte", str(tmp_path / "m"), "--matte-offset", "-1001"]
    assert run(seq, tmp_path / "o/z.####.exr", *args) == 0


def write_rich(path, compression="piz", overscan=0):
    """EXR with layers, alpha, mixed types, metadata and a different data window."""
    names = ("R", "G", "B", "A", "diffuse.R", "mask")
    h, w = H + 2 * overscan, W + 2 * overscan
    if overscan == 0:
        h, w = H - 10, W - 20
    spec = oiio.ImageSpec(w, h, len(names), oiio.HALF)
    spec.channelnames = names
    spec.channelformats = tuple(oiio.TypeDesc(t) for t in [oiio.HALF] * 5 + [oiio.FLOAT])
    spec.x = spec.y = -overscan if overscan else 5
    spec.full_x = spec.full_y = 0
    spec.full_width, spec.full_height = W, H
    spec.attribute("compression", compression)
    spec.attribute("camera/lens", "35mm")
    px = np.random.default_rng(3).random((h, w, len(names))).astype(np.float32) * 4
    out = oiio.ImageOutput.create(str(path))
    assert out.open(str(path), spec) and out.write_image(px) and out.close()


@pytest.mark.parametrize("compression, overscan", [("piz", 0), ("piz", 8), ("dwaa:45", 0)])
def test_with_rgb_preserves_original(tmp_path, compression, overscan):
    src = tmp_path / "in"
    src.mkdir()
    for f in (1, 2):
        write_rich(src / f"p.{f}.exr", compression, overscan)
    assert run(src, tmp_path / "z/z.#.exr") == 0
    assert run(src, tmp_path / "o/z.#.exr", "--with-rgb") == 0
    a, sa = read(src / "p.2.exr")
    b, sb = read(tmp_path / "o/z.2.exr")
    z = read(tmp_path / "z/z.2.exr")[0][..., 0]
    names = list(sb.channelnames)
    assert set(names) == {*sa.channelnames, "Z"}
    for i, n in enumerate(sa.channelnames):
        np.testing.assert_array_equal(a[..., i], b[..., names.index(n)])
        assert sa.channelformat(i) == sb.channelformat(names.index(n))
    assert sb.channelformat(names.index("Z")) == oiio.FLOAT
    assert (sb.x, sb.y, sb.width, sb.full_width) == (sa.x, sa.y, sa.width, sa.full_width)
    assert sb.getattribute("camera/lens") == "35mm"
    # The same image pixel has the same Z in both files.
    assert b[40 - sb.y, 70 - sb.x, names.index("Z")] == pytest.approx(z[40, 70], abs=1e-6)


def test_with_rgb_from_integer_images(tmp_path, seq):
    src = tmp_path / "png"
    src.mkdir()
    px = np.random.default_rng(0).integers(0, 65535, (H, W, 3), np.uint16)
    assert oiio.ImageBuf(px).write(str(src / "p.1.png"))
    assert run(src, tmp_path / "o/z.#.exr", "--with-rgb", "--no-refine") == 0
    b, spec = read(tmp_path / "o/z.1.exr")
    assert list(spec.channelnames) == ["R", "G", "B", "Z"]
    np.testing.assert_allclose(b[..., :3], px / 65535, atol=5e-4)


def test_with_rgb_rejects_existing_z(tmp_path, capsys):
    d = tmp_path / "in"
    d.mkdir()
    spec = oiio.ImageSpec(W, H, 4, oiio.FLOAT)
    spec.channelnames = ("R", "G", "B", "Z")
    out = oiio.ImageOutput.create(str(d / "p.1.exr"))
    assert out.open(str(d / "p.1.exr"), spec)
    assert out.write_image(np.ones((H, W, 4), np.float32)) and out.close()
    assert run(d, tmp_path / "o/z.#.exr", "--with-rgb") == 1
    assert "already has a Z channel" in capsys.readouterr().err


# --- Audit -------------------------------------------------------------------------------------


def test_never_writes_over_inputs(seq, tmp_path, capsys):
    v = tmp_path / "v.mp4"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=25:d=0.2"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", str(v)], check=True)
    before = v.read_bytes()
    assert run(v, tmp_path / "o/z.####.exr", "--preview", str(v)) == 1
    assert "would overwrite" in capsys.readouterr().err
    assert v.read_bytes() == before
    assert run(seq, tmp_path / "o/z.####.exr", "--preview", str(seq / "p.1001.exr")) == 1
    assert "must be a video" in capsys.readouterr().err
    write_mattes(tmp_path / "m", range(1001, 1041))
    matte = str(tmp_path / "m/m.####.exr")
    assert run(seq, matte, "--matte", matte, "--overwrite") == 1
    assert "would overwrite" in capsys.readouterr().err


def test_interrupted_preview_is_redone(seq, tmp_path, monkeypatch):
    mp4 = tmp_path / "o/p.mp4"
    args = (seq, tmp_path / "o/z.####.exr", "--preview", str(mp4))
    real, calls = np.concatenate, []

    def stop(*a, **k):
        calls.append(1)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return real(*a, **k)

    original = pipeline._preview

    def interrupted(*a):
        with monkeypatch.context() as m:
            m.setattr(pipeline.np, "concatenate", stop)
            original(*a)

    monkeypatch.setattr(pipeline, "_preview", interrupted)
    assert run(*args) == 130
    assert not list((tmp_path / "o").glob("*.mp4")) and not list((tmp_path / "o").glob(".*.mp4"))
    monkeypatch.setattr(pipeline, "_preview", original)
    assert run(*args) == 0
    assert len(media.open_clip(str(mp4))) == 40


@pytest.mark.parametrize("size", [140, 505, 518, 700])
@pytest.mark.parametrize("wh", [(3840, 2160), (1080, 1920), (4096, 1716), (64, 64), (3000, 20)])
def test_model_size_is_multiple_of_patch(size, wh):
    w, h = models.model_size(*wh, size)
    assert w % 14 == h % 14 == 0 and min(w, h) >= 14


def test_exposure_applies_to_srgb():
    img = np.full((2, 2, 3), 0.4, np.float32)
    assert media.to_display(img, "srgb").max() == pytest.approx(0.4)
    linear = ((0.4 + 0.055) / 1.055) ** 2.4 * 2
    want = 1.055 * linear ** (1 / 2.4) - 0.055
    assert media.to_display(img, "srgb", 1.0).max() == pytest.approx(want, abs=1e-4)


def test_viewer_crops_overscan(tmp_path):
    from zgenerator.viewer import _read_z

    (tmp_path / "in").mkdir()
    write_rich(tmp_path / "in/p.1.exr", overscan=8)
    assert run(tmp_path / "in", tmp_path / "o/z.#.exr", "--with-rgb") == 0
    px, spec = read(tmp_path / "o/z.1.exr")
    want = px[8:-8, 8:-8, list(spec.channelnames).index("Z")]
    np.testing.assert_array_equal(_read_z(tmp_path / "o/z.1.exr")[0], want)


def test_matte_with_other_aspect(seq, tmp_path, capsys):
    (tmp_path / "m").mkdir()
    for f in range(1001, 1041):
        write(tmp_path / f"m/m.{f}.exr", np.pad(np.ones((40, 40, 1)), ((25, 25), (25, 25), (0, 0))))
    assert run(seq, tmp_path / "o/z.####.exr", "--matte", str(tmp_path / "m")) == 1
    assert "aspect ratio" in capsys.readouterr().err


def test_home_in_paths_and_start_frame(seq, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert run(seq, "~/o/z.####.exr", "--preview=~/o/p.mp4") == 0
    assert (tmp_path / "o/p.mp4").exists() and not (tmp_path / "~").exists()
    with pytest.raises(SystemExit):
        run(seq, "~/x.####.exr", "--start-frame=-3")


def test_download_failure_is_readable(monkeypatch):
    def fail(*a, **k):
        raise ValueError("no network")

    monkeypatch.setattr(models, "hf_hub_download", fail)
    with pytest.raises(RuntimeError, match="Internet"):
        models._weights("a/b", "c", "d")


def test_ocio_config_invalidates_cache(seq, monkeypatch):
    clip = media.open_clip(str(seq), "ACEScg")
    first = clip.fingerprint()
    monkeypatch.setenv("OCIO", "ocio://cg-config-latest")
    assert clip.fingerprint() != first


# --- Stress test -------------------------------------------------------------------------------


def test_full_disk_is_an_error_and_leaves_nothing(seq, tmp_path, monkeypatch, capsys):
    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pipeline.system, "allocate", full)
    assert run(seq, tmp_path / "o/z.####.exr") == 1
    assert "cache" in capsys.readouterr().err
    assert not list((tmp_path / "o").rglob("*"))


def test_out_of_vram_message(seq, tmp_path, monkeypatch, capsys):
    def load(device):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate...")

    monkeypatch.setattr(models, "load_vda", load)
    assert run(seq, tmp_path / "o/z.####.exr") == 1
    assert "The GPU ran out of memory" in capsys.readouterr().err


def test_matte_missing_and_empty(seq, tmp_path, capsys):
    assert run(seq, tmp_path / "o/z.####.exr", "--matte", str(tmp_path / "no.####.exr")) == 1
    assert "No mattes match" in capsys.readouterr().err
    (tmp_path / "m").mkdir()
    for f in range(1001, 1041):  # subject out of frame over the whole range
        write(tmp_path / f"m/m.{f}.exr", np.zeros((H, W, 1)))
    assert run(seq, tmp_path / "o/z.####.exr", "--matte", str(tmp_path / "m")) == 0


def test_video_ranges_and_subsets(tmp_path):
    v = tmp_path / "v.mp4"  # B-frames and long GOP: cannot seek
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=25:d=2"]
    subprocess.run([*cmd, "-c:v", "libx264", "-bf", "3", "-pix_fmt", "yuv420p", str(v)], check=True)
    whole = np.stack(list(media.open_clip(str(v)).read()))
    for a, b in ((1, 50), (31, 40), (50, 50), (45, 90)):
        part = media.open_clip(str(v), frame_range=(a, b))
        assert part.frames == list(range(a, min(b, 50) + 1))
        np.testing.assert_array_equal(np.stack(list(part.read())), whole[a - 1 : b])
    sub = media.open_clip(str(v), frame_range=(11, 40)).subset([5, 9])
    np.testing.assert_array_equal(np.stack(list(sub.read())), whole[15:20])


def test_resume_with_gaps(tmp_path):
    v = tmp_path / "v.mp4"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=25:d=1"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", str(v)], check=True)
    out = tmp_path / "o/z.####.exr"
    assert run(v, out, "--with-rgb") == 0
    before = {p: read(p)[0] for p in (tmp_path / "o").glob("*.exr")}
    for f in (4, 5, 17):
        (tmp_path / f"o/z.{f:04d}.exr").unlink()
    FakeNet.calls = 0  # the fake network changes scale on every call
    assert run(v, out, "--with-rgb") == 0
    for p, px in before.items():
        np.testing.assert_array_equal(read(p)[0], px)


@pytest.mark.parametrize("cs", ["ACEScg", "S-Log3 S-Gamut3.Cine", "linear"])
def test_bands_do_not_change_color(monkeypatch, cs):
    monkeypatch.delenv("OCIO", raising=False)
    img = np.random.default_rng(0).random((101, 40, 3)).astype(np.float32)
    whole = media.DisplayTransform(cs)
    whole.BAND = {"cpu": 9999}
    diff = (media.DisplayTransform(cs)(img) - whole(img)).abs().max()
    assert diff < 1e-6  # on the CPU, SIMD rounding depends on the block size


def test_damaged_video_warns(tmp_path, capsys):
    good, bad = tmp_path / "v.ts", tmp_path / "broken.ts"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=2"]
    subprocess.run([*cmd, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(good)], check=True)
    data = bytearray(good.read_bytes())
    for k in range(len(data) // 3, len(data) // 2, 97):
        data[k] ^= 0xFF
    bad.write_bytes(data)
    assert run(good, tmp_path / "a/z.####.exr") == 0
    assert "Warning" not in capsys.readouterr().err
    run(bad, tmp_path / "b/z.####.exr")
    assert capsys.readouterr().err.count("decoding errors") == 1


def test_bad_ocio_and_range_messages(seq, tmp_path, monkeypatch, capsys):
    v = tmp_path / "v.mp4"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=25:d=0.2"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", str(v)], check=True)
    assert run(v, tmp_path / "o/z.####.exr", "--start-frame", "1001", "--frames", "1-5") == 1
    assert "starts at frame 1001" in capsys.readouterr().err
    monkeypatch.setenv("OCIO", "/no/such.ocio")
    assert run(seq, tmp_path / "o/z.####.exr", "--colorspace", "ARRI LogC4") == 1
    assert "$OCIO" in capsys.readouterr().err
    assert run(seq, tmp_path / "o/z.####.exr") == 0  # linear: does not need OCIO


@pytest.mark.parametrize("extra", [(), ("--with-rgb",)])
def test_half_z(tmp_path, seq, extra):
    src = str(seq / "p.####.exr")
    assert run(src, tmp_path / "f/z.#.exr", "--frames", "1001-1003", *extra) == 0
    assert run(src, tmp_path / "h/z.#.exr", "--frames", "1001-1003", "--half", *extra) == 0
    a, sa = read(tmp_path / "f/z.1002.exr")
    b, sb = read(tmp_path / "h/z.1002.exr")
    i = list(sb.channelnames).index("Z")
    assert (sa.channelformat(i), sb.channelformat(i)) == (oiio.FLOAT, oiio.HALF)
    np.testing.assert_allclose(b[..., i], a[..., i], atol=2.5e-4)
    if extra:  # the source channels keep their type
        assert sb.channelformat(0) == sa.channelformat(0)
    # 16 and 32 bits are different results: they are not mixed when resuming.
    assert run(src, tmp_path / "h/z.#.exr", "--frames", "1001-1003", *extra) == 1


def test_half_rejects_what_it_cannot_store(tmp_path, seq, capsys):
    args = ("--half", "--mode", "metric", "--hfov", "50", "--max-distance", "70000")
    assert run(seq, tmp_path / "z.#.exr", *args) == 1
    assert "--half cannot store" in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
def test_rotated_video(tmp_path):
    """Phone footage: stored lying down, with a rotation that ffmpeg applies when decoding."""
    a, b = str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")
    ff = ["ffmpeg", "-v", "error", "-y"]
    subprocess.run([*ff, "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:d=0.2", a], check=True)
    new = subprocess.run([*ff, "-display_rotation", "90", "-i", a, "-c", "copy", b], capture_output=True)
    if new.returncode:  # before ffmpeg 6
        subprocess.run([*ff, "-i", a, "-c", "copy", "-metadata:s:v:0", "rotate=90", b], check=True)
    clip = media.open_clip(b)
    assert (clip.width, clip.height) == (H, W)
    assert next(iter(clip.read())).shape == (W, H, 3)


@pytest.mark.parametrize("damage", ["state", "list", "no disp", "no rgb", "short", "empty"])
def test_damaged_cache_starts_again(seq, tmp_path, damage):
    """Never a wrong Z in silence: the missing data used to be read as zeros."""
    out = tmp_path / "o"
    assert run(seq, out / "z.####.exr", "--keep-cache") == 0
    want = [read(p)[0] for p in sorted(out.glob("*.exr"))]
    cache = next((out / ".zgen_cache").iterdir())
    if damage == "state":
        (cache / "state.json").write_text("")
    elif damage == "list":
        (cache / "state.json").write_text("[1]")
    elif damage == "short":
        with open(cache / "disp.npy", "r+b") as f:
            f.truncate(5000)
    elif damage == "empty":
        (cache / "rgb.npy").write_bytes(b"")
    else:
        (cache / f"{damage[3:]}.npy").unlink()
    for p in out.glob("*.exr"):
        p.unlink()
    FakeNet.calls = 0
    assert run(seq, out / "z.####.exr") == 0
    assert all(np.array_equal(a, read(p)[0]) for a, p in zip(want, sorted(out.glob("*.exr"))))
    assert [p.suffix for p in out.iterdir()] == [".exr"] * 40


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
@pytest.mark.parametrize("cut", ["0.33", "0.5", "0.51"])
def test_trimmed_without_encoding(tmp_path, cut):
    """The container declares one more frame than it shows."""
    whole, part = tmp_path / "a.mov", tmp_path / "b.mov"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=25:d=2"]
    cmd += ["-f", "lavfi", "-i", "sine=d=2", "-c:v", "prores_ks", "-c:a", "aac"]
    subprocess.run([*cmd, str(whole)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-ss", cut, "-i", str(whole), "-t", "1", "-c", "copy", str(part)], check=True)
    clip = media.open_clip(str(part))
    frames = list(clip.read())
    assert len(frames) == len(clip)
    assert np.array_equal(next(clip.subset([7, 8]).read()), frames[7])
    assert media.open_clip(str(whole)).seekable


@pytest.mark.parametrize("value", ["nan", "inf", "2000", "x"])
def test_bad_exposure(seq, tmp_path, value):
    with pytest.raises(SystemExit) as e:
        run(seq, tmp_path / "o/z.####.exr", f"--exposure={value}")
    assert e.value.code == 2


def test_hidden_files_are_not_a_sequence(seq):
    (seq / "._p.1001.exr").write_bytes(b"x")
    assert len(media.open_clip(str(seq))) == 40


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux allows such names")
def test_name_that_is_not_utf8(tmp_path, capsys):
    folder = os.fsdecode(os.fsencode(tmp_path) + b"/caf\xe9")
    os.mkdir(folder)
    write(tmp_path / "a.1.exr", image(0))
    os.rename(tmp_path / "a.1.exr", f"{folder}/a.1.exr")
    assert run(folder, tmp_path / "o/z.####.exr") == 1
    assert "UTF-8" in capsys.readouterr().err


def test_viewer_with_holes_in_the_z(seq, tmp_path):
    z = np.full((H, W, 1), 0.5, np.float32)
    z[:10], z[0, 0], z[1, 1] = 0.1, np.nan, np.inf
    spec = oiio.ImageSpec(W, H, 1, oiio.FLOAT)
    spec.channelnames = ("Z",)
    buf = oiio.ImageBuf(spec)
    assert buf.set_pixels(oiio.ROI(), z) and buf.write(str(tmp_path / "z.1001.exr"))
    got, _ = viewer._read_z(tmp_path / "z.1001.exr")
    assert np.isfinite(got).all() and got.max() == 0.5


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
def test_avi_with_audio(tmp_path):
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=25:d=1"]
    cmd += ["-f", "lavfi", "-i", "sine=d=1", "-c:v", "mjpeg", str(tmp_path / "a.avi")]
    subprocess.run(cmd, check=True)
    clip = media.open_clip(str(tmp_path / "a.avi"))
    frames = list(clip.read())
    assert len(clip) == len(frames)
    assert np.array_equal(next(clip.subset([9, 10]).read()), frames[9])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
@pytest.mark.parametrize("rate", ["25", "24000/1001", "30000/1001", "60000/1001"])
def test_mxf_ranges(tmp_path, rate):
    """Its timestamps are whole frames: a range used to start one frame early."""
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=1280x720:r={rate}:d=1"]
    cmd += ["-c:v", "dnxhd", "-profile:v", "dnxhr_sq", "-pix_fmt", "yuv422p", str(tmp_path / "a.mxf")]
    subprocess.run(cmd, check=True)
    clip = media.open_clip(str(tmp_path / "a.mxf"))
    frames = [f[::8, ::8].copy() for f in clip.read()]
    assert clip.seekable
    for i in (1, 2, 7, 20):
        assert np.array_equal(next(clip.subset([i, i + 1]).read())[::8, ::8], frames[i])


def test_preview_format_is_checked_before_working(seq, tmp_path, capsys):
    assert run(seq, tmp_path / "o/z.####.exr", "--preview", str(tmp_path / "p.webm")) == 1
    assert "--preview" in capsys.readouterr().err and not (tmp_path / "o").exists()
