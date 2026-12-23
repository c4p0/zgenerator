# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Inference: Video Depth Anything Small (relative, stable) and DA3METRIC-LARGE (scale)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator

import numpy as np
import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache

VDA_REPO = "depth-anything/Video-Depth-Anything-Small"
VDA_REV = "256875362cff76724b920335dfb4b29dd611f66e"
VDA_FILE = "video_depth_anything_vits.pth"
DA3_FILE = "model.safetensors"
DA3_REPO = "depth-anything/DA3METRIC-LARGE"
DA3_REV = "4010e39f3634a45bc60553321fb49fb760bd594e"

# VDA model constants: 32-frame window with 10 context frames (2 keyframes + 8 overlap).
WINDOW, OVERLAP, BLEND = 32, 10, 8
KEYFRAMES = [0, 12, 24, 25, 26, 27, 28, 29, 30, 31]
STEP = WINDOW - OVERLAP
ANCHORS = OVERLAP - BLEND

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _weights(repo: str, name: str, rev: str) -> str:
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    try:
        return hf_hub_download(repo, name, revision=rev, local_files_only=True)
    except Exception:  # not in the local cache
        pass
    try:
        return hf_hub_download(repo, name, revision=rev)
    except Exception as e:  # no network, proxy, full disk...
        raise RuntimeError(
            f"Could not download the model {repo}. Internet access is needed the first time ({e})"
        ) from e


def downloaded(metric: bool) -> bool:
    """Whether the weights are already on disk."""
    files = [(VDA_REPO, VDA_FILE, VDA_REV)] + [(DA3_REPO, DA3_FILE, DA3_REV)] * metric
    return all(isinstance(try_to_load_from_cache(r, f, revision=v), str) for r, f, v in files)


def model_size(width: int, height: int, short_side: int = 518) -> tuple[int, int]:
    """Working size (w, h): multiples of 14, with the area limited to that of 16:9."""
    ratio = max(width, height) / min(width, height)
    if ratio > 1.78:
        short_side = short_side * 1.777 / ratio
    short_side = max(1, round(short_side / 14)) * 14
    scale = short_side / min(width, height)

    def snap(v: float) -> int:
        return max(short_side, round(v * scale / 14) * 14)

    return snap(width), snap(height)


def pick_device(requested: str = "auto") -> str:
    """The GPU of this computer: NVIDIA (cuda) or Apple (mps)."""
    have = {"cuda": torch.cuda.is_available, "mps": torch.backends.mps.is_available, "cpu": lambda: True}
    if requested != "auto":
        if not have[requested]():
            raise RuntimeError(f"No {requested.upper()} GPU available. Use --device cpu (much slower)")
        return requested
    for device in ("cuda", "mps"):
        if have[device]():
            return device
    raise RuntimeError("No supported GPU available. Use --device cpu (much slower)")


def free_gpu(device: str) -> None:
    if device != "cpu":
        getattr(torch, device).empty_cache()


def _normalize(rgb: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_vda(device: str = "cuda") -> torch.nn.Module:
    from .vendor.video_depth_anything.video_depth import VideoDepthAnything

    net = VideoDepthAnything("vits", features=64, out_channels=[48, 96, 192, 384])
    path = _weights(VDA_REPO, VDA_FILE, VDA_REV)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def fit_affine(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None):
    """Least squares y ≈ a·x + b, centered to avoid losing precision."""
    if x.device.type == "mps":  # it has no 64-bit floats
        x, y, w = x.cpu(), y.cpu(), None if w is None else w.cpu()
    x, y = x.double().flatten(), y.double().flatten()
    w = torch.ones_like(x) if w is None else w.double().flatten()
    s = w.sum()
    mx, my = (w * x).sum() / s, (w * y).sum() / s
    var = (w * (x - mx) ** 2).sum()
    if var <= 1e-12 * s:
        return 1.0, float(my - mx)
    a = (w * (x - mx) * (y - my)).sum() / var
    return float(a), float(my - a * mx)


@torch.inference_mode()
def infer_disparity(
    net: torch.nn.Module,
    get: Callable[[int], np.ndarray],
    n: int,
    device: str = "cuda",
) -> Iterator[tuple[int, np.ndarray]]:
    """Yields (index, HxW disparity) for a shot. Higher = nearer.

    Same algorithm as `infer_video_depth` in the original repo, but streaming: only one
    window is held in memory, whatever the length of the shot.
    """
    prev_input = None
    refs: torch.Tensor | None = None  # keyframes already aligned
    tail: torch.Tensor | None = None  # last BLEND frames, waiting to be blended
    ramp = torch.linspace(0, 1, BLEND, device=device).view(-1, 1, 1)

    for start in range(0, n, STEP):
        first = 0 if prev_input is None else OVERLAP
        batch = np.stack([get(min(start + i, n - 1)) for i in range(first, WINDOW)])
        x = _normalize(batch, device)
        if prev_input is not None:
            x = torch.cat([prev_input[KEYFRAMES], x])
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            d = net(x[None])[0].float()
        prev_input = x

        if tail is None:
            refs = d[KEYFRAMES[:ANCHORS]]
            ready, index = d[:-BLEND], 0
        else:
            a, b = fit_affine(d[:ANCHORS], refs)
            d = (d * a + b).clamp_min(0)
            blended = tail * (1 - ramp) + d[ANCHORS:OVERLAP] * ramp
            refs = torch.cat([refs[:1], d[KEYFRAMES[1:ANCHORS]]])
            ready, index = torch.cat([blended, d[OVERLAP:-BLEND]]), start + ANCHORS
        tail = d[-BLEND:]
        for k, frame in enumerate(ready.cpu().numpy()):
            if index + k < n:
                yield index + k, frame
        last = index + len(ready)
    for k, frame in enumerate(tail.cpu().numpy()):
        if last + k < n:
            yield last + k, frame


class MetricNet(torch.nn.Module):
    """Only the backbone and head of DA3METRIC-LARGE."""

    def __init__(self) -> None:
        super().__init__()
        from .vendor.depth_anything_3.dinov2.dinov2 import DinoV2
        from .vendor.depth_anything_3.dpt import DPT

        self.backbone = DinoV2("vitl", [4, 11, 17, 23], cat_token=False)
        self.head = DPT(1024, output_dim=1, features=256, out_channels=(256, 512, 1024, 1024))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = x.shape[-2:]
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
            feats, _ = self.backbone(x[None])
        feats = [tuple(t.float() for t in f) for f in feats]
        out = self.head(feats, h, w, patch_start_idx=0)
        return out["depth"][0], out["sky"][0]


def load_metric(device: str = "cuda") -> MetricNet:
    from safetensors.torch import load_file

    state = load_file(_weights(DA3_REPO, DA3_FILE, DA3_REV))
    net = MetricNet()
    net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    return net.to(device).eval()


@torch.inference_mode()
def infer_metric(net: MetricNet, rgb: np.ndarray, focal_px: float, device: str = "cuda"):
    """Z in meters and sky mask. `focal_px` is measured at the resolution of `rgb`."""
    depth, sky = net(_normalize(rgb[None], device))
    return depth[0].float() * focal_px / 300.0, sky[0] >= 0.3


def fit_metric(disp: list[torch.Tensor], z: list[torch.Tensor], sky: list[torch.Tensor]):
    """A single (scale, offset) per shot such that 1/Z ≈ scale·disparity + offset.

    Robust: Huber-style reweighting of the relative error, excluding the sky.
    """
    d, inv = [], []
    for di, zi, si in zip(disp, z, sky):
        ok = ~si & (zi > 1e-3) & torch.isfinite(zi)
        d.append(di[ok][::7])
        inv.append(1.0 / zi[ok][::7])
    x, y = torch.cat(d), torch.cat(inv)
    if x.numel() < 100:
        raise RuntimeError("Not enough valid pixels to estimate the metric scale")
    base = 1.0 / y.clamp_min(1e-3) ** 2  # relative error in 1/Z equals relative error in Z
    w = base
    for _ in range(20):
        a, b = fit_affine(x, y, w)
        r = ((a * x + b) - y).abs() / y.clamp_min(1e-3)
        k = 1.345 * 1.4826 * r.median().clamp_min(1e-4)
        w = base * (k / r.clamp_min(1e-9)).clamp_max(1.0)
    if a <= 0:
        raise RuntimeError("The metric fit is inconsistent (negative scale) in this shot")
    return a, b, float(r.median())
