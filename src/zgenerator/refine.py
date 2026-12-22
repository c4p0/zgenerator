# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Upscale de la disparidad a resolución original, guiado por la imagen."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


@torch.inference_mode()
def upscale(
    disp: torch.Tensor,
    guide: torch.Tensor | None,
    size: tuple[int, int],
    radius: int = 2,
    sigma_color: float = 0.06,
    sigma_space: float = 1.0,
) -> torch.Tensor:
    """Joint bilateral upsampling. disp: HxW; guide: 3xH'xW' en [0,1]; size: (H', W').

    Cada píxel es un promedio de vecinos de baja resolución con color parecido, así que nunca
    sale del rango local: no crea halos ni copia textura como relieve.
    """
    h, w = size
    lo_h, lo_w = disp.shape
    base = F.interpolate(disp[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    if guide is None:
        return base
    lo_guide = F.interpolate(guide[None], size=(lo_h, lo_w), mode="area")[0]

    dev = disp.device
    # El color solo decide pesos: en GPU basta fp16 y es bastante más rápido.
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    k = 1 / (math.sqrt(2) * sigma_color)
    guide, lo_guide = (guide * k).to(dtype), (lo_guide * k).to(dtype)

    ys = (torch.arange(h, device=dev) + 0.5) * lo_h / h - 0.5
    xs = (torch.arange(w, device=dev) + 0.5) * lo_w / w - 0.5
    y0, x0 = ys.round().long(), xs.round().long()

    # Por bandas: mismo resultado, pero los temporales caben mejor en la cache de la GPU.
    band = 540 if dev.type == "cuda" else h
    rows = [slice(a, a + band) for a in range(0, h, band)]
    num = torch.zeros(size, device=dev)
    den = torch.zeros(size, device=dev)
    for dx in range(-radius, radius + 1):
        xi = (x0 + dx).clamp(0, lo_w - 1)
        wx = torch.exp(-((x0 + dx - xs) ** 2) / (2 * sigma_space**2))
        d_col, g_col = disp.index_select(1, xi), lo_guide.index_select(2, xi)
        for dy in range(-radius, radius + 1):
            yi = (y0 + dy).clamp(0, lo_h - 1)
            wy = torch.exp(-((y0 + dy - ys) ** 2) / (2 * sigma_space**2))
            for s in rows:
                diff = g_col.index_select(1, yi[s]).sub_(guide[:, s]).square_().sum(0)
                weight = torch.exp_(diff.neg_()).float().mul_(wx).mul_(wy[s, None])
                den[s] += weight
                num[s].addcmul_(weight, d_col.index_select(0, yi[s]))
    # Sin vecinos de color parecido (p. ej. detalle subpíxel) se usa el bilineal.
    eps = 1e-3
    return (num + eps * base) / (den + eps)


def guide_gain(rgb: np.ndarray, target: float = 0.8, limit: float = 8.0) -> float:
    """Ganancia de la guía para un plano (frames uint8). Constante, para no crear flicker.

    En planos oscuros todos los colores se parecen y el refinado no distinguiría los bordes.
    """
    step = max(1, len(rgb) // 24)
    white = float(np.percentile(np.asarray(rgb[::step, ::8, ::8]).max(-1), 99)) / 255
    return float(np.clip(target / max(white, 1e-3), 1.0, limit))


def _dilate(mask: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0


def _fill(value: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Rellena lo no válido con lo válido más cercano, suavemente (push-pull)."""
    v, w = [(value * valid)[None, None]], [valid.float()[None, None]]
    while max(v[-1].shape[-2:]) > 1:
        pool = lambda x: F.avg_pool2d(x, 2, ceil_mode=True, count_include_pad=False)  # noqa: E731
        weight = pool(w[-1])
        full = (weight * 4).clamp_max(1)
        v.append(pool(v[-1]) / weight.clamp_min(1e-6) * full)
        w.append(full)
    out = v[-1] / w[-1].clamp_min(1e-6)
    for vi, wi in zip(v[-2::-1], w[-2::-1]):
        up = F.interpolate(out, size=vi.shape[-2:], mode="bilinear", align_corners=False)
        out = vi + (1 - wi) * up
    return out[0, 0]


@torch.inference_mode()
def upscale_matted(
    disp: torch.Tensor,
    guide: torch.Tensor,
    matte: torch.Tensor,
    size: tuple[int, int],
    margin: int = 4,
    thin: int = 6,
    mixed: float = 0.15,
) -> torch.Tensor:
    """Como `upscale`, pero el borde del sujeto lo pone el matte (HxW en [0,1], 1 = sujeto).

    Cerca del borde la disparidad del modelo mezcla sujeto y fondo. Esos píxeles se descartan,
    cada lado se completa desde su interior y las dos capas se componen con el matte.
    """
    lo = F.interpolate(matte[None, None], size=disp.shape, mode="area")[0, 0]
    sides = (lo > 0.95, lo < 0.05)
    if not (sides[0].any() and sides[1].any()):
        return upscale(disp, guide, size)
    cores = []
    for inside in sides:
        core = ~_dilate(~inside, margin)
        # Partes finas sin interior (dedos, cables): se conserva lo que dijo el modelo.
        cores.append(core | (inside & ~_dilate(core, thin + margin)))
    fills = [_fill(disp, c) for c in cores]
    layers = []
    for inside, core, own, other in zip(sides, cores, fills, reversed(fills)):
        # Dentro del margen solo se descarta lo que se desvía hacia el valor del otro lado.
        gap = other - own
        drift = (disp - own) * gap.sign() / gap.abs().clamp_min(1e-6)
        valid = core | (inside & (drift < mixed))
        layers.append(upscale(_fill(disp, valid), guide, size))
    fg, bg = layers
    # Un Z intermedio no pertenece a ninguna superficie: se estrecha la transición del matte.
    alpha = ((matte - 0.25) / 0.5).clamp(0, 1)
    return bg + (fg - bg) * alpha * alpha * (3 - 2 * alpha)
