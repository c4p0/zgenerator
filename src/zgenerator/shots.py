# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Detección de cortes: cada plano se procesa y normaliza por separado."""

from __future__ import annotations

import cv2
import numpy as np


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 = iguales. Combina diferencia de layout y de histograma."""
    layout = float(np.abs(a.astype(np.float32) - b).mean() / 255.0)
    hist = 0.0
    for c in range(3):
        ha = np.bincount(a[..., c].ravel() >> 4, minlength=16) / a[..., c].size
        hb = np.bincount(b[..., c].ravel() >> 4, minlength=16) / b[..., c].size
        hist += float(np.abs(ha - hb).sum()) / 6.0
    return 0.5 * layout + 0.5 * hist


def find_cuts(rgb, threshold: float = 0.2) -> list[int]:
    """Índices donde empieza un plano nuevo (sin incluir el 0)."""
    n = len(rgb)
    small = [cv2.resize(np.asarray(f), (64, 36), interpolation=cv2.INTER_AREA) for f in rgb]
    d = np.array([0.0] + [_distance(small[i - 1], small[i]) for i in range(1, n)])
    cuts = []
    for i in range(1, n):
        around = np.concatenate([d[max(1, i - 3) : i], d[i + 1 : i + 4]])
        base = float(np.median(around)) if len(around) else 0.0
        if d[i] < threshold or d[i] < 3.0 * base:
            continue  # sin salto, o movimiento rápido sostenido
        # Un flash vuelve a la imagen anterior; un corte no.
        before, after = small[max(0, i - 2)], small[min(n - 1, i + 1)]
        before2, after2 = small[i - 1], small[min(n - 1, i + 2)]
        if min(_distance(before, after), _distance(before2, after2)) < 0.5 * d[i]:
            continue
        cuts.append(i)
    return cuts


def to_shots(cuts: list[int], n: int) -> list[tuple[int, int]]:
    edges = [0, *cuts, n]
    return list(zip(edges[:-1], edges[1:]))
