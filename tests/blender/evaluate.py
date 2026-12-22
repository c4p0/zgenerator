# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Compara contra el Z real de make_gt.py. Uso: evaluate.py CARPETA_GT [--sweep] [--exposure N] [--matte CARPETA_ID]"""
import sys, numpy as np, torch
import OpenImageIO as oiio
from pathlib import Path
from zgenerator import models as M, refine
from zgenerator.media import open_clip
from zgenerator.pipeline import _resize

gt_dir = Path(sys.argv[1])
ev = float(sys.argv[sys.argv.index("--exposure") + 1]) if "--exposure" in sys.argv else 0.0
clip = open_clip(str(gt_dir / "gt.####.exr"), exposure=ev)
W, H = M.model_size(clip.width, clip.height)
to_display = clip.transform("cuda")
G = [to_display(f) for f in clip.read()]
small = np.stack([(_resize(g, H, W).clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy() for g in G])
zs = []
for p in clip.files:
    b = oiio.ImageBuf(str(p)); zs.append(b.get_pixels(oiio.FLOAT)[..., list(b.spec().channelnames).index("ViewLayer.Depth.Z")])
Z = torch.from_numpy(np.stack(zs)).cuda()
valid = Z < 200; inv = torch.where(valid, 1 / Z.clamp_min(1e-3), torch.zeros_like(Z))

net = M.load_vda(); disp = torch.zeros(len(G), H, W).cuda()
for i, d in M.infer_disparity(net, lambda i: small[i], len(small)): disp[i] = torch.from_numpy(d).cuda()
ok = valid.clone()

# banda de 4 px alrededor de discontinuidades reales (salto > 10 % en Z)
def edges(z):
    p = torch.nn.functional.max_pool2d
    hi, lo = p(z[:, None], 3, 1, 1)[:, 0], -p(-z[:, None], 3, 1, 1)[:, 0]
    return p(((hi / lo) > 1.1).float()[:, None], 9, 1, 4)[:, 0] > 0
E = edges(Z.clamp_max(200)) & ok

def score(name, full):
    a, b = M.fit_affine(full[ok], inv[ok], Z[ok] ** 2)
    pred = (a * full + b).clamp_min(1e-3)
    rel = (1 / pred - Z).abs() / Z
    rat = torch.maximum(1 / pred / Z, pred * Z)
    # flicker: cambio temporal del error, solo donde el Z real casi no cambia
    still = ((Z[1:] / Z[:-1]).log().abs() < 0.03) & ok[1:] & ok[:-1] & ~E[1:] & ~E[:-1]
    r = torch.log(pred * Z)
    fl = (r[1:] - r[:-1]).abs()[still].mean()
    print(f"{name:34s} AbsRel {rel[ok].mean():.4f}  d1 {(rat[ok] < 1.25).float().mean():.4f}  borde {rel[E].mean():.4f}  flicker {fl:.5f}")

size = (clip.height, clip.width)
up = lambda **k: torch.stack([refine.upscale(d, g, size, **k) for d, g in zip(disp, G)])
score("bilineal", torch.stack([refine.upscale(d, None, size) for d in disp]))
score("JBU default", up())
gain = refine.guide_gain(small)
G = [g * gain for g in G]
if "--matte" in sys.argv:
    ids = sorted(Path(sys.argv[sys.argv.index("--matte") + 1]).glob("*.exr")); M_ = []
    for p in ids:
        b = oiio.ImageBuf(str(p)); M_.append(torch.from_numpy(b.get_pixels(oiio.FLOAT)[..., list(b.spec().channelnames).index("ViewLayer.IndexOB.X")]).cuda())
    print("matte cubre", round(float(torch.stack(M_).mean()), 3))
    # borde del matte: donde actúa
    mm = torch.stack(M_); pool = lambda x: torch.nn.functional.max_pool2d(x[:, None], 9, 1, 4)[:, 0]
    band = (pool(mm) - (1 - pool(1 - mm)) > 0) & E
    E = band; score("sin matte (borde del matte)", up())
    for m in (1, 2, 4, 6):
      for x in (0.1, 0.15, 0.3): score(f"con matte, margen {m} mezcla {x}", torch.stack([refine.upscale_matted(d, g, k, size, margin=m, mixed=x) for d, g, k in zip(disp, G, M_)]))
score(f"JBU con ganancia {gain:.2f}", up())
if "--sweep" in sys.argv:
    for r in (1, 2):
        for sc in (0.03, 0.06, 0.12):
            for ss in (0.7, 1.0): score(f"JBU r={r} color={sc} esp={ss}", up(radius=r, sigma_color=sc, sigma_space=ss))
del net; torch.cuda.empty_cache()
m = M.load_metric(); f = 28 / 36 * W
idx = np.linspace(0, len(G) - 1, 16).round().astype(int); zz, sk = zip(*[M.infer_metric(m, small[i], f) for i in idx])
s, o, err = M.fit_metric([disp[i] for i in idx], list(zz), list(sk))
full = up(); pred = 1 / (full * s + o).clamp_min(1e-3); rel = (pred - Z).abs() / Z
print(f"METRICO sin alinear: AbsRel {rel[ok].mean():.4f}, sesgo mediano Z/Zreal {(pred / Z)[ok].median():.3f}, desacuerdo {err:.3f}, escala {s:.4f} offset {o:.4f}")
print("DA3 solo, por frame: sesgo", [round(float((torch.nn.functional.interpolate(z[None, None], size=size, mode='bilinear')[0, 0] / Z[i])[ok[i]].median()), 3) for i, z in list(zip(idx, zz))[::3]])
