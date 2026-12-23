# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Local viewer: zgen-view shot.mov out/shot.####.exr"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import OpenImageIO as oiio
from tqdm import tqdm

from . import system
from .media import MediaError, open_clip

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>zgen</title><link rel="icon" href="data:,"><style>
body{margin:0;background:#1b1b1b;color:#ccc;font:14px system-ui;height:100vh;display:flex;flex-direction:column}
#v{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;touch-action:none}
canvas{max-width:100%;max-height:100%;cursor:ew-resize}
#c{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:10px 16px;background:#262626}
#f{flex:1;min-width:120px}output{min-width:90px;font-variant-numeric:tabular-nums}
button{background:#3a3a3a;color:#eee;border:0;border-radius:4px;padding:6px 14px}</style>
<div id="v"><canvas id="k"></canvas></div><div id="c"><button id="p">Play</button>
<input id="f" type="range" min="0" max="__LAST__" value="0" aria-label="Frame"><output id="o"></output>
<label>RGB / Z <input id="w" type="range" min="0" max="1" step="0.001" value="0.5"></label>
<button id="l"></button></div><script>
const F=__FRAMES__,fps=__FPS__,$=i=>document.getElementById(i),k=$('k'),x=k.getContext('2d'),C=new Map();
let a,b,timer=null,want=0;
// The port changes each time, so localStorage would forget it: cookies do not depend on the port.
const T={en:{play:'Play',pause:'Pause',frame:'Frame',other:'Español'},
 es:{play:'Reproducir',pause:'Pausa',frame:'Frame',other:'English'}};
let lang=(document.cookie.match(/zgen_lang=(en|es)/)||[])[1]||(navigator.language.startsWith('es')?'es':'en');
function speak(){document.documentElement.lang=lang;$('l').textContent=T[lang].other;
 $('p').textContent=timer?T[lang].pause:T[lang].play;$('f').setAttribute('aria-label',T[lang].frame)}
const load=u=>{if(!C.has(u)){const i=new Image();i.src=u;C.set(u,i.decode().then(()=>i));
 if(C.size>200)C.delete(C.keys().next().value)}return C.get(u)};
const pair=i=>Promise.all([load('/rgb/'+i),load('/z/'+i)]);
function draw(){if(!a)return;k.width=a.width;k.height=a.height;const s=Math.round(k.width*$('w').value);
 x.drawImage(b,0,0);if(s>0)x.drawImage(a,0,0,s,k.height,0,0,s,k.height);x.fillStyle='#fa0';x.fillRect(s-1,0,2,k.height)}
async function show(i){want=i;$('f').value=i;$('o').value=T[lang].frame+' '+F[i];const r=await pair(i);
 if(want!==i)return;[a,b]=r;draw();for(let j=1;j<6;j++)if(i+j<F.length)pair(i+j)}
const stop=()=>{clearTimeout(timer);timer=null;speak()};
async function tick(){const t=performance.now();await show((want+1)%F.length);
 if(timer)timer=setTimeout(tick,Math.max(0,1000/fps-(performance.now()-t)))}
const toggle=()=>{if(timer)stop();else{timer=setTimeout(tick,0);speak()}};
$('p').onclick=toggle;$('f').oninput=e=>{stop();show(+e.target.value)};$('w').oninput=draw;
const wipe=e=>{if(e.buttons){const r=k.getBoundingClientRect();
 $('w').value=(e.clientX-r.left)/r.width;draw()}};k.onpointerdown=wipe;k.onpointermove=wipe;
onkeydown=e=>{if(e.target.type==='range')return;if(e.key===' '&&e.target.tagName!=='BUTTON'){e.preventDefault();toggle()}
 const d={ArrowLeft:-1,ArrowRight:1}[e.key];if(d){stop();show(Math.min(F.length-1,Math.max(0,want+d)))}};
$('l').onclick=()=>{lang=lang==='es'?'en':'es';document.cookie='zgen_lang='+lang+';max-age=31536000;samesite=strict';speak()};
speak();show(0);</script></html>"""


def _small(img: np.ndarray, width: int = 1280) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def _read_z(path) -> tuple[np.ndarray, str]:
    buf = oiio.ImageBuf(str(path))
    names = list(buf.spec().channelnames)
    if buf.has_error or "Z" not in names:
        raise MediaError(f"{path} has no Z channel")
    c = names.index("Z")
    if not buf.read(0, 0, c, c + 1, True, oiio.FLOAT):
        raise MediaError(f"Could not read {path}: {buf.geterror() or 'damaged file'}")
    if buf.roi != buf.roi_full:  # EXR with overscan: compared against the display window
        buf = oiio.ImageBufAlgo.crop(buf, buf.roi_full)
    z = buf.get_pixels(oiio.FLOAT)[..., 0]
    if not np.isfinite(z).all():  # a Z from other software may have holes or an infinite background
        known = z[np.isfinite(z)]
        z = np.nan_to_num(z, nan=0.0, posinf=known.max() if known.size else 0.0, neginf=0.0)
    mode = buf.spec().getattribute("zgen:mode") or "relative"
    return _small(1.0 / np.maximum(z, 1e-6) if mode == "metric" else z), mode


def load_frames(source: str, z_pattern: str, start_frame: int = 1, colorspace: str = "auto"):
    """RGB JPEG and Z PNG (range common to the whole clip) per frame."""
    zclip = open_clip(z_pattern, allow_missing=True)
    clip = open_clip(source, colorspace, start_frame=start_frame, allow_missing=True)
    zfile = dict(zip(zclip.frames, zclip.files))
    common = [f for f in clip.frames if f in zfile]
    if not common:
        raise MediaError("RGB and Z share no frame numbers. Check --start-frame")
    with ThreadPoolExecutor(8) as pool:
        zs = list(tqdm(pool.map(lambda f: _read_z(zfile[f])[0], common), total=len(common), desc="Z"))
        lo, hi = min(float(z.min()) for z in zs), max(float(z.max()) for z in zs)

        def encode_z(z):
            g = (np.clip((z - lo) / max(hi - lo, 1e-9), 0, 1) * 255 + 0.5).astype(np.uint8)
            return cv2.imencode(".png", g)[1].tobytes()

        zpng = list(pool.map(encode_z, zs))
    rgb, wanted = [], set(common)
    to_display = clip.transform()
    for f, img in zip(clip.frames, tqdm(clip.read(), total=len(clip), desc="RGB")):
        if f in wanted:
            bgr = (to_display(_small(img)).permute(1, 2, 0).numpy()[..., ::-1] * 255 + 0.5).astype(np.uint8)
            rgb.append(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    num, _, den = clip.fps.partition("/")
    return common, rgb, zpng, float(num) / float(den or 1)


def make_server(frames, rgb, zpng, fps, port: int = 0) -> ThreadingHTTPServer:
    page = PAGE.replace("__FRAMES__", str(frames)).replace("__FPS__", str(fps))
    page = page.replace("__LAST__", str(len(frames) - 1)).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            kind, _, idx = self.path.strip("/").partition("/")
            data = {"rgb": rgb, "z": zpng}.get(kind)
            if self.path == "/":
                body, mime = page, "text/html; charset=utf-8"
            elif data and idx.isdecimal() and int(idx) < len(data):
                body, mime = data[int(idx)], "image/jpeg" if kind == "rgb" else "image/png"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)  # only reachable from this machine


def main(argv: list[str] | None = None) -> int:
    system.console()
    p = argparse.ArgumentParser(prog="zgen-view", description="Compares RGB and Z with a wipe.")
    p.add_argument("source", help="the same video or sequence that was processed")
    p.add_argument("z", help="zgen EXR pattern, e.g. out/shot.####.exr")
    p.add_argument("--start-frame", type=int, default=1, help="the same one used in zgen")
    p.add_argument("--colorspace", default="auto")
    p.add_argument("--port", type=int, default=0, choices=range(65536), metavar="N")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args(argv)
    try:
        server = make_server(*load_frames(a.source, a.z, a.start_frame, a.colorspace), port=a.port)
    except (MediaError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Viewer at {url} (Ctrl+C to close)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
