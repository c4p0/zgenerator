# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Nodo ZGen: genera un canal Z del Read conectado, sin salir de Nuke.

Instalación, en ~/.nuke/init.py:
    nuke.pluginAddPath("/ruta/a/zgenerator/nuke")
"""

import os
import re
import subprocess
import threading

import nuke

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZGEN = os.environ.get("ZGEN_BIN") or os.path.join(ROOT, ".venv", "bin", "zgen")
MOVIES = (".mov", ".mp4", ".mkv", ".avi", ".mxf", ".webm", ".m4v", ".mpg", ".mpeg", ".ts")

# Nombres de la gestión de color propia de Nuke -> nombres de zgen (OCIO studio config).
NUKE_SPACES = {
    "linear": "linear",
    "srgb": "srgb",
    "rec709": "srgb",
    "gamma1.8": "srgb",
    "gamma2.2": "srgb",
    "gamma2.4": "srgb",
    "slog3": "S-Log3 S-Gamut3.Cine",
    "alexav3logc": "ARRI LogC3 (EI800)",
    "arrilogc4": "ARRI LogC4",
    "log3g10": "Log3G10 REDWideGamutRGB",
    "scene_linear": "acescg",
    "aces - acescg": "acescg",
    "acescg": "acescg",
}
# Peso de cada fase en la barra de progreso.
PHASES = {"Leyendo": (0, 20), "Depth": (20, 20), "Escribiendo": (40, 60)}

_known_spaces = None
_running = set()


class ZGenError(Exception):
    pass


def create():
    """Crea el nodo ZGen conectado al Read seleccionado."""
    selected = nuke.selectedNodes("Read")
    for n in nuke.selectedNodes():
        n.setSelected(False)
    node = nuke.nodes.NoOp(name=_free_name("ZGen"))
    node["tile_color"].setValue(0x4A6FA5FF)

    def add(knob, tip="", newline=True):
        if newline:
            knob.setFlag(nuke.STARTLINE)
        else:
            knob.clearFlag(nuke.STARTLINE)
        if tip:
            knob.setTooltip(tip)
        node.addKnob(knob)
        return knob

    add(nuke.Tab_Knob("zgen", "ZGen"))
    add(nuke.File_Knob("z_output", "salida"), "Patrón EXR. Vacío: carpeta 'zgen' junto al original")
    add(nuke.Int_Knob("z_first", "frames"))
    add(nuke.Int_Knob("z_last", "a"), newline=False)
    add(
        nuke.Enumeration_Knob("z_mode", "modo", ["relative", "inverse", "metric"]),
        "relative: 0-1, 1=cerca (ZDefocus: far=0)\ninverse: 1/metros (ZDefocus: far=0)\n"
        "metric: metros (ZDefocus: depth)",
    )
    add(
        nuke.Boolean_Knob("z_rgb", "incluir canales originales"),
        "Un solo EXR con el original y Z. Si no, solo Z, unido con un Copy",
    )
    add(nuke.Text_Knob("z_d1", "cámara (metric e inverse)"))
    add(nuke.Double_Knob("z_focal", "focal mm"), "0 = desconocida").setRange(0, 200)
    add(nuke.Double_Knob("z_sensor", "ancho sensor mm")).setRange(5, 60)
    node["z_sensor"].setValue(36)
    add(nuke.XY_Knob("z_point", "punto medido"), "Píxel cuya distancia a cámara conoces")
    add(nuke.Double_Knob("z_distance", "distancia m"), "0 = sin medida").setRange(0, 50)
    add(nuke.Int_Knob("z_ref_frame", "en el frame"))
    here = "nuke.thisNode()['z_ref_frame'].setValue(nuke.frame())"
    add(nuke.PyScript_Knob("z_here", "frame actual", here), newline=False)
    add(nuke.Text_Knob("z_d2", "avanzado"))
    add(
        nuke.String_Knob("z_colorspace", "colorspace"),
        "Vacío: el del Read, si lo elegiste a mano; si no, automático",
    )
    add(nuke.String_Knob("z_cuts", "cortes"), "auto, none o frames separados por comas")
    node["z_cuts"].setValue("none")
    add(nuke.Int_Knob("z_matte_offset", "offset del matte"), "Frame del matte menos frame del plano")
    add(nuke.Boolean_Knob("z_overwrite", "reemplazar EXR existentes"))
    add(nuke.Text_Knob("z_d3", ""))
    add(nuke.PyScript_Knob("z_go", "Generar Z", "import zgen_nuke\nzgen_nuke.generate(nuke.thisNode())"))
    add(nuke.Text_Knob("z_help", "", "Conecta el Read del plano. Matte opcional: nómbralo abajo."))
    add(nuke.String_Knob("z_matte", "Read del matte"), "Nombre del nodo Read, p. ej. Read2")

    if selected:
        read = selected[0]
        node.setInput(0, read)
        node.setXYpos(read.xpos(), read.ypos() + 100)
        node["z_first"].setValue(int(read["first"].value()))
        node["z_last"].setValue(int(read["last"].value()))
        node["z_ref_frame"].setValue(int(read["first"].value()))
        node["z_point"].setValue([read.width() / 2, read.height() / 2])
        if len(selected) > 1:
            node["z_matte"].setValue(selected[1].name())
    if nuke.GUI:
        node.showControlPanel()
    return node


def _free_name(base):
    i = 1
    while nuke.exists(f"{base}{i}"):
        i += 1
    return f"{base}{i}"


def _source_read(node):
    read = node.input(0)
    while read is not None and read.Class() == "Dot":
        read = read.input(0)
    if read is None or read.Class() != "Read":
        raise ZGenError("Conecta el nodo ZGen directamente a un Read: zgen procesa el archivo original")
    if str(read["frame"].value()).strip():
        raise ZGenError(f"{read.name()} tiene un offset en 'frame'. Quítalo o usa un TimeOffset después")
    return read


def _path(read):
    path = nuke.filename(read)
    if not path:
        raise ZGenError(f"{read.name()} no tiene archivo")
    return path


def _read_colorspace(read):
    """El colorspace del Read solo si se eligió a mano: el automático de Nuke no es fiable en log."""
    value = str(read["colorspace"].value())
    if read["raw"].value() or value.startswith("default"):
        return None
    return value


def default_output(path):
    folder, name = os.path.split(path)
    stem = re.sub(r"[._]?(%0?\d*d|#+)$", "", os.path.splitext(name)[0])
    return f"{folder}/zgen/{stem}_z.%04d.exr"


def build_command(node):
    """Argumentos de zgen y datos del resultado. Lanza ZGenError si falta algo."""
    if not os.path.exists(ZGEN):
        raise ZGenError(f"No encuentro {ZGEN}. Ejecuta 'uv sync' en {ROOT}")
    read = _source_read(node)
    path = _path(read)
    first, last = int(node["z_first"].value()), int(node["z_last"].value())
    # Sin evaluate(): cambiaría #### por el frame actual. Solo se resuelven expresiones TCL.
    output = node["z_output"].value() or default_output(path)
    if "[" in output:
        output = nuke.tcl("subst", output)
    mode = node["z_mode"].value()
    args = [path, "-o", output, "--mode", mode, "--frames", f"{first}-{last}"]
    if path.lower().endswith(MOVIES):
        args += ["--start-frame", str(int(read["origfirst"].value()))]
    if mode != "relative":
        if node["z_focal"].value() > 0:
            args += ["--focal-mm", str(node["z_focal"].value())]
            args += ["--sensor-mm", str(node["z_sensor"].value())]
        if node["z_distance"].value() > 0:
            x, y = node["z_point"].value()
            ref = (int(node["z_ref_frame"].value()), x, y, node["z_distance"].value())
            args += ["--ref-distance", "{},{:.2f},{:.2f},{}".format(*ref)]
        if node["z_focal"].value() <= 0 and node["z_distance"].value() <= 0:
            raise ZGenError(f"El modo {mode} necesita la focal o una distancia medida")
    args += ["--cuts", node["z_cuts"].value() or "none"]
    if node["z_rgb"].value():
        args.append("--with-rgb")
    if node["z_overwrite"].value():
        args.append("--overwrite")
    matte = node["z_matte"].value().strip()
    if matte:
        matte_read = nuke.toNode(matte)
        if matte_read is None or matte_read.Class() != "Read":
            raise ZGenError(f"No hay un Read llamado '{matte}' para el matte")
        args += ["--matte", _path(matte_read)]
        args += ["--matte-offset", str(int(node["z_matte_offset"].value()))]
    colorspace = node["z_colorspace"].value().strip() or _read_colorspace(read)
    info = {
        "node": node.name(),
        "read": read.name(),
        "output": output,
        "first": first,
        "last": last,
        "rgb": node["z_rgb"].value(),
        "colorspace": colorspace,
    }
    return args, info


def _environment():
    """Sin las librerías ni el Python de Nuke, que romperían los de zgen."""
    env = dict(os.environ)
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"):
        env.pop(name, None)
    return env


def _resolve_colorspace(name):
    global _known_spaces
    if not name:
        return "auto"
    mapped = NUKE_SPACES.get(name.lower())
    if mapped:
        return mapped
    if _known_spaces is None:
        res = subprocess.run(
            [ZGEN, "--list-colorspaces"], capture_output=True, text=True, env=_environment()
        )
        _known_spaces = set(res.stdout.splitlines())
    if name in _known_spaces:
        return name
    raise ZGenError(
        f"zgen no conoce el colorspace '{name}'. Escribe uno en 'colorspace' (o 'auto'). "
        "Lista: zgen --list-colorspaces"
    )


def _execute(args, info, progress=None):
    """Corre zgen. progress(porcentaje, texto) devuelve False para cancelar."""
    cmd = [ZGEN, *args, "--colorspace", _resolve_colorspace(info["colorspace"])]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=_environment(),
        start_new_session=True,
    )
    # La cancelación se vigila aparte: zgen puede pasar segundos sin escribir nada.
    done, cancelled, state = threading.Event(), threading.Event(), [0, "Cargando"]

    def watch():
        while not done.wait(0.2):
            if progress and not progress(*state):
                cancelled.set()
                proc.terminate()
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    text = ""
    try:
        while True:
            chunk = proc.stdout.read1(4096)
            if not chunk:
                break
            text = (text + chunk.decode("utf-8", "replace"))[-8000:]
            found = re.findall(r"(\w+):\s+(\d+)%\|", text)
            if found and found[-1][0] in PHASES:
                start, span = PHASES[found[-1][0]]
                state[:] = [int(start + span * int(found[-1][1]) / 100), found[-1][0]]
        code = proc.wait()
    finally:
        done.set()
        watcher.join()
    if cancelled.is_set():
        return False
    if code != 0:
        errors = [ln for ln in re.split(r"[\r\n]+", text) if ln.startswith("Error:")]
        raise ZGenError(errors[-1] if errors else text[-1500:] or f"zgen terminó con código {code}")
    return True


def _load_result(info):
    """Read del resultado y, si solo tiene Z, un Copy que lo une al plano."""
    source = nuke.toNode(info["read"])
    node = nuke.toNode(info["node"])
    anchor = node or source
    label = "zgen_" + info["node"]
    result = nuke.toNode(label)
    if result is not None and result.Class() == "Read":
        result["file"].setValue(info["output"])
        result["reload"].execute()
    else:
        result = nuke.nodes.Read(name=label, file=info["output"])
        if anchor:
            result.setXYpos(anchor.xpos() + 150, anchor.ypos())
        if source and not info["rgb"]:
            copy = nuke.nodes.Copy(from0="depth.Z", to0="depth.Z")
            copy.setInput(0, source)
            copy.setInput(1, result)
            copy.setXYpos(anchor.xpos() + 150, anchor.ypos() + 120)
    for name in ("first", "origfirst"):
        result[name].setValue(info["first"])
    for name in ("last", "origlast"):
        result[name].setValue(info["last"])
    if info["rgb"] and source:
        # Mismos valores que el original: se interpreta con su mismo colorspace.
        result["raw"].setValue(source["raw"].value())
        value = str(source["colorspace"].value())
        match = re.match(r"default \((.+)\)$", value)
        name = match.group(1) if match else value
        if name in result["colorspace"].values():
            result["colorspace"].setValue(name)
    else:
        result["raw"].setValue(True)
    return result


def generate(node, wait=False):
    """Botón 'Generar Z'. Con wait=True bloquea y devuelve el Read (scripts y nuke -t)."""
    try:
        args, info = build_command(node)
        if wait:
            _execute(args, info)
            return _load_result(info)
        if info["output"] in _running:
            raise ZGenError("Ya se está generando esa salida")
    except ZGenError as e:
        if wait or not nuke.GUI:
            raise
        nuke.message(str(e))
        return None
    _running.add(info["output"])
    threading.Thread(target=_background, args=(args, info), daemon=True).start()
    return None


def _background(args, info):
    task = nuke.ProgressTask("ZGen: " + info["node"])

    def progress(percent, text):
        task.setMessage(text)
        task.setProgress(percent)
        return not task.isCancelled()

    try:
        if _execute(args, info, progress):
            nuke.executeInMainThread(_load_result, args=(info,))
    except Exception as e:  # el hilo no tiene a quién propagarlo
        nuke.executeInMainThread(nuke.message, args=(f"ZGen: {e}",))
    finally:
        _running.discard(info["output"])
        del task
