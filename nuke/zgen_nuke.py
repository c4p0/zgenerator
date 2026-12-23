# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""ZGen node: generates a Z channel from the connected Read without leaving Nuke.

Installation, in ~/.nuke/init.py:
    nuke.pluginAddPath("/path/to/zgenerator/nuke")
"""

import importlib.util
import os
import re
import subprocess
import threading

import nuke

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "zgen_system", os.path.join(ROOT, "src", "zgenerator", "system.py")
)
system = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(system)


def _find_zgen():
    if os.environ.get("ZGEN_BIN"):
        return os.environ["ZGEN_BIN"]
    if ROOT == "/usr/lib/zgenerator":  # installed from the .deb
        return "/usr/bin/zgen"
    name = "zgen.exe" if system.WINDOWS else "zgen"
    installed = os.path.join(ROOT, "bin", name)  # by the installer for Windows or the app for macOS
    if os.path.exists(installed):
        return installed
    return os.path.join(ROOT, ".venv", "Scripts" if system.WINDOWS else "bin", name)


ZGEN = _find_zgen()
ZGEN_QUEUE = os.path.join(os.path.dirname(ZGEN), "zgen-queue" + os.path.splitext(ZGEN)[1])
MOVIES = (".mov", ".mp4", ".mkv", ".avi", ".mxf", ".webm", ".m4v", ".mpg", ".mpeg", ".ts")

# Names from Nuke's own color management -> zgen names (OCIO studio config).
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
# Weight of each phase in the progress bar.
PHASES = {"Reading": (0, 20), "Depth": (20, 20), "Writing": (40, 60)}

_known_spaces = None
_running = set()


class ZGenError(Exception):
    pass


def create():
    """Creates the ZGen node connected to the selected Read."""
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
    add(nuke.File_Knob("z_output", "output"), "EXR pattern. Empty: 'zgen' folder next to the source")
    add(nuke.Int_Knob("z_first", "frames"))
    add(nuke.Int_Knob("z_last", "to"), newline=False)
    add(
        nuke.Enumeration_Knob("z_mode", "mode", ["relative", "inverse", "metric"]),
        "relative: 0-1, 1=near (ZDefocus: far=0)\ninverse: 1/meters (ZDefocus: far=0)\n"
        "metric: meters (ZDefocus: depth)",
    )
    add(
        nuke.Boolean_Knob("z_rgb", "include original channels"),
        "A single EXR with the source and Z. Otherwise Z only, joined with a Copy",
    )
    add(
        nuke.Boolean_Knob("z_half", "16-bit Z"),
        "Much smaller files, with less precision in distant Z",
    )
    add(nuke.Text_Knob("z_d1", "camera (metric and inverse)"))
    add(nuke.Double_Knob("z_focal", "focal length mm"), "0 = unknown").setRange(0, 200)
    add(nuke.Double_Knob("z_sensor", "sensor width mm")).setRange(5, 60)
    node["z_sensor"].setValue(36)
    add(nuke.XY_Knob("z_point", "measured point"), "Pixel whose distance to the camera you know")
    add(nuke.Double_Knob("z_distance", "distance m"), "0 = not measured").setRange(0, 50)
    add(nuke.Int_Knob("z_ref_frame", "at frame"))
    here = "nuke.thisNode()['z_ref_frame'].setValue(nuke.frame())"
    add(nuke.PyScript_Knob("z_here", "current frame", here), newline=False)
    add(nuke.Text_Knob("z_d2", "advanced"))
    add(
        nuke.String_Knob("z_colorspace", "colorspace"),
        "Empty: the Read's, if you set it by hand; otherwise automatic",
    )
    add(nuke.String_Knob("z_cuts", "cuts"), "auto, none or comma-separated frames")
    node["z_cuts"].setValue("none")
    add(nuke.Int_Knob("z_matte_offset", "matte offset"), "Matte frame minus plate frame")
    add(nuke.Boolean_Knob("z_overwrite", "overwrite existing EXRs"))
    add(nuke.Text_Knob("z_d3", ""))
    # One per row: side by side, their text is cut in a narrow panel.
    add(nuke.PyScript_Knob("z_go", "Generate Z", "import zgen_nuke\nzgen_nuke.generate(nuke.thisNode())"))
    add(
        nuke.PyScript_Knob("z_queue", "Send to queue", "import zgen_nuke\nzgen_nuke.send_to_queue()"),
        "Adds it to the zgen queue without processing it now. With several ZGen nodes selected, all of them.\n"
        "It is processed with 'zgen-queue run' or from the zgen-gui window",
    )
    add(nuke.PyScript_Knob("z_load", "Load result", "import zgen_nuke\nzgen_nuke.load_result(nuke.thisNode())"),
        "Reads the Z that the queue has already written")
    add(nuke.Text_Knob("z_help", "", "Connect the plate's Read. Optional matte: name it below."))
    add(nuke.String_Knob("z_matte", "matte Read"), "Name of the Read node, e.g. Read2")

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
        raise ZGenError("Connect the ZGen node directly to a Read: zgen processes the source file")
    if str(read["frame"].value()).strip():
        raise ZGenError(f"{read.name()} has an offset in 'frame'. Remove it or use a TimeOffset afterwards")
    return read


def _path(read):
    """The full-resolution file: in proxy mode, nuke.filename() returns the proxy."""
    proxy = nuke.root()["proxy"]
    wanted = read["proxy"].value() and proxy.value()
    try:
        if wanted:
            with nuke.Undo():
                nuke.Undo.disable()
                proxy.setValue(False)
        path = nuke.filename(read)
    except RuntimeError as e:  # e.g. a folder called [v1] is read as a TCL expression
        raise ZGenError(f"{read.name()}: could not evaluate the file name: {e}") from e
    finally:
        if wanted:
            proxy.setValue(True)
            nuke.Undo.enable()
    if not path:
        raise ZGenError(f"{read.name()} has no file")
    return path


def _read_colorspace(read):
    """The Read's colorspace only if set by hand: Nuke's automatic choice is unreliable for log."""
    value = str(read["colorspace"].value())
    if read["raw"].value() or value.startswith("default"):
        return None
    return value


def default_output(path):
    folder, name = os.path.split(path)
    stem = re.sub(r"[._]?(%0?\d*d|#+)$", "", os.path.splitext(name)[0])
    return f"{folder}/zgen/{stem}_z.%04d.exr"


def build_command(node):
    """zgen arguments and result info. Raises ZGenError if something is missing."""
    if not os.path.exists(ZGEN):
        raise ZGenError(f"{ZGEN} not found. Run 'uv sync' in {ROOT}")
    read = _source_read(node)
    path = _path(read)
    first, last = int(node["z_first"].value()), int(node["z_last"].value())
    # No evaluate(): it would replace #### with the current frame. Only TCL expressions are resolved.
    typed = node["z_output"].value()
    output = typed or default_output(path)
    if "[" in typed:
        try:
            output = nuke.tcl("subst", output)
        except RuntimeError as e:
            raise ZGenError(f"Could not evaluate the output '{output}': {e}") from e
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
            raise ZGenError(f"{mode} mode needs the focal length or a measured distance")
    args += ["--cuts", node["z_cuts"].value() or "none"]
    if node["z_rgb"].value():
        args.append("--with-rgb")
    if "z_half" in node.knobs() and node["z_half"].value():  # nodes from before 0.4.6 lack it
        args.append("--half")
    if node["z_overwrite"].value():
        args.append("--overwrite")
    matte = node["z_matte"].value().strip()
    if matte:
        with nuke.toNode(node.fullName().rpartition(".")[0]) or nuke.root():
            matte_read = nuke.toNode(matte)
        if matte_read is None or matte_read.Class() != "Read":
            raise ZGenError(f"There is no Read named '{matte}' for the matte")
        args += ["--matte", _path(matte_read)]
        args += ["--matte-offset", str(int(node["z_matte_offset"].value()))]
    colorspace = node["z_colorspace"].value().strip() or _read_colorspace(read)
    info = {
        "node": node.fullName(),
        "read": read.fullName(),
        "output": output,
        "first": first,
        "last": last,
        "rgb": node["z_rgb"].value(),
        "colorspace": colorspace,
    }
    return args, info


def _environment():
    """Without Nuke's libraries and Python, which would break zgen's."""
    env = dict(os.environ)
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"):
        env.pop(name, None)
    env["PYTHONIOENCODING"] = "utf-8"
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
            [ZGEN, "--list-colorspaces"], capture_output=True, text=True, env=_environment(), **system.QUIET
        )
        if res.returncode:
            raise ZGenError(res.stderr[-500:].strip())
        _known_spaces = set(res.stdout.splitlines())
    if name in _known_spaces:
        return name
    raise ZGenError(
        f"zgen does not know the colorspace '{name}'. Type one in 'colorspace' (or 'auto'). "
        "List: zgen --list-colorspaces"
    )


def _execute(args, info, progress=None):
    """Runs zgen. progress(percent, text) returns False to cancel."""
    cmd = [ZGEN, *args, "--colorspace", _resolve_colorspace(info["colorspace"])]
    stopper = system.Stopper()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={**_environment(), **stopper.env},
        **system.APART,
    )
    # Cancellation is watched separately: zgen can go seconds without printing anything.
    done, cancelled, state = threading.Event(), threading.Event(), [0, "Loading"]

    def watch():
        while not done.wait(0.2):
            if progress and not progress(*state):
                cancelled.set()
                stopper.ask(proc.terminate)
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
        raise ZGenError(errors[-1] if errors else text[-1500:] or f"zgen exited with code {code}")
    return True


def _load_result(info):
    """Read for the result and, if it only has Z, a Copy that joins it to the plate."""
    group = nuke.toNode(info["node"].rpartition(".")[0]) or nuke.root()
    with group:
        return _load_in_group(info)


def _load_in_group(info):
    source = nuke.toNode(info["read"])
    node = nuke.toNode(info["node"])
    anchor = node or source
    # A literal [v1] in the path: without the backslash Nuke would run it as TCL.
    output = re.sub(r"([\[\]])", r"\\\1", info["output"])
    label = "zgen_" + info["node"].rpartition(".")[2]
    result = nuke.toNode(label)
    if result is not None and result.Class() == "Read":
        result["file"].setValue(output)
        result["reload"].execute()
    else:
        result = nuke.nodes.Read(name=label, file=output)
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
        # Same values as the source: interpreted with the same colorspace.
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
    """'Generate Z' button. With wait=True it blocks and returns the Read (scripts and nuke -t)."""
    try:
        args, info = build_command(node)
        if wait:
            _execute(args, info)
            return _load_result(info)
        if info["output"] in _running:
            raise ZGenError("That output is already being generated")
    except ZGenError as e:
        if wait or not nuke.GUI:
            raise
        nuke.message(str(e))
        return None
    _running.add(info["output"])
    threading.Thread(target=_background, args=(args, info), daemon=True).start()
    return None


def _is_zgen(node):
    return node.Class() == "NoOp" and "z_go" in node.knobs()


def send_to_queue(nodes=None):
    """'Send to queue' button: this node or, if it is among the selected ones, all those selected."""
    if nodes is None:
        nodes = [n for n in nuke.selectedNodes() if _is_zgen(n)]
        this = nuke.thisNode()
        if this not in nodes:
            nodes = [this]
    sent, problems = [], []
    for node in nodes:
        try:
            args, info = build_command(node)
            args += ["--colorspace", _resolve_colorspace(info["colorspace"])]
            script = os.path.splitext(os.path.basename(nuke.root().name()))[0]
            name = info["node"] if script in ("", "Root") else f"{script} {info['node']}"
            res = subprocess.run(
                [ZGEN_QUEUE, "add", "--name", name, "--", *args],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, env=_environment(), timeout=60,
            )
            if res.returncode:
                raise ZGenError(res.stderr.replace("Error:", "").strip()[-500:])
            sent.append(info["node"])
        except (ZGenError, OSError, subprocess.TimeoutExpired) as e:
            problems.append(f"{node.name()}: {e}")
    text = ("Added to the queue: " + ", ".join(sent)) if sent else ""
    if nuke.GUI:
        nuke.message("\n".join([text, *problems]).strip())
    elif problems:
        raise ZGenError("\n".join(problems))
    return sent


def load_result(node):
    """Reads what the queue wrote. Says how many frames are missing if it has not finished."""
    try:
        info = build_command(node)[1]
        folder, name = os.path.split(info["output"])
        m = re.search(r"%0?(\d*)d", name)
        if not m:
            raise ZGenError("The output needs #### or %04d")
        path = lambda f: os.path.join(folder, name[: m.start()] + str(f).zfill(int(m[1] or 1)) + name[m.end():])  # noqa: E731
        frames = range(info["first"], info["last"] + 1)
        missing = sum(not os.path.exists(path(f)) for f in frames)
        if missing == len(frames):
            raise ZGenError("The Z is not written yet: " + info["output"])
        result = _load_result(info)
        if missing and nuke.GUI:
            nuke.message(f"{missing} of {len(frames)} frames are not written yet")
        return result
    except ZGenError as e:
        if not nuke.GUI:
            raise
        nuke.message(str(e))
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
    except Exception as e:  # the thread has nobody to propagate it to
        nuke.executeInMainThread(nuke.message, args=(f"ZGen: {e}",))
    finally:
        _running.discard(info["output"])
        del task
