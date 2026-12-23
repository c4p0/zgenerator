# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""zgenerator menu in Natron: creates the ZGen node (OpenFX plugin) from the selected Reads.

Installation, in ~/.Natron/initGui.py:
    import sys
    sys.path.append("/path/to/zgenerator/natron")
    import zgen_natron
    zgen_natron.add_menu()
"""

from NatronEngine import natron

PLUGIN = "com.github.c4p0.zgenerator"
READ = "fr.inria.built-in.Read"
MOVIES = (".mov", ".mp4", ".mkv", ".avi", ".mxf", ".webm", ".m4v", ".mpg", ".mpeg", ".ts")


class ZGenError(Exception):
    pass


def _gui():
    import NatronGui  # does not exist in NatronRenderer

    return NatronGui.natron


def _window():
    return _gui().getGuiInstance(natron.getActiveInstance().getAppID())


def fill(node, read):
    """Connects the node to the Read and copies its file, range and frame numbers."""
    path = read.getParam("filename").getValue()
    if not path:
        raise ZGenError("%s has no file" % read.getScriptName())
    first, last = (int(read.getParam(k).getValue()) for k in ("firstFrame", "lastFrame"))
    start, movie = int(read.getParam("startingTime").getValue()), path.lower().endswith(MOVIES)
    node.connectInput(0, read)
    values = {
        "source": path,
        "useRange": True,
        "firstFrame": first,
        "lastFrame": last,
        "refFrame": first,
        # File frames are not renumbered: Natron's own shift is applied when reading the Z.
        "frameOffset": first - start,
    }
    if movie:
        values["startFrame"] = 1  # as Natron numbers them
    for name, value in values.items():
        node.getParam(name).setValue(value)


def create(app=None, reads=None):
    """A ZGen node for each selected Read."""
    app = app or _window()
    reads = [n for n in (app.getSelectedNodes() if reads is None else reads) if n.getPluginID() == READ]
    if PLUGIN not in natron.getPluginIDs():
        raise ZGenError("The ZGen OpenFX plugin is not installed. Build it with ofx/build.sh")
    if not reads:
        raise ZGenError("Select one or more Reads first")
    nodes = []
    for read in reads:
        node = app.createNode(PLUGIN)
        fill(node, read)
        x, y = read.getPosition()
        node.setPosition(x, y + 120)
        nodes.append(node)
    return nodes


def send_to_queue(app=None, nodes=None):
    """Sends every selected ZGen node to the queue. Returns the text with what happened."""
    app = app or _window()
    nodes = [n for n in (app.getSelectedNodes() if nodes is None else nodes) if n.getPluginID() == PLUGIN]
    if not nodes:
        raise ZGenError("Select one or more ZGen nodes first")
    lines = []
    for node in nodes:
        node.getParam("queue").trigger()
        lines.append("%s: %s" % (node.getLabel(), node.getParam("status").getValue()))
    return "\n".join(lines)


def _menu(action):
    try:
        text = action()
    except ZGenError as e:
        text = str(e)
    if not isinstance(text, list):
        _gui().informationDialog("zgenerator", text)


def menu_create():
    _menu(create)


def menu_queue():
    _menu(send_to_queue)


def add_menu():
    gui = _gui()
    gui.addMenuCommand("zgenerator/ZGen from the selected Reads", "zgen_natron.menu_create")
    gui.addMenuCommand("zgenerator/Send selected ZGen to queue", "zgen_natron.menu_queue")
