# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
import os
import sys

if sys.platform == "darwin":  # before PyTorch: what the GPU of Apple cannot do is done by the CPU
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

if sys.platform == "win32":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # long, and there is nothing to do about it
    # PyTorch needs the Visual C++ runtime, which a clean Windows does not have: the one that comes with Qt is used.
    import ctypes
    import importlib.util
    from pathlib import Path

    _qt = importlib.util.find_spec("PySide6")
    if _qt and _qt.origin:
        for _dll in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll"):
            try:
                ctypes.WinDLL(str(Path(_qt.origin).with_name(_dll)))
            except OSError:
                pass  # PyTorch says what is missing

__version__ = "0.5.0b1"
