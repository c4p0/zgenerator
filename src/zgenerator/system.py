# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""What is different in Linux, Windows and macOS. Standard library only: Nuke loads this file too.

How a program asks a child process to stop, keeping what it has done:

- Linux and macOS: SIGTERM.
- Windows has no such signal, and killing a process leaves it no time to finish. The parent creates
  an event, gives its name to the child in $ZGEN_STOP, and the child turns it into a SIGTERM.
"""

from __future__ import annotations

import _thread
import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

WINDOWS = sys.platform == "win32"
MAC = sys.platform == "darwin"

# For subprocess. QUIET: no black window. APART: Ctrl+C must reach zgen, not kill its children by itself.
QUIET: dict = {"creationflags": 0x08000000} if WINDOWS else {}  # CREATE_NO_WINDOW: its own console too
APART: dict = QUIET if WINDOWS else {"start_new_session": True}

if WINDOWS:
    import msvcrt
    import winreg
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for _name, _result, *_args in (
        ("CreateEventW", wintypes.HANDLE, wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR),
        ("OpenEventW", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR),
        ("SetEvent", wintypes.BOOL, wintypes.HANDLE),
        ("OpenProcess", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD),
        ("WaitForSingleObject", wintypes.DWORD, wintypes.HANDLE, wintypes.DWORD),
        ("CloseHandle", wintypes.BOOL, wintypes.HANDLE),
        ("GetProcessTimes", wintypes.BOOL, wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4),
    ):
        _f = getattr(_k32, _name)
        _f.restype, _f.argtypes = _result, _args
    _SYNCHRONIZE, _QUERY, _FOREVER = 0x00100000, 0x1000, 0xFFFFFFFF
else:
    import fcntl


def console() -> None:
    """In Windows, a name that the code page does not have must not end the program."""
    if WINDOWS:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="replace")


# --- Folders ----------------------------------------------------------------------------------


def config_folder() -> Path:
    if base := os.environ.get("XDG_CONFIG_HOME"):
        return Path(base) / "zgenerator"
    if WINDOWS:
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming") / "zgenerator"
    return Path.home() / ("Library/Application Support" if MAC else ".config") / "zgenerator"


def data_folder() -> Path:
    if base := os.environ.get("XDG_DATA_HOME"):
        return Path(base) / "zgenerator"
    if WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local") / "zgenerator"
    return Path.home() / ("Library/Application Support" if MAC else ".local/share") / "zgenerator"


# --- Files ------------------------------------------------------------------------------------


def _insist(action):
    """In Windows nothing can be moved or read in the instant that another program has it open."""
    for _ in range(40 if WINDOWS else 0):
        try:
            return action()
        except PermissionError:
            time.sleep(0.025)
    return action()


def replace(source, target) -> None:
    """os.replace: atomic, nobody sees a partial file."""
    _insist(lambda: os.replace(source, target))


def rename(source, target) -> None:
    _insist(lambda: os.rename(source, target))


def unlink(path: Path) -> None:
    _insist(lambda: path.unlink(missing_ok=True))


def read_text(path: Path) -> str:
    return _insist(lambda: path.read_text(encoding="utf-8"))


def lock(file) -> None:
    """Locks an open file until it is closed or the process ends. OSError if another one has it."""
    if WINDOWS:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def allocate(path: Path) -> None:
    """Takes the disk space of a new file. If it does not fit it fails here, not halfway through."""
    size = path.stat().st_size
    if WINDOWS:
        return  # already taken when its size was set: NTFS files are not sparse unless asked for
    with open(path, "r+b") as f:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(f.fileno(), 0, size)
            return
        # macOS: only writing takes it. The header is kept, and the rest is still zeros.
        f.seek(4096)
        block = bytes(8 << 20)
        while (left := size - f.tell()) > 0:
            f.write(block[:left])
        f.flush()


# --- Processes --------------------------------------------------------------------------------


def _first_line(path: str) -> str:
    try:
        with open(path) as f:
            return f.readline().strip()
    except OSError:
        return ""


def _output(*cmd: str) -> str:
    try:
        env = {**os.environ, "LC_ALL": "C"}
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, env=env).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine() -> str:
    """Identifies this computer, always the same."""
    if WINDOWS:
        try:
            access = winreg.KEY_READ | winreg.KEY_WOW64_64KEY
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0, access) as k:
                return str(winreg.QueryValueEx(k, "MachineGuid")[0])
        except OSError:
            return ""
    if MAC:
        text = _output("/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice")
        return text.partition('"IOPlatformUUID" = "')[2].partition('"')[0]
    return _first_line("/etc/machine-id")


def boot() -> str:
    """Changes when the computer restarts. Empty in Windows, where started() is enough."""
    if WINDOWS:
        return ""
    return _output("/usr/sbin/sysctl", "-n", "kern.bootsessionuuid") if MAC else _first_line(
        "/proc/sys/kernel/random/boot_id")


def space() -> str:
    """Containers of one Linux computer have different process numbers."""
    return os.readlink("/proc/self/ns/pid") if os.path.exists("/proc/self/ns/pid") else ""


def started(pid: int) -> str:
    """When a process started, or empty if it is not running. Tells a process from a later one with its number."""
    if WINDOWS:
        handle = _k32.OpenProcess(_SYNCHRONIZE | _QUERY, False, pid)
        if not handle:
            return ""
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if _k32.WaitForSingleObject(handle, 0) == 0:  # ended, but somebody still looks at it
                return ""
            if not _k32.GetProcessTimes(handle, *map(ctypes.byref, times)):
                return ""
            return str(times[0].dwHighDateTime << 32 | times[0].dwLowDateTime)
        finally:
            _k32.CloseHandle(handle)
    if MAC:
        state, _, date = _output("/bin/ps", "-o", "stat=,lstart=", "-p", str(pid)).partition(" ")
        return "" if state.startswith("Z") else date.strip()
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[19]
    except (OSError, IndexError):
        return ""


class Stopper:
    """On the side of the parent. The child needs `env` in its environment."""

    def __init__(self) -> None:
        self.env: dict[str, str] = {}
        self._event = None
        if WINDOWS:
            name = f"Local\\zgenerator-{uuid.uuid4().hex}"
            self._event = _k32.CreateEventW(None, True, False, name)
            if not self._event:
                raise ctypes.WinError(ctypes.get_last_error())
            self.env["ZGEN_STOP"] = name

    def ask(self, terminate) -> None:
        """Asks the child to stop. `terminate`: its function that sends SIGTERM."""
        if WINDOWS:
            _k32.SetEvent(self._event)
        else:
            terminate()

    def __del__(self) -> None:
        if self._event:
            _k32.CloseHandle(self._event)


def _when(handle, last_resort: bool) -> None:
    def wait():
        _k32.WaitForSingleObject(handle, _FOREVER)
        _thread.interrupt_main(signal.SIGTERM)
        if last_resort:  # it may be waiting for something that no signal interrupts
            time.sleep(20)
            os._exit(1)

    threading.Thread(target=wait, daemon=True).start()


_listening = False


def listen() -> None:
    """On the side of the child, once the handler of SIGTERM is set."""
    global _listening
    if not WINDOWS or _listening or not (name := os.environ.get("ZGEN_STOP")):
        return
    _listening = True
    if handle := _k32.OpenEventW(_SYNCHRONIZE, False, name):
        _when(handle, False)


def end_with_parent() -> bool:
    """This process gets a SIGTERM when its parent, $ZGEN_PARENT, dies. False if it is already dead."""
    parent = os.environ.get("ZGEN_PARENT")
    if WINDOWS:
        if parent:
            handle = _k32.OpenProcess(_SYNCHRONIZE, False, int(parent))
            if not handle:
                return False
            _when(handle, True)
        return True
    if MAC:
        first = os.getppid()

        def watch():
            while os.getppid() == first:
                time.sleep(1)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=watch, daemon=True).start()
    else:
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    return not parent or str(os.getppid()) == parent


def free_memory() -> None:
    """1 ms; otherwise up to 1.5 GB of RAM stay taken between shots. Only the C library of Linux needs it."""
    if sys.platform == "linux":
        ctypes.CDLL(None).malloc_trim(0)
