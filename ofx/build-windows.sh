#!/bin/bash
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Builds the OpenFX plugin in Windows, from Git Bash. Needs g++ (MinGW-w64).
# Usage: ofx/build-windows.sh FOLDER    creates ZGen.ofx.bundle there
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
"$HERE/zlib.sh" "$WORK"
mkdir -p "$1/ZGen.ofx.bundle/Contents/Win64"
PLUGIN="$1/ZGen.ofx.bundle/Contents/Win64/ZGen.ofx"
# Everything inside: the hosts are built with another compiler and bring their own libraries.
g++ -std=c++17 -O2 -Wall -Wextra -Werror -shared -static -s -I "$HERE/include" -I "$WORK" \
    -o "$PLUGIN" "$HERE/zgen.cpp" "$WORK/libz.a"
objdump -p "$PLUGIN" > "$WORK/info.txt"
grep "DLL Name" "$WORK/info.txt"
if grep "DLL Name" "$WORK/info.txt" | grep -viE "KERNEL32|ADVAPI32|msvcrt|api-ms-win-crt|ucrtbase"; then
    echo "Error: the plugin needs libraries that Windows does not have" >&2
    exit 1
fi
for name in OfxGetNumberOfPlugins OfxGetPlugin; do grep -q "\] .*$name" "$WORK/info.txt"; done
