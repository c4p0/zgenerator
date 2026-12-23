#!/bin/sh
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Builds the OpenFX plugin. Needs g++ and zlib (Debian: apt install g++ zlib1g-dev).
# Usage: ofx/build.sh [FOLDER]    installs ZGen.ofx.bundle there (~/.local/share/zgenerator/OFX)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${1:-${XDG_DATA_HOME:-$HOME/.local/share}/zgenerator/OFX}
BUNDLE="$DEST/ZGen.ofx.bundle/Contents"
mkdir -p "$BUNDLE/Linux-x86-64" "$BUNDLE/Resources"

# zlib inside and hidden: each host brings its own version.
# shellcheck disable=SC2086
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra ${CXXFLAGS:-} -fPIC -shared -fvisibility=hidden -I "$HERE/include" \
    -Wl,--version-script="$HERE/exports.map" -Wl,-Bsymbolic -Wl,--no-undefined -s \
    -o "$BUNDLE/Linux-x86-64/ZGen.ofx.new" "$HERE/zgen.cpp" -l:libz.a
nm -D --defined-only "$BUNDLE/Linux-x86-64/ZGen.ofx.new" | grep -q " T OfxGetPlugin$" || {
    echo "Error: the plugin does not export its entry point" >&2
    exit 1
}
mv "$BUNDLE/Linux-x86-64/ZGen.ofx.new" "$BUNDLE/Linux-x86-64/ZGen.ofx" # a host may have it open

# From the source code, the commands are in its Python environment. The .deb uses /usr/bin.
if [ -z "${ZGEN_DEB:-}" ]; then
    echo "$(dirname "$HERE")/.venv/bin" > "$BUNDLE/Resources/zgen_folder"
fi
echo "$DEST/ZGen.ofx.bundle"
