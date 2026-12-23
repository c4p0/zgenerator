#!/bin/sh
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Builds dist/zgenerator_VERSION_amd64.deb from the files committed in git.
# Needs g++ and zlib1g-dev for the OpenFX plugin.
set -eu
umask 022

UV_VERSION=0.12.15
UV_SHA256=f97935763c04be3e692460a7aaeaaab8fc3b78fcf8b389da820b38ae7423a638

cd "$(dirname "$0")/../.."
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)
export SOURCE_DATE_EPOCH
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
PKG="$WORK/pkg"
APP="$PKG/usr/lib/zgenerator"
SHARE="$PKG/usr/share"

mkdir -p "$APP/bin" "$PKG/usr/bin" "$PKG/DEBIAN" "$SHARE/doc/zgenerator" "$SHARE/applications" \
    "$SHARE/icons/hicolor/scalable/apps" dist
git archive HEAD src nuke natron pyproject.toml uv.lock README.md README.es.md LICENSE | tar -x -C "$APP"

curl -fsSL -o "$WORK/uv.tar.gz" \
    "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"
echo "$UV_SHA256  $WORK/uv.tar.gz" | sha256sum -c --quiet
tar -xzf "$WORK/uv.tar.gz" -C "$APP/bin" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv

# From the commit too, and in the folder where every OpenFX host looks.
git archive HEAD ofx | tar -x -C "$WORK"
ZGEN_DEB=1 "$WORK/ofx/build.sh" "$PKG/usr/OFX/Plugins"

install -m 755 packaging/deb/launcher.sh "$APP/launcher.sh"
for name in zgen zgen-gui zgen-view zgen-queue zgen-setup; do
    ln -s ../lib/zgenerator/launcher.sh "$PKG/usr/bin/$name"
done
install -m 644 packaging/deb/copyright "$SHARE/doc/zgenerator/"
install -m 644 packaging/deb/zgenerator.desktop "$SHARE/applications/"
install -m 644 packaging/deb/zgenerator.svg "$SHARE/icons/hicolor/scalable/apps/"

cat > "$PKG/DEBIAN/control" <<EOF
Package: zgenerator
Version: $VERSION
Architecture: amd64
Maintainer: Hector Capossiello <1123578+c4p0@users.noreply.github.com>
Installed-Size: $(du -sk "$PKG/usr" | cut -f1)
Section: graphics
Priority: optional
Homepage: https://github.com/c4p0/zgenerator
Depends: libc6 (>= 2.34), ca-certificates, ffmpeg, util-linux, libatomic1, libdbus-1-3, libegl1, libfontconfig1, libfreetype6, libgl1, libglib2.0-0t64 | libglib2.0-0, libstdc++6, libwayland-client0, libwayland-cursor0, libx11-6, libx11-xcb1, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-randr0, libxcb-render-util0, libxcb-shape0, libxcb-sync1, libxcb-xfixes0, libxcb-xkb1, libxkbcommon-x11-0, libxkbcommon0
Recommends: x-terminal-emulator
Description: Z channel generator for video and image sequences
 Generates a Z channel (32-bit float EXR) from a video or an image sequence.
 Includes a command line tool, a graphical interface, a viewer, a Nuke node and
 an OpenFX plugin for Natron and other hosts.
 .
 On first use it downloads PyTorch, CUDA and other libraries for the current
 user (about 4 GB). An NVIDIA GPU with 6 GB of free VRAM is recommended.
EOF
dpkg-deb --root-owner-group -Zxz --build "$PKG" "dist/zgenerator_${VERSION}_amd64.deb"
