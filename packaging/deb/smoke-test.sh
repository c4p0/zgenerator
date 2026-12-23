#!/bin/sh
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Checks an installed package on the CPU: first use, command line, viewer and interface.
# Usage: smoke-test.sh FOLDER
set -eux
mkdir -p "$1"
cd "$1"

# The OpenFX plugin loads with the libraries of this system, and finds the command.
plugin=/usr/OFX/Plugins/ZGen.ofx.bundle/Contents/Linux-x86-64/ZGen.ofx
ldd -r "$plugin" > ldd.txt 2>&1
if grep -E "not found|undefined" ldd.txt; then exit 1; fi
test ! -e /usr/OFX/Plugins/ZGen.ofx.bundle/Contents/Resources/zgen_folder
test -f /usr/lib/zgenerator/natron/zgen_natron.py

# Before the setup it must explain what to do, not break.
if zgen --help < /dev/null 2> before.txt; then exit 1; fi
grep -q zgen-setup before.txt

zgen-setup --yes
zgen-setup | grep -q "already set up"
zgen --help | grep -q -- --half

ffmpeg -v error -y -f lavfi -i testsrc2=s=320x180:r=24 -frames:v 4 shot.mov
zgen shot.mov -o "out/shot.####.exr" --device cpu --size 140 --half --preview out/shot.mp4
[ "$(find out -name 'shot.*.exr' | wc -l)" -eq 4 ]
[ -s out/shot.mp4 ]
zgen shot.mov -o "out/shot.####.exr" --device cpu --size 140 --half --preview out/shot.mp4 | grep "Nothing to do"
zgen-view --help > /dev/null

export ZGEN_QUEUE="$PWD/queue"
mkdir -p day/sub
cp shot.mov day/
cp shot.mov day/sub/other.mov
zgen-queue scan day --output-dir batch -- --size 140
zgen-queue run --gpus cpu
[ "$(find batch -name '*.exr' | wc -l)" -eq 8 ]
zgen-queue list | grep -c done | grep -qx 2

# timeout returns 124 if the window was still open, which is the right thing.
code=0
QT_QPA_PLATFORM=offscreen timeout 20 zgen-gui shot.mov < /dev/null || code=$?
[ "$code" -eq 124 ]

# The real X11 plugin, if there is a virtual screen: it needs the libraries the package depends on.
if command -v xvfb-run > /dev/null; then
    code=0
    QT_QPA_PLATFORM=xcb xvfb-run -a timeout 20 zgen-gui shot.mov < /dev/null || code=$?
    [ "$code" -eq 124 ]
fi

zgen-setup --remove
echo "Package OK"
