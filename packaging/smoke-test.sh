#!/bin/bash
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Checks an installed package in Windows (Git Bash) or macOS, on the CPU: first use, command line, queue,
# cancelling and interface. Usage: smoke-test.sh FOLDER_OF_THE_COMMANDS FOLDER
set -euxo pipefail
BIN=$1
mkdir -p "$2"
cd "$2"
tools=$(cd "$BIN/../tools" && pwd)

# Before the setup it must explain what to do, not break.
if "$BIN/zgen" --help < /dev/null 2> before.txt; then exit 1; fi
grep -q zgen-setup before.txt

"$BIN/zgen-setup" --yes
"$BIN/zgen-setup" 2>&1 | grep "already set up"
"$BIN/zgen" --help | grep -e --half

"$tools/ffmpeg" -v error -y -f lavfi -i testsrc2=s=320x180:r=24 -frames:v 4 "a shot ñ.mov"
"$BIN/zgen" "a shot ñ.mov" -o "out/shot.####.exr" --device cpu --size 140 --half --preview out/shot.mp4
[ "$(find out -name 'shot.*.exr' | wc -l)" -eq 4 ]
[ -s out/shot.mp4 ]
"$BIN/zgen" "a shot ñ.mov" -o "out/shot.####.exr" --device cpu --size 140 --half --preview out/shot.mp4 | grep "Nothing to do"
"$BIN/zgen-view" --help > /dev/null

export ZGEN_QUEUE="$PWD/queue"
mkdir -p day/sub
cp "a shot ñ.mov" day/
cp "a shot ñ.mov" day/sub/other.mov
"$BIN/zgen-queue" scan day --output-dir batch -- --size 140
"$BIN/zgen-queue" run --gpus cpu
[ "$(find batch -name '*.exr' | wc -l)" -eq 8 ]
[ "$("$BIN/zgen-queue" list | grep -c ' done ')" -eq 2 ]

# Closed after a while by itself: the window opens and loads a shot.
"$BIN/zgen-gui" "a shot ñ.mov" < /dev/null > gui.txt 2>&1 &
gui=$!
sleep 25
kill -0 $gui || { cat gui.txt; exit 1; }
if [ "$(uname)" = Darwin ]; then
    pkill -f zgenerator.gui
else
    tasklist //v //fi "IMAGENAME eq pythonw.exe" | tee windows.txt
    taskkill //f //im pythonw.exe
fi
wait $gui || true
cat gui.txt
if grep Traceback gui.txt; then exit 1; fi
echo "Package OK"
