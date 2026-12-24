#!/bin/bash
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Builds the OpenFX plugin in macOS. Needs the command line tools of Xcode.
# Usage: ofx/build-macos.sh FOLDER    creates ZGen.ofx.bundle there
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VERSION=$(sed -n 's/^version = "\([0-9.]*[0-9]\).*/\1/p' "$HERE/../pyproject.toml")
BUNDLE="$1/ZGen.ofx.bundle"
mkdir -p "$BUNDLE/Contents/MacOS"
# Also for Intel: a host may run with Rosetta. zlib is part of macOS. The symbols of the C++ library are
# not exported, because the host has its own.
c++ -std=c++17 -O2 -Wall -Wextra -Werror -arch arm64 -arch x86_64 -mmacosx-version-min=11.0 \
    -bundle -fvisibility=hidden -Wl,-exported_symbol,_OfxGetNumberOfPlugins -Wl,-exported_symbol,_OfxGetPlugin \
    -I "$HERE/include" -o "$BUNDLE/Contents/MacOS/ZGen.ofx" "$HERE/zgen.cpp" -lz
cat > "$BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>io.github.c4p0.zgenerator.ofx</string>
  <key>CFBundleName</key><string>ZGenOFX</string>
  <key>CFBundleExecutable</key><string>ZGen.ofx</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
</dict></plist>
EOF
plutil -lint "$BUNDLE/Contents/Info.plist"
# Apple Silicon does not load it without a signature. This one needs no developer certificate.
codesign --force --sign - "$BUNDLE"
codesign --verify --strict "$BUNDLE"
echo "$BUNDLE"
