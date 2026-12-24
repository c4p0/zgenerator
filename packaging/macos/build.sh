#!/bin/bash
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Builds dist/zgenerator_VERSION_macos_arm64.dmg from the files committed in git. Only in macOS.
set -euo pipefail

UV_VERSION=0.12.15
UV_SHA256=dc304b9ed1b24174572290fba60ac3f6fe63c73a671f0439e62a91375841964d
FFMPEG=https://ffmpeg.martin-riedl.de/download/macos/arm64/1795207104_9.1
FFMPEG_SHA256=1f66e9a690a7f1c9e60b012379f8869c11818d1797f45b21dbb2f2564ba61ae1
FFPROBE_SHA256=6ef2df5f575042923a28537ab37adf936f28bf3e7b85de23a1447ed447ec1dbd

cd "$(dirname "$0")/../.."
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
CONTENTS="$WORK/dmg/zgenerator.app/Contents"
APP="$CONTENTS/Resources"
mkdir -p "$APP/bin" "$APP/tools" "$CONTENTS/MacOS" dist
git archive HEAD src nuke pyproject.toml uv.lock README.md README.es.md LICENSE | tar -x -C "$APP"
grep -v '^version = ' "$APP/uv.lock" | shasum -a 256 | cut -c1-64 > "$APP/deps.sha256"

download() { # URL SHA256 FILE
    curl -fsSL --retry 3 -o "$3" "$1"
    echo "$2  $3" | shasum -a 256 -c --quiet
}
download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz" \
    "$UV_SHA256" "$WORK/uv.tar.gz"
tar -xzf "$WORK/uv.tar.gz" -C "$APP/tools" --strip-components=1 uv-aarch64-apple-darwin/uv
download "$FFMPEG/ffmpeg.zip" "$FFMPEG_SHA256" "$WORK/ffmpeg.zip"
download "$FFMPEG/ffprobe.zip" "$FFPROBE_SHA256" "$WORK/ffprobe.zip"
for tool in ffmpeg ffprobe; do unzip -q -o "$WORK/$tool.zip" "$tool" -d "$APP/tools"; done
cp packaging/THIRD_PARTY.txt packaging/macos/zgenerator.icns "$APP/"

ofx/build-macos.sh "$APP/ofx"

install -m 755 packaging/macos/launcher.sh "$APP/launcher.sh"
for name in zgen zgen-gui zgen-view zgen-queue zgen-setup; do ln -s ../launcher.sh "$APP/bin/$name"; done
printf '#!/bin/sh\nexec "$(dirname "$0")/../Resources/bin/zgen-gui" "$@"\n' > "$CONTENTS/MacOS/zgenerator"
chmod 755 "$CONTENTS/MacOS/zgenerator"
cat > "$CONTENTS/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>io.github.c4p0.zgenerator</string>
  <key>CFBundleName</key><string>zgenerator</string>
  <key>CFBundleExecutable</key><string>zgenerator</string>
  <key>CFBundleIconFile</key><string>zgenerator</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${VERSION%%[!0-9.]*}</string>
  <key>CFBundleVersion</key><string>${VERSION%%[!0-9.]*}</string>
  <key>LSMinimumSystemVersion</key><string>15.0</string>
  <key>LSArchitecturePriority</key><array><string>arm64</string></array>
  <key>LSRequiresNativeExecution</key><true/>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSHumanReadableCopyright</key><string>2026 Hector Capossiello. AGPL-3.0-only</string>
</dict></plist>
EOF
plutil -lint "$CONTENTS/Info.plist"
# Without a developer certificate: it only proves that the app is not damaged.
codesign --force --sign - "$WORK/dmg/zgenerator.app"
codesign --verify --strict "$WORK/dmg/zgenerator.app"

ln -s /Applications "$WORK/dmg/Applications"
hdiutil create -quiet -ov -volname "zgenerator $VERSION" -srcfolder "$WORK/dmg" -format UDZO \
    "dist/zgenerator_${VERSION}_macos_arm64.dmg"
(cd dist && shasum -a 256 "zgenerator_${VERSION}_macos_arm64.dmg")
