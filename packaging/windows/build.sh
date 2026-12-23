#!/bin/bash
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Builds dist/zgenerator_VERSION_windows_x64.exe from the files committed in git.
# In Windows, from Git Bash. Needs gcc (MinGW-w64) and Inno Setup.
set -euo pipefail

UV_VERSION=0.12.15
UV_SHA256=477bd99a84e34891f2bd4c9152ddeb74e971accccbc59c0f0301f11f08a32d46
FFMPEG_VERSION=9.1
FFMPEG_SHA256=b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd

cd "$(dirname "$0")/../.."
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
APP="$WORK/app"
mkdir -p "$APP/bin" "$APP/tools" "$WORK/uv" "$WORK/ffmpeg" dist

git -c core.autocrlf=false archive HEAD src nuke pyproject.toml uv.lock README.md README.es.md LICENSE | tar -x -C "$APP"
grep -v '^version = ' "$APP/uv.lock" | sha256sum | cut -c1-64 | tr -d '\n' > "$APP/deps.sha256"

download() { # URL SHA256 FILE
    curl -fsSL --retry 3 -o "$3" "$1"
    echo "$2 *$3" | sha256sum -c --quiet
}
extract() { # with the tar of Windows, since Git Bash may not have unzip
    "$(cygpath "$SYSTEMROOT")/System32/tar.exe" -xf "$(cygpath -w "$WORK/$1.zip")" -C "$(cygpath -w "$WORK/$1")"
}
download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-pc-windows-msvc.zip" \
    "$UV_SHA256" "$WORK/uv.zip"
extract uv
cp "$WORK/uv/uv.exe" "$APP/tools/"
download "https://github.com/GyanD/codexffmpeg/releases/download/$FFMPEG_VERSION/ffmpeg-$FFMPEG_VERSION-essentials_build.zip" \
    "$FFMPEG_SHA256" "$WORK/ffmpeg.zip"
extract ffmpeg
cp "$WORK"/ffmpeg/*/bin/ffmpeg.exe "$WORK"/ffmpeg/*/bin/ffprobe.exe "$APP/tools/"
cp "$WORK"/ffmpeg/*/LICENSE "$APP/tools/ffmpeg-LICENSE.txt"
cp "$WORK"/ffmpeg/*/README.txt "$APP/tools/ffmpeg-README.txt"
cp packaging/THIRD_PARTY.txt "$APP/"
cp packaging/windows/zgenerator.ico "$APP/"

cp packaging/windows/zgenerator.ico packaging/windows/launcher.c "$WORK/"
IFS=. read -r major minor patch _ <<< "${VERSION%%[ab]*}"  # Windows only takes numbers: 0.5.0b1 is 0.5.0
patch=${patch%%[!0-9]*}
cat > "$WORK/launcher.rc" <<EOF
1 ICON "zgenerator.ico"
1 VERSIONINFO
FILEVERSION $major,$minor,$patch,0
PRODUCTVERSION $major,$minor,$patch,0
BEGIN
  BLOCK "StringFileInfo" BEGIN BLOCK "040904b0" BEGIN
    VALUE "CompanyName", "Hector Capossiello"
    VALUE "FileDescription", "zgenerator"
    VALUE "FileVersion", "$VERSION"
    VALUE "ProductName", "zgenerator"
    VALUE "ProductVersion", "$VERSION"
  END END
  BLOCK "VarFileInfo" BEGIN VALUE "Translation", 0x409, 1200 END
END
EOF
(
    cd "$WORK"
    windres launcher.rc -O coff -o launcher.res
    flags="-std=c11 -O2 -Wall -Wextra -Werror -municode -static -s"
    # shellcheck disable=SC2086
    gcc $flags -o console.exe launcher.c launcher.res -lshell32 -lole32
    # shellcheck disable=SC2086
    gcc $flags -DWINDOW -mwindows -o window.exe launcher.c launcher.res -lshell32 -lole32
)
ofx/build-windows.sh "$APP/ofx"
for name in zgen zgen-view zgen-queue zgen-setup; do cp "$WORK/console.exe" "$APP/bin/$name.exe"; done
cp "$WORK/window.exe" "$APP/bin/zgen-gui.exe"

for iscc in "/c/Program Files (x86)/Inno Setup 6/ISCC.exe" "/c/Program Files/Inno Setup 7/ISCC.exe" \
    "/c/Program Files (x86)/Inno Setup 7/ISCC.exe"; do
    [ -x "$iscc" ] && break
done
MSYS2_ARG_CONV_EXCL='*' "$iscc" /Qp "/DVersion=$VERSION" "/DNumbers=$major.$minor.$patch.0" "/DStage=$(cygpath -w "$APP")" \
    "/O$(cygpath -w "$PWD/dist")" "$(cygpath -w "$PWD/packaging/windows/zgenerator.iss")"
(cd dist && sha256sum "zgenerator_${VERSION}_windows_x64.exe")
