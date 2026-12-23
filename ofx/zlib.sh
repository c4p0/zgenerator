#!/bin/bash
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
# Windows has no zlib to link with: downloads its source code. Usage: ofx/zlib.sh FOLDER
set -euo pipefail
mkdir -p "$1"
cd "$1"
curl -fsSL --retry 3 -o zlib.tar.gz https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz
echo "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23 *zlib.tar.gz" | sha256sum -c --quiet
tar -xzf zlib.tar.gz --strip-components=1
for name in adler32 crc32 inflate inffast inftrees uncompr zutil; do gcc -O2 -c "$name.c" -o "$name.o"; done
ar rcs libz.a adler32.o crc32.o inflate.o inffast.o inftrees.o uncompr.o zutil.o
