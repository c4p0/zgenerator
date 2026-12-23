#!/bin/sh
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
#
# Installed as zgen, zgen-gui, zgen-view, zgen-queue and zgen-setup. PyTorch and CUDA do not fit in a .deb, so
# each user gets their own Python environment, with the exact versions of uv.lock, on first use.
set -eu

APP=/usr/lib/zgenerator
TARGET=
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/zgenerator"
VENV="$DATA/venv"
STAMP="$DATA/lock.sha256"
NAME=$(basename "$0")

# The version of zgenerator itself is also in uv.lock: without it, updating the app does not ask
# for a new setup. The versions of the dependencies are still in the URLs and hashes.
deps_hash() {
    grep -v '^version = ' "$APP/uv.lock" | sha256sum | cut -d' ' -f1
}

uv_sync() {
    env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME \
        UV_NO_CONFIG=1 UV_PYTHON_PREFERENCE=only-managed UV_PROJECT_ENVIRONMENT="${TARGET:-$VENV}" \
        "$APP/bin/uv" sync --project "$APP" --frozen --no-dev --no-install-project --python 3.12 "$@"
}

ready() {
    [ -x "$VENV/bin/python" ] && [ -f "$STAMP" ] || return 1
    [ "$(cat "$STAMP")" = "$(deps_hash)" ] && return 0
    # Another version of the app wrote the stamp: the libraries may still be the right ones.
    (UV_PYTHON_INSTALL_DIR="$DATA/python"; export UV_PYTHON_INSTALL_DIR; uv_sync --check --offline) \
        > /dev/null 2>&1 || return 1
    deps_hash > "$STAMP"
}

# What would be installed in an empty environment, so that everything needed is counted.
preview() {
    (export UV_CACHE_DIR="$user_cache" UV_PYTHON_INSTALL_DIR="$DATA/python" UV_PYTHON_DOWNLOADS="$1"
        TARGET="$DATA/none"
        uv_sync --dry-run 2>&1)
}

# Decides where the packages come from. Those already in the user's uv cache are not downloaded, and
# on the same disk they are hard links that take no extra space.
plan() {
    CACHE="$DATA/cache"
    SHARED=no
    TOTAL=0
    PENDING=0
    NEED_GB=12
    user_cache=$(env -u UV_NO_CONFIG "$APP/bin/uv" cache dir 2> /dev/null) || return 0
    [ -d "$user_cache" ] && [ -w "$user_cache" ] || return 0
    [ "$(stat -c %d "$user_cache")" = "$(stat -c %d "$DATA")" ] || return 0
    out=$(preview never) || {
        echo "Checking your uv cache (gets Python 3.12 first, about 33 MB)..."
        out=$(preview automatic) || return 0
    }
    TOTAL=$(echo "$out" | sed -n 's/^Would install \([0-9]*\) package.*/\1/p')
    PENDING=$(echo "$out" | sed -n 's/^Would download \([0-9]*\) package.*/\1/p')
    TOTAL=${TOTAL:-0}
    PENDING=${PENDING:-0}
    # With little to reuse, a private cache is better: it is deleted at the end.
    if [ "$TOTAL" -gt 0 ] && [ $((PENDING * 2)) -lt "$TOTAL" ]; then
        CACHE="$user_cache"
        SHARED=yes
        NEED_GB=$((4 + 8 * PENDING / TOTAL))
    fi
}

install_env() {
    exec 9> "$DATA/setup.lock"
    flock -n 9 || { echo "Error: another zgen-setup is already running" >&2; return 1; }
    free=$(df -Pk "$DATA" | awk 'NR == 2 { print int($4 / 1048576) }')
    if [ "$free" -lt "$NEED_GB" ]; then
        echo "Error: $NEED_GB GB of free space are needed in $DATA, and there are $free" >&2
        return 1
    fi
    rm -f "$STAMP"
    # The private cache is kept if this fails, so running it again does not download everything twice.
    (UV_CACHE_DIR="$CACHE"; UV_PYTHON_INSTALL_DIR="$DATA/python"
        export UV_CACHE_DIR UV_PYTHON_INSTALL_DIR; uv_sync) || {
        echo "Error: the installation failed. Run zgen-setup again to continue" >&2
        return 1
    }
    echo "$APP/src" > "$VENV/lib/python3.12/site-packages/zgenerator.pth" || return 1
    deps_hash > "$STAMP" || return 1
    rm -rf "$DATA/cache" # only the private one, never the user's
    echo "zgenerator is ready."
}

setup() {
    if ready; then
        echo "zgenerator is already set up in $DATA"
        return 0
    fi
    mkdir -p "$DATA"
    plan
    echo "zgenerator needs PyTorch, CUDA and other libraries. They will be installed only for your"
    echo "user, in $DATA"
    if [ "$SHARED" = yes ]; then
        echo "  Already in your uv cache, reused: $((TOTAL - PENDING)) of $TOTAL packages"
        echo "  To download: $PENDING packages and, if missing, Python 3.12"
    else
        echo "  To download: about 4 GB. On disk: 8 GB"
    fi
    if [ -e /usr/local/cuda ] || command -v nvcc > /dev/null; then
        echo "  Your system's CUDA is not used or changed: PyTorch needs its own exact versions, plus"
        echo "  libraries that the CUDA Toolkit does not include, such as cuDNN."
    fi
    if [ "${1:-}" != "--yes" ]; then
        printf 'Continue? [Y/n] '
        read -r answer || answer=n
        case "$answer" in
            "" | y | Y | yes) ;;
            *)
                echo "Cancelled."
                [ -d "$VENV" ] || rm -rf "$DATA/python"
                rmdir "$DATA" 2> /dev/null || true
                return 1
                ;;
        esac
    fi
    (install_env)
}

if [ "$NAME" = zgen-setup ]; then
    case "${1:-}" in
        "" | --yes) setup "$@" ;;
        --remove)
            rm -rf "$VENV" "$DATA/python" "$DATA/cache" "$DATA/pycache"
            rm -f "$STAMP" "$DATA/setup.lock"
            rmdir "$DATA" 2>/dev/null || true
            echo "Removed. The models stay in ~/.cache/huggingface, and your uv cache and queue are not touched."
            ;;
        --gui) # opened in a terminal by zgen-gui
            shift
            if setup; then
                setsid -f zgen-gui "$@" > /dev/null 2>&1 < /dev/null
            else
                printf 'Press Enter to close '
                read -r _ || true
            fi
            ;;
        *) echo "usage: zgen-setup [--yes | --remove]" ;;
    esac
    exit
fi

if ! ready; then
    if [ -t 0 ] && [ -t 2 ]; then
        setup >&2
    elif [ "$NAME" = zgen-gui ] && command -v x-terminal-emulator > /dev/null; then
        exec x-terminal-emulator -e zgen-setup --gui "$@"
    else
        echo "Error: zgenerator is not set up yet. Run 'zgen-setup' in a terminal" >&2
        exit 1
    fi
fi

unset PYTHONPATH PYTHONHOME
# Never in /usr/lib: as root, those files would be left behind when the package is removed.
export PYTHONPYCACHEPREFIX="$DATA/pycache"
case "$NAME" in
    zgen-gui) MODULE=zgenerator.gui ;;
    zgen-view) MODULE=zgenerator.viewer ;;
    zgen-queue) MODULE=zgenerator.jobs ;;
    *) MODULE=zgenerator.cli ;;
esac
exec "$VENV/bin/python" -m "$MODULE" "$@"
