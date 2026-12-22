#!/bin/sh
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
#
# Installed as zgen, zgen-gui, zgen-view and zgen-setup. PyTorch and CUDA do not fit in a .deb, so
# each user gets their own Python environment, with the exact versions of uv.lock, on first use.
set -eu

APP=/usr/lib/zgenerator
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/zgenerator"
VENV="$DATA/venv"
STAMP="$DATA/lock.sha256"
NEED_GB=12
NAME=$(basename "$0")

ready() {
    [ -x "$VENV/bin/python" ] && [ -f "$STAMP" ] && (cd "$APP" && sha256sum --status -c "$STAMP") 2>/dev/null
}

install_env() {
    mkdir -p "$DATA"
    exec 9> "$DATA/setup.lock"
    flock -n 9 || { echo "Error: another zgen-setup is already running" >&2; return 1; }
    free=$(df -Pk "$DATA" | awk 'NR == 2 { print int($4 / 1048576) }')
    if [ "$free" -lt "$NEED_GB" ]; then
        echo "Error: $NEED_GB GB of free space are needed in $DATA, and there are $free" >&2
        return 1
    fi
    rm -f "$STAMP"
    # The cache is kept if this fails, so running it again does not download everything twice.
    env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME \
        UV_CACHE_DIR="$DATA/cache" UV_PYTHON_INSTALL_DIR="$DATA/python" UV_PROJECT_ENVIRONMENT="$VENV" \
        UV_PYTHON_PREFERENCE=only-managed UV_NO_CONFIG=1 \
        "$APP/bin/uv" sync --project "$APP" --frozen --no-dev --no-install-project --python 3.12 || {
        echo "Error: the installation failed. Run zgen-setup again to continue" >&2
        return 1
    }
    echo "$APP/src" > "$VENV/lib/python3.12/site-packages/zgenerator.pth" || return 1
    (cd "$APP" && sha256sum uv.lock) > "$STAMP" || return 1
    rm -rf "$DATA/cache"
    echo "zgenerator is ready."
}

setup() {
    if ready; then
        echo "zgenerator is already set up in $DATA"
        return 0
    fi
    echo "zgenerator needs PyTorch, CUDA and other libraries: about 4 GB to download and 8 GB on disk."
    echo "They will be installed only for your user, in $DATA"
    if [ "${1:-}" != "--yes" ]; then
        printf 'Continue? [Y/n] '
        read -r answer || answer=n
        case "$answer" in
            "" | y | Y | yes) ;;
            *) echo "Cancelled."; return 1 ;;
        esac
    fi
    (install_env)
}

if [ "$NAME" = zgen-setup ]; then
    case "${1:-}" in
        "" | --yes) setup "$@" ;;
        --remove)
            rm -rf "$VENV" "$DATA/python" "$DATA/cache"
            rm -f "$STAMP" "$DATA/setup.lock"
            rmdir "$DATA" 2>/dev/null || true
            echo "Removed. The models stay in the Hugging Face cache (~/.cache/huggingface)."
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
case "$NAME" in
    zgen-gui) MODULE=zgenerator.gui ;;
    zgen-view) MODULE=zgenerator.viewer ;;
    *) MODULE=zgenerator.cli ;;
esac
exec "$VENV/bin/python" -m "$MODULE" "$@"
