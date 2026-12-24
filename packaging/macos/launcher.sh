#!/bin/sh
# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
#
# Run as zgen, zgen-gui, zgen-view, zgen-queue and zgen-setup, links in the bin folder of the app. PyTorch
# does not fit in it, so each user gets their own Python environment, with the exact versions of
# uv.lock, on first use. It does the same as packaging/deb/launcher.sh.
set -eu

self=$0
while [ -L "$self" ]; do
    link=$(readlink "$self")
    case "$link" in /*) self=$link ;; *) self=$(dirname "$self")/$link ;; esac
done
APP=$(cd "$(dirname "$self")" && pwd -P)
DATA="${XDG_DATA_HOME:-$HOME/Library/Application Support}/zgenerator"
VENV="$DATA/venv"
STAMP="$DATA/lock.sha256"
NEED_GB=5
PLUGINS=/Library/OFX/Plugins
BUNDLE=ZGen.ofx.bundle
NAME=$(basename "$0")

ready() {
    [ -x "$VENV/bin/python" ] && [ -x "$DATA/tools/ffprobe" ] && cmp -s "$STAMP" "$APP/deps.sha256"
}

install_env() {
    free=$(df -Pk "$DATA" | awk 'NR == 2 { print int($4 / 1048576) }')
    if [ "$free" -lt "$NEED_GB" ]; then
        echo "Error: $NEED_GB GB of free space are needed in $DATA, and there are $free" >&2
        return 1
    fi
    if ! mkdir "$DATA/setup.lock" 2> /dev/null; then
        if kill -0 "$(cat "$DATA/setup.lock/pid" 2> /dev/null)" 2> /dev/null; then
            echo "Error: another zgen-setup is already running" >&2
            return 1
        fi
    fi
    echo $$ > "$DATA/setup.lock/pid"
    rm -f "$STAMP"
    # Copied without the mark of downloaded files, which would block them one by one.
    rm -rf "$DATA/tools"
    cp -RX "$APP/tools" "$DATA/tools" || return 1
    # The cache is kept if this fails, so running it again does not download everything twice.
    env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME \
        UV_CACHE_DIR="$DATA/cache" UV_PYTHON_INSTALL_DIR="$DATA/python" UV_PROJECT_ENVIRONMENT="$VENV" \
        UV_NO_CONFIG=1 UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_INSTALL_BIN=0 \
        "$DATA/tools/uv" sync --project "$APP" --frozen --no-dev --no-install-project --python 3.12 || {
        echo "Error: the installation failed. Run zgen-setup again to continue" >&2
        return 1
    }
    cp "$APP/deps.sha256" "$STAMP" || return 1
    rm -rf "$DATA/cache" "$DATA/setup.lock"
    echo "zgenerator is ready."
}

setup() {
    if ready; then
        echo "zgenerator is already set up in $DATA"
        return 0
    fi
    mkdir -p "$DATA"
    echo "zgenerator needs PyTorch and other libraries. They will be installed only for your user, in"
    echo "$DATA"
    echo "  To download: about 0.5 GB. On disk: 2 GB"
    if [ "${1:-}" != "--yes" ]; then
        printf 'Continue? [Y/n] '
        read -r answer || answer=n
        case "$answer" in
            "" | y | Y | yes) ;;
            *)
                echo "Cancelled."
                rmdir "$DATA" 2> /dev/null || true
                return 1
                ;;
        esac
    fi
    install_env
}

# The OpenFX plugin goes in a folder of the system: without permission, macOS asks for an administrator.
plugin() { # --ofx or --remove-ofx
    if [ "$1" = --ofx ]; then
        case "$APP" in # where the plugin looks for zgenerator
            /Applications/zgenerator.app/* | "$HOME"/Applications/zgenerator.app/*) ;;
            *)
                echo "Error: move zgenerator to the Applications folder first" >&2
                return 1
                ;;
        esac
    elif [ ! -e "$PLUGINS/$BUNDLE" ]; then
        echo "The OpenFX plugin is not installed."
        return 0
    fi
    if [ "$(id -u)" = 0 ]; then
        change_plugin "$1" || return 1
    else
        echo "macOS asks for an administrator, to change $PLUGINS"
        osascript - "$APP/bin/zgen-setup" "$1" "$HOME" > /dev/null << 'EOF' || return 1
on run {setup, action, home}
    do shell script "HOME=" & quoted form of home & " " & quoted form of setup & " " & action with administrator privileges
end run
EOF
    fi
    if [ "$1" = --ofx ]; then
        echo "OpenFX plugin installed. Restart DaVinci Resolve or the program where you use it."
    else
        echo "OpenFX plugin removed."
    fi
}

change_plugin() {
    umask 022
    if [ "$1" = --ofx ]; then
        # Next to it and then renamed: a program may have the old one open.
        mkdir -p "$PLUGINS" && rm -rf "$PLUGINS/.$BUNDLE.new" &&
            cp -RX "$APP/ofx/$BUNDLE" "$PLUGINS/.$BUNDLE.new" || return 1
    fi
    rm -rf "${PLUGINS:?}/$BUNDLE" || return 1
    [ "$1" != --ofx ] || mv "$PLUGINS/.$BUNDLE.new" "$PLUGINS/$BUNDLE"
}

offer_plugin() {
    if diff -r "$APP/ofx/$BUNDLE" "$PLUGINS/$BUNDLE" > /dev/null 2>&1; then return 0; fi
    printf 'Install the OpenFX plugin for DaVinci Resolve and other programs? [y/N] '
    read -r answer || answer=n
    case "$answer" in
        y | Y | yes | s | S | si) plugin --ofx || echo "To try again: $APP/bin/zgen-setup --ofx" ;;
    esac
}

if [ "$NAME" = zgen-setup ]; then
    case "${1:-}" in
        "" | --yes) setup "$@" ;;
        --remove)
            rm -rf "$VENV" "$DATA/python" "$DATA/cache" "$DATA/pycache" "$DATA/tools" "$DATA/setup.lock"
            rm -f "$STAMP" "$DATA/setup.command"
            rmdir "$DATA" 2> /dev/null || true
            echo "Removed. The downloaded models and your queue are not touched."
            [ ! -e "$PLUGINS/$BUNDLE" ] || plugin --remove-ofx
            ;;
        --ofx | --remove-ofx) plugin "$1" ;;
        --gui) # opened in Terminal by zgen-gui
            if setup; then
                offer_plugin
                open "$(dirname "$(dirname "$APP")")"
            else
                printf 'Press Enter to close '
                read -r _ || true
            fi
            ;;
        *) echo "usage: zgen-setup [--yes | --remove | --ofx | --remove-ofx]" ;;
    esac
    exit
fi

if [ "$NAME" = zgen-gui ] && [ ! -t 2 ]; then
    # Opened from the disk image or from Downloads, macOS runs a temporary copy.
    case "$APP" in
        /Volumes/* | */AppTranslocation/*)
            osascript -e 'display alert "zgenerator" message "Move zgenerator to the Applications folder and open it from there.\n\nMueve zgenerator a la carpeta Aplicaciones y ábrelo desde ahí."' > /dev/null
            exit 1
            ;;
    esac
fi

if ! ready; then
    if [ -t 0 ] && [ -t 2 ]; then
        setup >&2
    elif [ "$NAME" = zgen-gui ]; then
        mkdir -p "$DATA"
        printf '#!/bin/sh\nexec "%s/bin/zgen-setup" --gui\n' "$APP" > "$DATA/setup.command"
        chmod +x "$DATA/setup.command"
        exec open -a Terminal "$DATA/setup.command"
    else
        echo "Error: zgenerator is not set up yet. Open it once, or run zgen-setup in a terminal" >&2
        exit 1
    fi
fi

unset PYTHONHOME
export PYTHONPATH="$APP/src" # not a file in the environment: the app may be moved
export PYTHONPYCACHEPREFIX="$DATA/pycache"
export PATH="$DATA/tools:$PATH"
case "$NAME" in
    zgen-gui) MODULE=zgenerator.gui ;;
    zgen-view) MODULE=zgenerator.viewer ;;
    zgen-queue) MODULE=zgenerator.jobs ;;
    *) MODULE=zgenerator.cli ;;
esac
exec "$VENV/bin/python" -m "$MODULE" "$@"
