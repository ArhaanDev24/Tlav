#!/usr/bin/env bash
# Tlav installer for macOS and Linux.
#
#   curl -fsSL https://www.tlav.online/install.sh | bash
#
# Needs only Python 3.8+ (no git). Creates ~/.tlav/venv and links `tlav` into ~/.local/bin.
set -euo pipefail

SOURCE="${TLAV_SOURCE:-https://github.com/ArhaanDev24/Tlav/archive/refs/heads/main.zip}"
VERSION_URL="${TLAV_VERSION_URL:-https://raw.githubusercontent.com/ArhaanDev24/Tlav/main/tlav/__init__.py}"
TLAV_HOME="${TLAV_HOME:-$HOME/.tlav}"
BIN_DIR="$HOME/.local/bin"

PY="$(command -v python3 || true)"
if [ -z "$PY" ]; then
  echo "Python 3.8+ is required. On macOS: https://www.python.org/downloads/macos/" >&2
  exit 1
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' || {
  echo "Python 3.8+ is required (found $("$PY" --version))." >&2; exit 1; }

if [ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ] && ! xcode-select -p >/dev/null 2>&1; then
  echo "Intel Mac detected: Apple's command line tools are needed to build the AI engine."
  echo "Starting their installer; re-run this script when it finishes."
  xcode-select --install || true
  exit 0
fi

# From a checkout (./install.sh), install that folder; piped from the website, download the latest Tlav.
SRC_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
TARGET="$SOURCE"
if [ -n "$SRC_DIR" ] && [ -f "$SRC_DIR/pyproject.toml" ]; then TARGET="$SRC_DIR"; fi

VPY="$TLAV_HOME/venv/bin/python"
UPDATING=""
# Already installed? Say so, and only download when there's a newer version.
if [ "$TARGET" = "$SOURCE" ] && [ -x "$VPY" ] && HAVE="$("$VPY" -c 'import tlav; print(tlav.__version__)' 2>/dev/null)"; then
  echo "Tlav $HAVE is already installed. Checking for updates..."
  LATEST="$( (curl -fsSL --max-time 10 "$VERSION_URL" 2>/dev/null || true) | sed -n 's/^__version__ *= *"\([0-9][0-9.]*\)".*/\1/p' | head -1)"
  if [ -z "$LATEST" ]; then
    echo "Couldn't check for updates right now (no internet?). Your Tlav still works: just type  tlav"
    exit 0
  fi
  if "$VPY" -c 'import sys; v = lambda s: tuple(int(x) for x in s.split(".")); sys.exit(0 if v(sys.argv[1]) > v(sys.argv[2]) else 1)' "$LATEST" "$HAVE"; then
    echo "Tlav $LATEST is out. Updating..."
    UPDATING=1
  else
    mkdir -p "$BIN_DIR"
    ln -sf "$TLAV_HOME/venv/bin/tlav" "$BIN_DIR/tlav"
    echo "That's the newest version. Just type  tlav"
    exit 0
  fi
fi

mkdir -p "$TLAV_HOME" "$BIN_DIR"
if [ -z "$UPDATING" ]; then
  "$PY" -m venv "$TLAV_HOME/venv" || {
    echo "Could not create a Python environment. On Ubuntu/Debian run: sudo apt install python3-venv" >&2; exit 1; }
fi
echo "Getting Tlav..."
"$VPY" -m pip install --quiet --disable-pip-version-check --upgrade --force-reinstall "$TARGET"
ln -sf "$TLAV_HOME/venv/bin/tlav" "$BIN_DIR/tlav"

echo
if [ -n "$UPDATING" ]; then
  # the new version may use another AI engine build (computers in a cluster must match)
  "$TLAV_HOME/venv/bin/tlav" install-runtime --if-changed || true
  echo "Updated to Tlav $("$VPY" -c 'import tlav; print(tlav.__version__)'). Your models and settings are kept. Type  tlav"
else
  "$TLAV_HOME/venv/bin/tlav" welcome 2>/dev/null || {
    echo "Tlav installed. Next, just type:"
    echo "  tlav          # picks, installs and runs the best model for this computer, then opens the chat"
  }
fi
# Make sure `tlav` is found in new terminals.
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *)
    case "$(basename "${SHELL:-sh}")" in
      zsh) RC="$HOME/.zshrc" ;;
      bash) if [ "$(uname)" = "Darwin" ]; then RC="$HOME/.bash_profile"; else RC="$HOME/.bashrc"; fi ;;
      *) RC="$HOME/.profile" ;;
    esac
    LINE="export PATH=\"$BIN_DIR:\$PATH\""
    if ! grep -qsF "$LINE" "$RC"; then printf '\n# Added by the Tlav installer\n%s\n' "$LINE" >> "$RC"; fi
    echo
    echo "Added $BIN_DIR to your PATH in $RC. Open a new terminal, or run this once now:"
    echo "  $LINE"
    ;;
esac
