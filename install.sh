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
LOG="${TMPDIR:-/tmp}/tlav-install.log"

# Tlav's look in the terminal: an orange square that moves while it works, a green one when done.
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-dumb}" != "dumb" ]; then
  O=$'\033[38;5;209m'; G=$'\033[38;5;114m'; D=$'\033[38;5;246m'; B=$'\033[1m'; R=$'\033[0m'; FANCY=1
else
  O=""; G=""; D=""; B=""; R=""; FANCY=""
fi
LABEL_W=18
CL=""; if [ -n "$FANCY" ]; then CL=$'\r\033[K'; fi     # clear the spinner line (terminals only)
say()  { printf '%s\n' "$*"; }
done_() { printf '%s  %s■%s %-*s %s\n' "$CL" "$G" "$R" "$LABEL_W" "$1" "$2"; }
fail() { printf '%s  %s✗%s %-*s %s\n' "$CL" "$O" "$R" "$LABEL_W" "$1" "$2" >&2; }

# step "Label" "what it's doing" command args...: runs the command quietly (output in $LOG) with a
# moving square and a seconds counter; on failure shows the end of the log.
step() {
  local label="$1" note="$2"; shift 2
  if [ -z "$FANCY" ]; then
    say "  $label: $note..."
    "$@" >>"$LOG" 2>&1 || { tail -n 15 "$LOG" >&2; return 1; }
    return 0
  fi
  "$@" >>"$LOG" 2>&1 &
  local pid=$! i=0 t0=$SECONDS frames=("▝" "▗" "▖" "▘")
  while kill -0 "$pid" 2>/dev/null; do
    printf '\r\033[K  %s%s%s %-*s %s%s  %ss%s' "$O" "${frames[i % 4]}" "$R" "$LABEL_W" "$label" "$D" "$note" "$((SECONDS - t0))" "$R"
    i=$((i + 1)); sleep 0.14
  done
  if wait "$pid"; then return 0; fi
  fail "$label" "didn't finish (details: $LOG)"; tail -n 15 "$LOG" >&2; return 1
}

: >"$LOG"
say ""
say "  ${O}■${R} ${B}Tlav${R}  ${D}old PCs, new minds${R}"
say ""

PY="$(command -v python3 || true)"
if [ -z "$PY" ]; then
  fail "Python" "Python 3.8 or newer is needed. On a Mac: https://www.python.org/downloads/macos/ (3.12 works on macOS 10.9 and newer)"
  exit 1
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' || {
  fail "Python" "3.8 or newer is needed (found $("$PY" --version 2>&1))."; exit 1; }
done_ "Python" "$("$PY" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"

case "$(uname -m)" in
  i386|i486|i586|i686|armv6l|armv7l)
    fail "System" "this computer runs a 32-bit system ($(uname -m)). AI models need a 64-bit system."
    exit 1 ;;
esac

# Intel Macs on macOS 10.15 to 13.2 build the AI engine here, which needs Apple's command line tools.
# (Older macOS uses Tlav's universal engine and newer macOS a ready-made one: neither needs them.)
if [ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ] && ! xcode-select -p >/dev/null 2>&1; then
  MACV="$(sw_vers -productVersion 2>/dev/null || echo 0)"
  if "$PY" -c 'import sys; v = tuple(int(x) for x in (sys.argv[1].split(".") + ["0"])[:2]); sys.exit(0 if (10, 15) <= v < (13, 3) else 1)' "$MACV"; then
    say "  Intel Mac on macOS $MACV: Apple's command line tools are needed to build the AI engine."
    say "  Starting their installer; run this command again when it finishes."
    xcode-select --install || true
    exit 0
  fi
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
  done_ "Installed" "Tlav $HAVE"
  LATEST="$( (curl -fsSL --max-time 10 "$VERSION_URL" 2>/dev/null || true) | sed -n 's/^__version__ *= *"\([0-9][0-9.]*\)".*/\1/p' | head -1)"
  if [ -z "$LATEST" ]; then
    say "  Couldn't check for updates right now (no internet?). Your Tlav still works: just type  ${B}tlav${R}"
    exit 0
  fi
  if "$VPY" -c 'import sys; v = lambda s: tuple(int(x) for x in s.split(".")); sys.exit(0 if v(sys.argv[1]) > v(sys.argv[2]) else 1)' "$LATEST" "$HAVE"; then
    UPDATING=1
  else
    mkdir -p "$BIN_DIR"
    ln -sf "$TLAV_HOME/venv/bin/tlav" "$BIN_DIR/tlav"
    done_ "Up to date" "that's the newest version. Just type  ${B}tlav${R}"
    exit 0
  fi
fi

mkdir -p "$TLAV_HOME" "$BIN_DIR"
if [ -z "$UPDATING" ]; then
  step "Tlav's space" "making a private Python environment" "$PY" -m venv "$TLAV_HOME/venv" || {
    say "  On Ubuntu/Debian run:  sudo apt install python3-venv   then this command again." >&2; exit 1; }
  done_ "Tlav's space" "$TLAV_HOME"
fi
step "Getting Tlav" "$([ -n "$UPDATING" ] && echo "updating to $LATEST" || echo "downloading and installing")" \
  "$VPY" -m pip install --quiet --disable-pip-version-check --upgrade --force-reinstall "$TARGET" || {
  say "  Check your internet connection and run this command again." >&2; exit 1; }
ln -sf "$TLAV_HOME/venv/bin/tlav" "$BIN_DIR/tlav"
NOW="$("$VPY" -c 'import tlav; print(tlav.__version__)')"
done_ "Getting Tlav" "Tlav $NOW"

if [ -n "$UPDATING" ]; then
  # the new version may use another AI engine build (computers in a cluster must match)
  "$TLAV_HOME/venv/bin/tlav" install-runtime --if-changed || true
  done_ "Updated" "your models and settings are kept. Just type  ${B}tlav${R}"
fi

# Make sure `tlav` is found in new terminals.
case ":$PATH:" in
  *":$BIN_DIR:"*) PATH_NOTE="" ;;
  *)
    case "$(basename "${SHELL:-sh}")" in
      zsh) RC="$HOME/.zshrc" ;;
      bash) if [ "$(uname)" = "Darwin" ]; then RC="$HOME/.bash_profile"; else RC="$HOME/.bashrc"; fi ;;
      *) RC="$HOME/.profile" ;;
    esac
    LINE="export PATH=\"$BIN_DIR:\$PATH\""
    if ! grep -qsF "$LINE" "$RC"; then printf '\n# Added by the Tlav installer\n%s\n' "$LINE" >> "$RC"; fi
    done_ "Command" "tlav added to your PATH in $RC"
    PATH_NOTE="Open a new terminal (or run:  $LINE ), then type  tlav"
    ;;
esac

if [ -z "$UPDATING" ]; then
  echo
  "$TLAV_HOME/venv/bin/tlav" welcome 2>/dev/null || {
    say "  Tlav is installed. Next, just type:  ${B}tlav${R}"
  }
fi
if [ -n "${PATH_NOTE:-}" ]; then say "  $PATH_NOTE"; fi
