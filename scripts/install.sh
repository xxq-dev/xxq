#!/bin/sh
# xxq installer for Linux x86_64 (NVIDIA GPU).
#
#     curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/xxq-dev/xxq/releases/latest/download/install.sh -o install.sh && sh install.sh
#
# What it does:
#   1. downloads install-manifest.txt from the release feed and checks the archive's SHA-256;
#   2. unpacks it into ${XDG_DATA_HOME:-~/.local/share}/xxq/<version> (no sudo, nothing outside your home);
#   3. links ~/.local/bin/xxq -> the installed launcher.
#
# Settings (all optional):
#   XXQ_FEED      release folder URL (default: this repository's latest GitHub release)
#   XXQ_DATA_DIR  install root (default: ~/.local/share/xxq)
#   XXQ_BIN_DIR   where the xxq link goes (default: ~/.local/bin)
set -eu

REPO_DEFAULT="xxq-dev/xxq"
REPO="${XXQ_REPO:-$REPO_DEFAULT}"
FEED="${XXQ_FEED:-https://github.com/$REPO/releases/latest/download}"
FEED="${FEED%/}"
DATA_DIR="${XXQ_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/xxq}"
BIN_DIR="${XXQ_BIN_DIR:-$HOME/.local/bin}"

say() { printf '%s\n' "$*"; }
die() { printf 'xxq installer: %s\n' "$*" >&2; exit 1; }

main() {
  if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fsSL --connect-timeout 15 --speed-limit 1 --speed-time 60 --retry 1 --retry-delay 2 -o "$2" "$1"; }
  elif command -v wget >/dev/null 2>&1; then
    if wget --help 2>&1 | grep -q -- '--connect-timeout'; then
      fetch() { wget -q --dns-timeout=15 --connect-timeout=15 --read-timeout=60 --tries=2 --waitretry=2 -O "$2" "$1"; }
    else
      fetch() { wget -q -T 60 -O "$2" "$1"; }
    fi
  else
    die "neither curl nor wget is installed. Install one (for example: sudo apt install curl) and run this again."
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    sha() { sha256sum "$1" | cut -d' ' -f1; }
  elif command -v shasum >/dev/null 2>&1; then
    sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
  else
    die "no sha256sum or shasum was found. Install coreutils and run this again."
  fi
  command -v tar >/dev/null 2>&1 || die "tar is not installed; install it and run this again."

  os=$(uname -s); arch=$(uname -m)
  case "$os-$arch" in
    Linux-x86_64|Linux-amd64) platform=linux-x86_64 ;;
    *) die "this computer ($os $arch) is not supported. xxq ships for Linux x86_64 with an NVIDIA GPU." ;;
  esac

  gpu=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) || names=""
    case "$names" in *[Ff]ailed*|*NVIDIA-SMI*|*"couldn't communicate"*|*"No devices"*) names="" ;; esac
    [ -n "$names" ] && gpu=$(printf '%s\n' "$names" | sed 's/^ *//; s/ *$//' | awk 'NF { c[$0]++; if (!($0 in o)) { o[$0] = ++n; k[n] = $0 } } END { for (i = 1; i <= n; i++) printf "%s%s%s", (i > 1 ? ", " : ""), (c[k[i]] > 1 ? c[k[i]] " x " : ""), k[i]; printf "\n" }')
  fi
  say "xxq installer"
  say "  This computer: $os $arch${gpu:+, graphics: $gpu}"
  if [ -z "$gpu" ]; then
    say "  Note: no NVIDIA GPU was detected. xxq needs an NVIDIA driver and an Ampere-or-newer GPU to run."
  fi
  say "  Release folder: $FEED"

  work=$(mktemp -d "${TMPDIR:-/tmp}/xxq-install.XXXXXX") || die "cannot make a temporary folder"
  trap 'rm -rf "$work"' EXIT INT TERM
  host=$(printf '%s' "$FEED" | sed -n 's#^[A-Za-z][A-Za-z0-9+.-]*://\([^/:]*\).*#\1#p')
  host=${host:-$FEED}

  fetch "$FEED/install-manifest.txt" "$work/manifest.txt" || die "$host did not answer (or this computer is offline). Nothing was installed."
  line=$(awk -v p="$platform" '{ sub(/\r$/, "") } $1 == p { print; exit }' "$work/manifest.txt")
  [ -n "$line" ] || die "this release has no archive for $platform."
  set -- $line
  version=$2; rel=$3; want=$4; size=${5:-0}
  say "  xxq $version ($(( (size + 1048575) / 1048576 )) MB)"
  say "Downloading…"
  fetch "$FEED/$rel" "$work/xxq.tar.gz" || die "the download stopped: $host did not answer, or no data came for 60 seconds. Run the same line again; nothing was installed."
  got=$(sha "$work/xxq.tar.gz")
  [ "$got" = "$want" ] || die "the download does not match the release checksum (got $got, wanted $want). Nothing was installed; try again."
  say "  Checksum ok."

  dest="$DATA_DIR/$version"
  mkdir -p "$DATA_DIR" "$BIN_DIR"
  rm -rf "$dest.incoming"; mkdir -p "$dest.incoming"
  tar -xzf "$work/xxq.tar.gz" -C "$dest.incoming" || die "the archive could not be unpacked (is the disk full?). Nothing was installed."
  if [ ! -f "$dest.incoming/bin/xxq" ]; then
    inner=$(find "$dest.incoming" -mindepth 1 -maxdepth 1 -type d | head -1)
    if [ -n "$inner" ] && [ -f "$inner/bin/xxq" ]; then
      rm -rf "$dest.inner"
      mv "$inner" "$dest.inner" && rm -rf "$dest.incoming" && mv "$dest.inner" "$dest.incoming"
    fi
  fi
  if [ ! -f "$dest.incoming/bin/xxq" ] || [ ! -f "$dest.incoming/bin/xxq-engine" ]; then
    rm -rf "$dest.incoming"; die "the archive does not look like an xxq release. Nothing was installed."
  fi
  chmod +x "$dest.incoming/bin/xxq" "$dest.incoming/bin/xxq-engine" "$dest.incoming/bin/xxq-info" 2>/dev/null || true

  rm -rf "$dest"
  mv "$dest.incoming" "$dest"
  ln -sfn "$dest" "$DATA_DIR/current"
  link="$BIN_DIR/xxq"
  if [ -e "$link" ] || [ -L "$link" ]; then
    case "$(readlink "$link" 2>/dev/null || true)" in
      "$DATA_DIR"/*/bin/xxq|"$DATA_DIR/current/bin/xxq") ;;
      *)
        kept="$link.before-xxq"; n=1
        while [ -e "$kept" ] || [ -L "$kept" ]; do n=$((n + 1)); kept="$link.before-xxq-$n"; done
        mv "$link" "$kept" || die "$link is not xxq's and could not be moved aside. Move it yourself, or set XXQ_BIN_DIR."
        say "Note: $link was another program and is kept as $kept."
        ;;
    esac
  fi
  ln -sfn "$DATA_DIR/current/bin/xxq" "$link"

  # Add BIN_DIR to shell PATH configs automatically if not already on PATH.
  path_updated=""
  case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *)
      add_line() {
        rc="$1"; line="$2"
        if [ -f "$rc" ] && grep -qF "$BIN_DIR" "$rc" 2>/dev/null; then
          return 0
        fi
        mkdir -p "$(dirname "$rc")" 2>/dev/null || return 0
        printf '\n# Added by xxq installer\n%s\n' "$line" >> "$rc" 2>/dev/null || return 0
        path_updated="${path_updated:+$path_updated, }$rc"
      }
      if [ -f "$HOME/.bashrc" ] || [ "${SHELL##*/}" = "bash" ]; then
        add_line "$HOME/.bashrc" "export PATH=\"$BIN_DIR:\$PATH\""
      fi
      if [ -f "$HOME/.zshrc" ] || [ "${SHELL##*/}" = "zsh" ]; then
        add_line "$HOME/.zshrc" "export PATH=\"$BIN_DIR:\$PATH\""
      fi
      if [ -d "$HOME/.config/fish" ] || [ "${SHELL##*/}" = "fish" ]; then
        add_line "$HOME/.config/fish/config.fish" "fish_add_path \"$BIN_DIR\""
      fi
      if [ -z "$path_updated" ] && [ -f "$HOME/.profile" ]; then
        add_line "$HOME/.profile" "export PATH=\"$BIN_DIR:\$PATH\""
      fi
      ;;
  esac

  say "Installed xxq $version."
  py_ok=0
  py_ver=""
  if command -v python3 >/dev/null 2>&1; then
    py_ver=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "")
    if python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      py_ok=1
    fi
  fi
  if [ "$py_ok" = "1" ]; then
    say "  Python $py_ver detected (no pip packages needed)."
    if command -v xxq >/dev/null 2>&1 && [ "$(command -v xxq)" = "$link" ]; then
      say "  Run: xxq serve --model /path/to/Qwen4-35B-A3B-EXL3-v3-24GB"
    elif [ -n "$path_updated" ]; then
      say "  Added $BIN_DIR to PATH in: $path_updated"
      say "  Restart your shell, then run: xxq serve --model /path/to/Qwen4-35B-A3B-EXL3-v3-24GB"
    else
      say "  Run: $link serve --model /path/to/Qwen4-35B-A3B-EXL3-v3-24GB"
    fi
  else
    if [ -n "$py_ver" ]; then
      say "  IMPORTANT: Python $py_ver was found, but xxq serve requires Python 3.10 or newer."
    else
      say "  IMPORTANT: Python 3.10+ was not found. xxq serve requires Python 3.10 or newer (no pip packages needed)."
    fi
    say "  Install Python 3.10+ before running 'xxq serve' (e.g. sudo apt install python3 / sudo dnf install python3 / sudo pacman -S python)."
    say "  (The native engine binary itself works without Python via '$link engine ...'.)"
  fi
  say "  Model (once, about 30 GiB):"
  say "    pip install -U 'huggingface_hub[cli]'"
  say "    hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB --local-dir ~/models/Qwen4-35B-A3B-EXL3-v3-24GB"
}

main "$@"
