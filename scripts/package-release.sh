#!/usr/bin/env bash
# Assemble a GitHub-release folder for xxq:
#   xxq-<version>-linux-x64-cuda.tar.gz, install.sh, install-manifest.txt, SHA256SUMS.txt
# Usage: scripts/package-release.sh [version] [output-dir]
# Environment: XXQ_REPO (default xxq-dev/xxq) is baked into install.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-$(tr -d '[:space:]' < "$ROOT/VERSION")}"
VERSION="${VERSION#v}"
OUT="${2:-$ROOT/dist}"
REPO="${XXQ_REPO:-xxq-dev/xxq}"
PKG="xxq-${VERSION}-linux-x64-cuda"

if ! printf '%s' "$VERSION" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$'; then
  echo "package-release: bad version '$VERSION'" >&2; exit 2
fi
for f in "$ROOT/build/xxq-engine" "$ROOT/build/xxq-info" "$ROOT/xxq" "$ROOT/server/serve/server.py" "$ROOT/scripts/install.sh"; do
  [ -f "$f" ] || { echo "package-release: missing $f (run 'make' first)" >&2; exit 1; }
done
[ -x "$ROOT/build/xxq-engine" ] || { echo "package-release: build/xxq-engine is not executable" >&2; exit 1; }

work="$(mktemp -d "${TMPDIR:-/tmp}/xxq-package.XXXXXX")"
trap 'rm -rf "$work"' EXIT
stage="$work/$PKG"
mkdir -p "$stage/bin" "$stage/lib" "$stage/server" "$stage/docs" "$stage/assets" "$OUT"

install -m 755 "$ROOT/build/xxq-engine" "$stage/bin/xxq-engine"
install -m 755 "$ROOT/build/xxq-info" "$stage/bin/xxq-info"
install -m 755 "$ROOT/xxq" "$stage/bin/xxq"
cp -a "$ROOT/server/." "$stage/server/"
find "$stage/server" -type d -name __pycache__ -prune -exec rm -rf {} +
find "$stage/server" -type f -name '*.pyc' -delete
install -m 644 "$ROOT/README.md" "$ROOT/USAGE.md" "$ROOT/LICENSE" "$ROOT/NOTICE" "$ROOT/VERSION" "$stage/"
install -m 644 "$ROOT/docs/BUILD.md" "$stage/docs/BUILD.md"
cp -a "$ROOT/assets/." "$stage/assets/"

# Bundle liburing so the engine runs without installing liburing on the target machine.
uring="$(ldd "$ROOT/build/xxq-engine" | awk '/liburing\.so/ {print $3; exit}')"
if [ -n "${uring:-}" ] && [ -f "$uring" ]; then
  cp -L "$uring" "$stage/lib/$(basename "$uring")"
  chmod 644 "$stage/lib/$(basename "$uring")"
fi

archive="$PKG.tar.gz"
tar -czf "$OUT/$archive" -C "$work" "$PKG"

# install.sh carries the repository's default release feed.
install_file="$OUT/install.sh"
python3 - "$ROOT/scripts/install.sh" "$install_file" "$REPO" <<'PY'
import sys
from pathlib import Path
src, dst, repo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
text = src.read_text(encoding="utf-8")
old = 'REPO_DEFAULT="xxq-dev/xxq"'
if old not in text:
    raise SystemExit("package-release: REPO_DEFAULT line not found in install.sh")
text = text.replace(old, f'REPO_DEFAULT="{repo}"', 1)
dst.write_text(text, encoding="utf-8")
dst.chmod(0o755)
PY

if command -v sha256sum >/dev/null 2>&1; then
  sha() { sha256sum "$1" | cut -d' ' -f1; }
else
  sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi
archive_sha="$(sha "$OUT/$archive")"
archive_size="$(wc -c < "$OUT/$archive" | tr -d ' ')"
printf 'linux-x86_64 %s %s %s %s\n' "$VERSION" "$archive" "$archive_sha" "$archive_size" > "$OUT/install-manifest.txt"

( cd "$OUT" && sha256sum "$archive" install.sh install-manifest.txt > SHA256SUMS.txt )
echo "packaged $PKG in $OUT"
ls -lh "$OUT/xxq-${VERSION}-linux-x64-cuda.tar.gz" "$OUT/install.sh" "$OUT/install-manifest.txt" "$OUT/SHA256SUMS.txt"
