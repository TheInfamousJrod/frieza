#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <version> [output-dir]" >&2
  exit 1
fi

VERSION="${1#v}"
OUT_DIR="${2:-dist}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! "$VERSION" =~ ^[0-9][0-9A-Za-z.+~-]*$ ]]; then
  echo "Invalid Debian package version: $VERSION" >&2
  exit 1
fi

if [[ -z "${SOURCE_DATE_EPOCH:-}" ]]; then
  if git -C "$ROOT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    SOURCE_DATE_EPOCH="$(git -C "$ROOT_DIR" log -1 --format=%ct)"
  else
    SOURCE_DATE_EPOCH="1700000000"
  fi
fi
export SOURCE_DATE_EPOCH

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p \
  "$STAGE/DEBIAN" \
  "$STAGE/usr/bin" \
  "$STAGE/usr/share/frieza/frieza" \
  "$STAGE/usr/share/man/man1" \
  "$STAGE/usr/share/doc/frieza" \
  "$OUT_DIR"

# Copy all package Python modules recursively (preserving subpackages like comm/).
while IFS= read -r -d '' mod; do
  rel="${mod#"$ROOT_DIR/src/frieza/"}"
  install -D -m 0644 "$mod" "$STAGE/usr/share/frieza/frieza/$rel"
done < <(find "$ROOT_DIR/src/frieza" -type f -name '*.py' -print0 | sort -z)

cat > "$STAGE/usr/bin/frieza" <<'EOF'
#!/usr/bin/python3
import sys
sys.path.insert(0, "/usr/share/frieza")
from frieza.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
EOF
chmod 0755 "$STAGE/usr/bin/frieza"

install -m 0644 "$ROOT_DIR/LICENSE" "$STAGE/usr/share/doc/frieza/copyright"
if [[ -f "$ROOT_DIR/packaging/frieza.1" ]]; then
  gzip -n9c "$ROOT_DIR/packaging/frieza.1" > "$STAGE/usr/share/man/man1/frieza.1.gz"
  chmod 0644 "$STAGE/usr/share/man/man1/frieza.1.gz"
fi

cat > "$STAGE/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if command -v py3compile >/dev/null 2>&1; then
    py3compile /usr/share/frieza/frieza || true
fi
exit 0
EOF
chmod 0755 "$STAGE/DEBIAN/postinst"

cat > "$STAGE/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e
if command -v py3clean >/dev/null 2>&1; then
    py3clean /usr/share/frieza/frieza || true
fi
exit 0
EOF
chmod 0755 "$STAGE/DEBIAN/prerm"

INSTALLED_SIZE="$(du -sk "$STAGE/usr" | awk '{print $1}')"

cat > "$STAGE/DEBIAN/control" <<EOF
Package: frieza
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: all
Installed-Size: ${INSTALLED_SIZE}
Depends: python3 (>= 3.10)
Recommends: pciutils, dmidecode
Maintainer: Jared <69087334+TheInfamousJrod@users.noreply.github.com>
Homepage: https://github.com/TheInfamousJrod/frieza
Description: Linux RTX 3090 (SM86) LLM optimization suite
 Scans Linux rigs for RTX 3090 eligibility (CUDA P0 memory lock, CPU
 governor, V/F undervolt and power caps, kernel PCIe/IOMMU flags, ReBAR,
 Tensor Core unlock, BAR1 PCIe P2P + NVLink4), enforces hardware safety
 guardrails, runs stress and 30-minute thermal soak certification, installs
 reversible vLLM/SGLang communicators, and exports sanitized shareable
 before/after results cards.
EOF

# Normalize mtimes for reproducible .deb builds.
find "$STAGE" -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} +

DEB_PATH="${OUT_DIR}/frieza_${VERSION}_all.deb"
dpkg-deb --root-owner-group --build "$STAGE" "$DEB_PATH"
echo "Built ${DEB_PATH} (SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH})"
