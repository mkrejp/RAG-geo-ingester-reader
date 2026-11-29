#!/bin/sh
# Install shared libraries required by the copied Qdrant binary.
# Fails the image build if ``ldd`` still reports any ``not found`` entries.
set -eu

QDRANT_BIN="${1:-/usr/local/bin/qdrant}"

if [ ! -e "$QDRANT_BIN" ]; then
    echo "qdrant binary missing: $QDRANT_BIN" >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive

apt-get update
# Match qdrant/qdrant CPU image extras (ca-certificates tzdata libunwind8)
# plus curl for operator healthchecks.
apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libunwind8 \
    tzdata

missing_libs() {
    ldd "$QDRANT_BIN" | awk '/not found/{print $1}'
}

soname_to_pkg() {
    case "$1" in
        libunwind*.so.*) printf '%s\n' libunwind8 ;;
        liblzma.so.*) printf '%s\n' liblzma5 ;;
        libgomp.so.*) printf '%s\n' libgomp1 ;;
        libssl.so.3 | libcrypto.so.3) printf '%s\n' libssl3 ;;
        libz.so.1) printf '%s\n' zlib1g ;;
        *) printf '\n' ;;
    esac
}

installed_apt_file=0
ensure_apt_file() {
    if [ "$installed_apt_file" -eq 0 ]; then
        apt-get install -y --no-install-recommends apt-file
        apt-file update
        installed_apt_file=1
    fi
}

pkg_for_lib() {
    lib="$1"
    mapped="$(soname_to_pkg "$lib")"
    if [ -n "$mapped" ]; then
        printf '%s\n' "$mapped"
        return 0
    fi
    ensure_apt_file
    apt-file search --regexp "/${lib}$" \
        | awk -F: '{print $1}' \
        | grep -vE -- '-(dev|dbg|udeb)$' \
        | head -n1
}

attempt=0
max_attempts=8
while [ "$attempt" -lt "$max_attempts" ]; do
    attempt=$((attempt + 1))
    missing="$(missing_libs || true)"
    if [ -z "$missing" ]; then
        break
    fi
    echo "qdrant unresolved libraries:" >&2
    echo "$missing" >&2
    for lib in $missing; do
        pkg="$(pkg_for_lib "$lib" || true)"
        if [ -z "$pkg" ]; then
            echo "no Debian package found for $lib" >&2
            ldd "$QDRANT_BIN" >&2
            exit 1
        fi
        echo "installing $pkg for $lib"
        apt-get install -y --no-install-recommends "$pkg"
    done
done

echo "ldd $QDRANT_BIN"
ldd "$QDRANT_BIN"

unresolved="$(missing_libs || true)"
if [ -n "$unresolved" ]; then
    echo "qdrant still has unresolved shared libraries:" >&2
    echo "$unresolved" >&2
    exit 1
fi

if [ "$installed_apt_file" -eq 1 ]; then
    apt-get purge -y apt-file || true
    apt-get autoremove -y || true
fi

rm -rf /var/lib/apt/lists/*

"$QDRANT_BIN" --version
