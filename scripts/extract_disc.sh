#!/usr/bin/env bash
set -euo pipefail

ISO_PATH="${1:-/home/tulio/Downloads/ATV Offroad Fury 2 (USA) (v2.00).iso}"
DEST_DIR="${2:-extracted/disc}"

if [ ! -f "$ISO_PATH" ]; then
    echo "ISO not found: $ISO_PATH" >&2
    exit 1
fi

mkdir -p "$DEST_DIR"

if command -v bsdtar >/dev/null 2>&1; then
    bsdtar -xf "$ISO_PATH" -C "$DEST_DIR"
    chmod -R u+rwX "$DEST_DIR"
elif command -v 7z >/dev/null 2>&1; then
    7z x -y "-o$DEST_DIR" "$ISO_PATH" >/dev/null
    chmod -R u+rwX "$DEST_DIR"
else
    echo "Neither bsdtar nor 7z is installed." >&2
    exit 1
fi

echo "Extracted disc to $DEST_DIR"
ls -la "$DEST_DIR" | head -n 30
