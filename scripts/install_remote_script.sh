#!/usr/bin/env bash
# Copy the AbletonMCP Remote Script into Ableton's Remote Scripts folders.
# Usage: ./scripts/install_remote_script.sh [ableton_version]
#   ableton_version defaults to auto-detect from ~/Library/Preferences/Ableton/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)/remote_script/AbletonMCP"

# Find Ableton version
if [[ -n "${1:-}" ]]; then
    ABLETON_VERSION="$1"
else
    PREFS_DIR="$HOME/Library/Preferences/Ableton"
    if [[ ! -d "$PREFS_DIR" ]]; then
        echo "Error: Ableton preferences not found at $PREFS_DIR"
        exit 1
    fi
    ABLETON_VERSION=$(ls -1 "$PREFS_DIR" | sort -V | tail -1)
    echo "Auto-detected Ableton version: $ABLETON_VERSION"
fi

# Install to both locations (symlinks don't work reliably on macOS)
TARGETS=(
    "$HOME/Library/Preferences/Ableton/$ABLETON_VERSION/User Remote Scripts/AbletonMCP"
    "$HOME/Music/Ableton/User Library/Remote Scripts/AbletonMCP"
)

for DEST in "${TARGETS[@]}"; do
    PARENT="$(dirname "$DEST")"
    mkdir -p "$PARENT"

    if [[ -L "$DEST" ]]; then
        rm "$DEST"
    elif [[ -d "$DEST" ]]; then
        rm -rf "$DEST"
    fi

    cp -r "$SCRIPT_DIR" "$DEST"
    find "$DEST" -name "*.pyc" -delete 2>/dev/null || true
    find "$DEST" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
    echo "Installed: $DEST"
done

echo ""
echo "Next steps:"
echo "  1. Restart Ableton Live"
echo "  2. Go to Preferences → Link/Tempo/MIDI → Control Surface"
echo "  3. Select 'AbletonMCP' from the dropdown"
