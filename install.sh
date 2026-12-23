#!/bin/sh
# Copy s&brain into a game: ./install.sh ../my_game
set -e
here=$(cd "$(dirname "$0")" && pwd)
ls "$1"/*.sbproj >/dev/null 2>&1 || { echo "Usage: ./install.sh <game folder with a .sbproj>"; exit 1; }
# Everything in here is s&brain's own, apart from the trained players in Brains
rm -rf "$1"/Code/Sandbrain/*.cs "$1/Code/Sandbrain/Game"
mkdir -p "$1/Code/Sandbrain/Game"
cp "$here"/Runtime/*.cs "$here"/LICENSE "$1/Code/Sandbrain/"
cp "$here"/Game/*.cs "$1/Code/Sandbrain/Game/"
echo "Copied s&brain into $1/Code/Sandbrain"
