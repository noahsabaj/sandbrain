#!/bin/sh
# Copy s&brain into a game: ./install.sh ../my_game [parts]
# The README says what the parts are. Without any, it's players.
# The networks themselves always come. After the first time, it's the same parts again unless you say otherwise.
set -e
here=$(cd "$(dirname "$0")" && pwd)
ls "$1"/*.sbproj >/dev/null 2>&1 || { echo "Usage: ./install.sh <game folder with a .sbproj> [players] [trainer]"; exit 1; }
game=$1 code="$1/Code/Sandbrain" outside="$1/Sandbrain" parts=" "
shift
[ $# -gt 0 ] || set -- $(cat "$code/parts.txt" 2>/dev/null || echo players)

has() { case "$parts" in *" $1 "*) ;; *) return 1 ;; esac; }
add() { for p in "$@"; do has "$p" || parts="$parts$p "; done; }
for p in "$@"; do
	case $p in
		core) ;;
		players | trainer) add $p ;;
		senses | voices | live) echo "s&brain has no $p any more. The last version with that is 0.5.0" ;;
		*) echo "There's no part called $p. There's players and trainer"; exit 1 ;;
	esac
done

# Only what this put there the last time goes. Before 0.5.0 it didn't keep a list, and all the code in Code/Sandbrain was its own
clean() {
	[ -f "$1/files.txt" ] || return 0
	while read -r f; do rm -f "$1/$f"; done < "$1/files.txt"
	rm -f "$1/files.txt"
	rmdir "$1" 2>/dev/null || true
}
if [ ! -f "$code/files.txt" ]; then rm -rf "$code"/*.cs "$code/Game"; fi
clean "$code"
clean "$outside"
put() { to=$1; shift; mkdir -p "$to"; cp "$@" "$to/"; for f in "$@"; do echo "${to#"$list"}/$(basename "$f")" >> "$list/files.txt"; done; }
list=$code
mkdir -p "$code"
put "$code" "$here"/Runtime/*.cs "$here/LICENSE"
put "$code/Game" "$here"/Game/*.cs
if has players; then
	put "$code" "$here"/Runtime/Players/*.cs
	put "$code/Game" "$here"/Game/Players/*.cs
fi
if has trainer; then
	list=$outside
	put "$outside" "$here"/Trainer/*.cs "$here"/Trainer/Sandbrain.props
	has players || put "$outside" "$here/Runtime/Players/Practising.cs"
fi

echo $parts > "$code/parts.txt"
echo "Copied s&brain $(sed -n 's/.*Current = "\(.*\)".*/\1/p' "$here/Runtime/Version.cs") into $code: the networks$(for p in $parts; do printf ', %s' $p; done)"
