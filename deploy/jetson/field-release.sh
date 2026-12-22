#!/bin/sh
# Switch only this user's completed station releases. Existing research stays in place.
set -eu
base="$HOME/.local/share/reefvision-edge-v0.2"
mode=${1:-status}
case "$mode" in
    status)
        for slot in current previous; do
            if [ -L "$base/$slot" ]; then printf '%s %s\n' "$slot" "$(readlink "$base/$slot")"; fi
        done
        exit 0 ;;
    rollback) [ -L "$base/previous" ] || { echo "No previous release is recorded" >&2; exit 1; }
        destination=$(readlink -f -- "$base/previous") ;;
    activate) [ "$#" = 2 ] || { echo "Specify an installed release directory" >&2; exit 2; }
        case "$2" in ""|*/*|.|..) echo "Invalid release directory" >&2; exit 2;; esac
        destination=$(realpath -e -- "$base/$2") ;;
    *) echo "Usage: sh field-release.sh status | rollback | activate RELEASE" >&2; exit 2 ;;
esac
[ "$(id -u)" != 0 ] || { echo "Use the station account" >&2; exit 1; }
[ "$(dirname -- "$destination")" = "$(realpath -e -- "$base")" ] &&
[ -x "$destination/venv/bin/reefvision-edge" ] || { echo "Invalid station release" >&2; exit 1; }
exec 9>"$base/.activation.lock"
flock -x 9
state=$(systemctl --user show -p ActiveState --value reefvision-edge 2>/dev/null || true)
case "$state" in active|activating|reloading|deactivating)
    echo "Finish monitoring and stop reefvision-edge before activating a release" >&2; exit 1;;
esac
old=$(readlink -f -- "$base/current" 2>/dev/null || true)
[ "$old" != "$destination" ] || exit 0
if [ -n "$old" ] && [ -x "$old/venv/bin/reefvision-edge" ]; then
    [ "$(dirname -- "$old")" = "$(realpath -e -- "$base")" ] || { echo "Invalid current station release" >&2; exit 1; }
    ln -s -- "$old" "$base/previous.$$.new"
    mv -Tf -- "$base/previous.$$.new" "$base/previous"
fi
ln -s -- "$destination" "$base/current.$$.new"
mv -Tf -- "$base/current.$$.new" "$base/current"
printf 'Active release: %s\n' "$destination"
