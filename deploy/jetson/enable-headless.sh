#!/bin/sh
# Enable login-independent startup for this station user only.
set -eu
[ "$(id -u)" != 0 ] || { echo "Run as the station user" >&2; exit 1; }
user=$(id -un)
if [ "$(loginctl show-user "$user" -p Linger --value)" != yes ]; then
    loginctl enable-linger "$user" || {
        echo "An administrator must authorize: loginctl enable-linger $user" >&2
        exit 1
    }
fi
[ "$(loginctl show-user "$user" -p Linger --value)" = yes ] || {
    echo "User lingering is not enabled for $user" >&2
    exit 1
}
systemctl --user daemon-reload
systemctl --user enable --now reefvision-edge.service
systemctl --user is-active reefvision-edge.service
