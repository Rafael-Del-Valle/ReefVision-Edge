#!/bin/sh
# Install only into the invoking user's profile. Service activation is explicit.
set -eu
[ "$(uname -s)/$(uname -m)" = Linux/aarch64 ] || { echo "Requires Linux/aarch64" >&2; exit 1; }
[ "$(id -u)" != 0 ] || { echo "Run as the station user." >&2; exit 1; }
bundle=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$bundle"
sha256sum --check --quiet SHA256SUMS
python=${PYTHON:-python3.12}
"$python" -c 'import sys; assert sys.version_info[:2] == (3,12), "CPython 3.12 required by these wheels"'
profile=${1:-cpu}
case "$profile" in cpu|bsp) ;; *) echo "Usage: sh install-user.sh [cpu|bsp]" >&2; exit 2;; esac
commit=$(cat SOURCE-COMMIT)
base="$HOME/.local/share/reefvision-edge-v0.2"
target="$base/$commit-$profile"
mkdir -p "$base" "$HOME/.config/systemd/user" "$HOME/.config/reefvision-edge"
# Keep failed attempts for diagnostics and reserve each directory atomically.
if ! mkdir -- "$target" 2>/dev/null; then
    target=$(mktemp -d "$base/$commit-$profile.retry.XXXXXXXX")
fi
if [ "$profile" = bsp ]; then
    "$python" -m venv --without-pip --system-site-packages "$target/venv"
    "$target/venv/bin/python" -c 'import cv2,onnxruntime as o; assert "CUDAExecutionProvider" in o.get_available_providers() or "TensorrtExecutionProvider" in o.get_available_providers(), "Provision a JetPack-compatible GPU provider first"'
else
    "$python" -m venv --without-pip "$target/venv"
fi
for seed in "$bundle"/wheels/pip-*.whl; do
    PYTHONPATH="$seed" "$target/venv/bin/python" -m pip install --disable-pip-version-check --no-index --no-deps --ignore-installed "$seed"
done
"$target/venv/bin/python" -m pip install --disable-pip-version-check --no-index --no-deps --require-hashes --find-links "$bundle/wheels" -r "requirements-$profile.txt"
if [ "$profile" = cpu ]; then
    "$target/venv/bin/python" -m pip check
fi
"$target/venv/bin/python" -c 'from reefvision_edge.app import create_app; import cv2,onnxruntime,openpyxl;print("Runtime",onnxruntime.get_available_providers(),cv2.__version__)'
"$target/venv/bin/python" "$bundle/check-platform.py" "$profile" --fixture "$bundle/provider-check.onnx" > "$target/platform.json" || {
    cat "$target/platform.json" >&2
    exit 1
}
cp "$bundle/field-release.sh" "$target/field-release.sh"
cp "$bundle/appliance.example.json" "$target/appliance.example.json"
sh "$target/field-release.sh" activate "$(basename -- "$target")"
cp "$bundle/reefvision-edge.service" "$HOME/.config/systemd/user/reefvision-edge.service"
echo "Installed $commit ($profile). To start: systemctl --user daemon-reload && systemctl --user enable --now reefvision-edge"
