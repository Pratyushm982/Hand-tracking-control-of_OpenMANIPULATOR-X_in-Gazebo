#!/usr/bin/env bash
# Link this repo into the WSL colcon workspace and make teleop_core importable (decision D20).
#
#   bash tools/wsl_link_workspace.sh            # from the repo root inside WSL
#
# What it does (safe to run again):
#   1. For every package folder in ros_ws/src/, creates ~/openx_ws/src/<name> -> <repo>/ros_ws/src/<name>.
#      Package names have no spaces, so colcon's build/install trees never contain one,
#      even though the repo path ("Hand operated Gazeboo open X") does.
#   2. Writes a .pth file into the user site-packages of the system python3 that ROS uses,
#      so `import teleop_core` works in ROS nodes and tests without pip or a venv.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="${OPENX_WS:-$HOME/openx_ws}"
mkdir -p "$WS/src"

for pkg in "$REPO"/ros_ws/src/*/; do
  name="$(basename "$pkg")"
  link="$WS/src/$name"
  if [ -L "$link" ]; then
    ln -sfn "${pkg%/}" "$link"
    echo "updated  $link"
  elif [ -e "$link" ]; then
    echo "SKIP     $link exists and is not a symlink; remove it by hand if it should be replaced" >&2
  else
    ln -s "${pkg%/}" "$link"
    echo "linked   $link -> ${pkg%/}"
  fi
done

SITE="$(python3 -c 'import site; print(site.getusersitepackages())')"
mkdir -p "$SITE"
echo "$REPO/teleop_core" > "$SITE/openx_teleop_core.pth"
echo "wrote    $SITE/openx_teleop_core.pth -> $REPO/teleop_core"

python3 -c "import teleop_core, numpy, yaml; print('import teleop_core OK from', teleop_core.__path__[0])"
