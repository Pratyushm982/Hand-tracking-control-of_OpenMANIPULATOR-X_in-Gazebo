#!/usr/bin/env bash
# Source this in every WSL terminal used for this project (from the repo root):
#   source tools/wsl_env.sh
# Same pattern as the TurtleBot project's setup/env.sh (decision D21).
#
# - ROS 2 Jazzy + this project's workspace (~/openx_ws) only. Don't also source another
#   workspace (e.g. ~/mrexp_ws) in the same terminal.
# - Own ROS domain, localhost only, so this never talks to the TurtleBot project's nodes.
# - GPU OpenGL under WSLg via Mesa's d3d12 driver (otherwise llvmpipe on the CPU).
#   `OPENX_GPU=0 source tools/wsl_env.sh` forces software rendering.

export OPENX_WS="${OPENX_WS:-$HOME/openx_ws}"

source /opt/ros/jazzy/setup.bash
if [ -f "$OPENX_WS/install/setup.bash" ]; then
  source "$OPENX_WS/install/setup.bash"
else
  echo "wsl_env.sh: $OPENX_WS not built yet" >&2
fi

export ROS_DOMAIN_ID=43
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

# Keep Python caches out of the repo on D:.
export PYTHONPYCACHEPREFIX="$OPENX_WS/pycache"

if [ "${OPENX_GPU:-1}" = "1" ]; then
  if [ -e /dev/dxg ]; then
    export GALLIUM_DRIVER=d3d12
    export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
  fi
  unset LIBGL_ALWAYS_SOFTWARE
else
  export LIBGL_ALWAYS_SOFTWARE=1
  unset GALLIUM_DRIVER MESA_D3D12_DEFAULT_ADAPTER_NAME
fi
