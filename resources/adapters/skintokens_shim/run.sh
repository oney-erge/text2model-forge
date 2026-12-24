#!/bin/bash
# Rig meshes with SkinTokens (pinned commit, its own conda env) under the GPU safety hook. Runs in WSL.
#   run.sh INPUT(.glb or folder) OUTPUT(.glb or folder)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate skintokens
cd ~/forge-providers/SkinTokens
test "$(git rev-parse HEAD)" = 273b691d35989d71cd17ff2895fdc735097b92d1
export FORGE_SKINTOKENS_SHIM=1 GPU_SAFETY=1 PYTHONPATH="$here" no_proxy=localhost,127.0.0.1
exec python demo.py --input "$1" --output "$2" --use_transfer
