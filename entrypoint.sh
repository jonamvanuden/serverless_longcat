#!/bin/bash
# Point ComfyUI's models folder at the network volume, then hand over to the stock /start.sh.
# The pod sees the volume at /workspace, serverless at /runpod-volume.
set -e
for d in "$MODELS_DIR" /runpod-volume/runpod-slim/ComfyUI/models /runpod-volume/ComfyUI/models /runpod-volume/models; do
  if [ -n "$d" ] && [ -d "$d" ]; then
    echo "[entrypoint] models: $d"
    rm -rf /comfyui/models && ln -s "$d" /comfyui/models
    break
  fi
done
[ -L /comfyui/models ] || echo "[entrypoint] WARNING: no models folder found on /runpod-volume (set MODELS_DIR)"
mkdir -p /runpod-volume/cache 2>/dev/null || true
exec /start.sh
