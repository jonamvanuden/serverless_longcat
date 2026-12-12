#!/bin/bash
# Point ComfyUI's models folder at the network volume, start ComfyUI (log also to /tmp/comfyui.log
# so the handler can report why it failed), then run the handler.
# The pod sees the volume at /workspace, serverless at /runpod-volume.
for d in "$MODELS_DIR" /runpod-volume/runpod-slim/ComfyUI/models /runpod-volume/ComfyUI/models /runpod-volume/models; do
  if [ -n "$d" ] && [ -d "$d" ]; then
    echo "[entrypoint] models: $d"
    rm -rf /comfyui/models && ln -s "$d" /comfyui/models
    break
  fi
done
[ -L /comfyui/models ] || echo "[entrypoint] WARNING: no models folder found on /runpod-volume (set MODELS_DIR). /runpod-volume has: $(ls /runpod-volume 2>&1 | head -20 | tr '\n' ' ')"
mkdir -p /runpod-volume/cache 2>/dev/null || true

echo "[entrypoint] python: $(command -v python) | $(python -c 'import torch,sys;print(sys.version.split()[0],"torch",torch.__version__,"cuda",torch.cuda.is_available())' 2>&1 | tail -1)"
python -c 'import sageattention; print("[entrypoint] sageattention ok")' 2>&1 | tail -1

: > /tmp/comfyui.log
( python -u /comfyui/main.py --disable-auto-launch --disable-metadata --log-stdout 2>&1 | tee -a /tmp/comfyui.log ) &
echo $! > /tmp/comfyui.pid
exec python -u /handler.py
