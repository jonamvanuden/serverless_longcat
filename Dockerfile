# CUDA 12.8 / cu128 torch, Ubuntu 24.04 / Python 3.12 -> works on RTX 5090 (Blackwell)
FROM runpod/worker-comfyui:5.10.0-base

ARG PIP=/comfyui/.venv/bin/pip

# Write/stitch shells out to ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git && rm -rf /var/lib/apt/lists/*

# Same torch/triton as the pod: the sageattention wheel is compiled against exactly these
RUN $PIP install --no-cache-dir torch==2.10.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 \
 && $PIP install --no-cache-dir triton==3.6.0

# ComfyUI v0.35.0 = what the pod runs (its 3a08ef3 is a local RunPod bundle commit of v0.35.0).
# The base image's /comfyui is a shallow clone, so fetch the tag explicitly.
RUN cd /comfyui && git fetch --quiet --depth 1 https://github.com/comfyanonymous/ComfyUI refs/tags/v0.35.0:refs/tags/v0.35.0 \
 && git checkout --quiet -f v0.35.0 \
 && $PIP install --no-cache-dir -r requirements.txt

# Custom nodes at the pod's versions (KJNodes c7bf019 on the pod = bundle of upstream 57105374f47d)
RUN cd /comfyui/custom_nodes \
 && git clone --quiet --filter=blob:none https://github.com/kijai/ComfyUI-WanVideoWrapper && git -C ComfyUI-WanVideoWrapper checkout --quiet 088128b \
 && git clone --quiet --filter=blob:none https://github.com/kijai/ComfyUI-KJNodes && git -C ComfyUI-KJNodes checkout --quiet 57105374f47d \
 && $PIP install --no-cache-dir -r ComfyUI-WanVideoWrapper/requirements.txt -r ComfyUI-KJNodes/requirements.txt

# Your own longform node (not public)
COPY custom_nodes/comfyui-longcat-longform /comfyui/custom_nodes/comfyui-longcat-longform

# SageAttention 2.2.0, repacked from the pod's working install (see tools/pack_sageattention.py)
COPY wheels/ /tmp/wheels/
RUN if ls /tmp/wheels/*.whl >/dev/null 2>&1; then $PIP install --no-cache-dir --no-deps /tmp/wheels/*.whl; \
    else echo "WARNING: no sageattention wheel - set attention_mode to sdpa"; fi \
 && rm -rf /tmp/wheels

# One job = one worker: never share a render out to other workers (no coordinator runs here)
ENV LONGCAT_PARALLEL=0

# torch.compile + triton caches on the network volume so only the first worker ever compiles
ENV TORCHINDUCTOR_CACHE_DIR=/runpod-volume/cache/inductor \
    TRITON_CACHE_DIR=/runpod-volume/cache/triton \
    TORCHINDUCTOR_FX_GRAPH_CACHE=1

# Models live on the network volume; entrypoint.sh links /comfyui/models to them.
COPY workflow_api.json /workflow_api.json
COPY handler.py /handler.py
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
CMD ["/entrypoint.sh"]
