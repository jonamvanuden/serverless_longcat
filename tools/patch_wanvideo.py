"""
Patch ComfyUI-WanVideoWrapper so a model WITHOUT a LoRA is loaded onto the GPU once, not on every sampler run.

Why: with no LoRA the loader keeps the state dict (patcher.model["sd"]) and the sampler calls load_weights()
on every queue item. The longform workflow is one queue item per chunk, so chunk 2 loads a second copy of
the weights while the first is still on the GPU -> OOM on a 32 GB card. The LoRA-merge path already sets
sd = None after loading; this does the same in the sampler once the weights are in place.

  python patch_wanvideo.py /path/to/ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper
"""
import sys
from pathlib import Path

MARK = "# serverless_longcat: loaded once"
OLD = """        if patcher.model["sd"] is not None and gguf_reader is None:
            load_weights(patcher.model.diffusion_model, patcher.model["sd"], weight_dtype, base_dtype=dtype, transformer_load_device=device,
                         block_swap_args=block_swap_args, compile_args=model["compile_args"])
"""
NEW = OLD + f"""            if len(patcher.patches) == 0:
                patcher.model["sd"] = None  {MARK}: weights live in the model now; don't reload per queue item
"""

path = Path(sys.argv[1] if len(sys.argv) > 1 else "/comfyui/custom_nodes/ComfyUI-WanVideoWrapper") / "nodes_sampler.py"
src = path.read_text()
if MARK in src:
    print(f"already patched: {path}")
    sys.exit(0)
n = src.count(OLD)
if n != 1:
    sys.exit(f"expected the load_weights block once in {path}, found {n}; WanVideoWrapper version changed?")
path.write_text(src.replace(OLD, NEW))
print(f"patched: {path}")
