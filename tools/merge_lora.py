"""
Bake a LoRA into the LongCat model once, so workers skip the ~7.7 min merge at every cold start.

Run on a pod with the network volume attached (models at /workspace/runpod-slim/ComfyUI/models):

  python merge_lora.py \
    --template /workspace/runpod-slim/ComfyUI/models/diffusion_models/LongCat-Avatar-15_fp8_e4m3fn.safetensors \
    --lora     /workspace/runpod-slim/ComfyUI/models/loras/LongCat-Avatar-15_dmd_distill_lora_rank128_bf16.safetensors \
    --out      /workspace/runpod-slim/ComfyUI/models/diffusion_models/LongCat-Avatar-15_fp8_e4m3fn_dmd_merged.safetensors

  Add --base .../LongCat-Avatar-15_bf16.safetensors if that file is on the volume: the merge then
  happens in bf16 precision before the cast to fp8 (better). Without --base the fp8 weights are
  upcast, merged and cast back (what the loader does at runtime today).

The output has exactly the template's keys and dtypes (fp8 where the template is fp8), with the LoRA
added:  W += strength * (alpha / rank) * up @ down   (+ diff / diff_b entries if the LoRA has them).
Merged fp8 weights are stochastically rounded, like ComfyUI's runtime merge: nearest rounding would
round the (small) LoRA delta straight back off weights that are already fp8.
It refuses to write anything if a LoRA weight matches no model weight.
"""
import argparse
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.")
LORA_PREFIXES = ("base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "pipe.dit.")
DOWN = ("lora_down.weight", "lora_A.weight", "lora.down.weight", "lora_down", "lora_A")
UP = ("lora_up.weight", "lora_B.weight", "lora.up.weight", "lora_up", "lora_B")
FP8_MAX = {torch.float8_e4m3fn: 448.0, torch.float8_e5m2: 57344.0}
FP8_BITS = {torch.float8_e4m3fn: (3, -6), torch.float8_e5m2: (2, -14)}  # mantissa bits, min normal exponent


def stochastic_fp8(x, dtype, gen):
    """Round to fp8 up or down at random, weighted by distance (as ComfyUI does when it merges LoRAs).
    Nearest rounding would undo a small LoRA delta on weights that already sit on the fp8 grid:
    fp8 steps are 6-12% apart, LoRA deltas are usually <1%. Stochastic rounding keeps the delta on average."""
    mbits, emin = FP8_BITS[dtype]
    x = x.float().clamp(-FP8_MAX[dtype], FP8_MAX[dtype])
    ulp = torch.pow(2.0, torch.floor(torch.log2(x.abs().clamp_min(2.0 ** emin))) - mbits)
    noise = torch.rand(x.shape, generator=gen, device=x.device)
    return (torch.floor(x / ulp + noise) * ulp).clamp(-FP8_MAX[dtype], FP8_MAX[dtype]).to(dtype)


def strip(key, prefixes):
    for p in prefixes:
        if key.startswith(p):
            return key[len(p):]
    return key


def parse_lora(path):
    """-> {module: {"down","up","alpha","diff","diff_b"}} with module names like blocks.0.self_attn.q"""
    mods, unknown = {}, []
    with safe_open(path, "pt") as f:
        for k in f.keys():
            key = k.replace(".default.", ".")
            for suffix, slot in [(s, "down") for s in DOWN] + [(s, "up") for s in UP] + [
                    ("alpha", "alpha"), ("diff_b", "diff_b"), ("diff", "diff")]:
                if key.endswith("." + suffix):
                    mod = strip(key[: -len(suffix) - 1], LORA_PREFIXES)
                    mods.setdefault(mod, {})[slot] = f.get_tensor(k)
                    break
            else:
                unknown.append(k)
    if unknown:
        sys.exit(f"LoRA has keys this script does not understand (first 10): {unknown[:10]}")
    return mods


def resolve(mod, weight_keys, underscore_map):
    """LoRA module name -> normalised model key of its weight (or None)."""
    if mod + ".weight" in weight_keys:
        return mod + ".weight"
    if mod.startswith("lora_unet_"):  # kohya/fun style: lora_unet_blocks_0_self_attn_q
        return underscore_map.get(mod[len("lora_unet_"):].lstrip("_"))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", required=True, help="model whose keys/dtypes the output copies (the fp8 file)")
    ap.add_argument("--base", help="higher-precision weights to merge into (bf16 file); default: the template")
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()

    lora = parse_lora(a.lora)
    print(f"LoRA: {len(lora)} modules from {a.lora}")

    tf = safe_open(a.template, "pt")
    tkeys = list(tf.keys())
    if any(k.endswith("scale_weight") or k.endswith(".scale_input") for k in tkeys):
        sys.exit("Template is a *scaled* fp8 model; this script only writes plain fp8. Use the plain fp8 or bf16 file.")
    norm = {strip(k, MODEL_PREFIXES): k for k in tkeys}
    underscore = {n[: -len(".weight")].replace(".", "_"): n for n in norm if n.endswith(".weight")}

    bf = safe_open(a.base, "pt") if a.base else tf
    bnorm = {strip(k, MODEL_PREFIXES): k for k in bf.keys()} if a.base else norm

    # map every LoRA module to a model weight before touching anything
    plan, unmatched = {}, []
    for mod, parts in lora.items():
        wkey = resolve(mod, norm, underscore)
        if wkey is None:
            unmatched.append(mod)
            continue
        if ("down" in parts) != ("up" in parts):
            sys.exit(f"LoRA module {mod} has only one of up/down")
        plan[wkey] = parts
    if unmatched:
        sys.exit(f"{len(unmatched)} LoRA modules match no model weight (first 10): {unmatched[:10]}\nNothing written.")
    missing_in_base = [n for n in norm if n not in bnorm]
    if missing_in_base:
        sys.exit(f"--base lacks {len(missing_in_base)} template keys (first 10): {missing_in_base[:10]}")

    out, merged, biases = {}, 0, 0
    gen = torch.Generator(device=a.device).manual_seed(0)
    for i, (n, tk) in enumerate(norm.items()):
        dtype = tf.get_slice(tk).get_dtype()
        dtype = getattr(torch, {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BF16": "bfloat16",
                                "F16": "float16", "F32": "float32"}.get(dtype, "")) if isinstance(dtype, str) else dtype
        w = bf.get_tensor(bnorm[n])
        if not isinstance(dtype, torch.dtype):
            dtype = w.dtype
        changed = False
        if n in plan:
            p = plan[n]
            w32 = w.to(a.device, torch.float32)
            if "down" in p:
                down = p["down"].to(a.device, torch.float32)
                up = p["up"].to(a.device, torch.float32)
                rank = down.shape[0]
                scale = (float(p["alpha"]) / rank) if "alpha" in p else 1.0
                w32 += a.strength * scale * (up.flatten(1) @ down.flatten(1)).reshape(w32.shape)
            if "diff" in p:
                w32 += a.strength * p["diff"].to(a.device, torch.float32).reshape(w32.shape)
            w, changed = w32, True
            merged += 1
        bias_mod = n[: -len(".bias")] if n.endswith(".bias") else None
        if bias_mod and bias_mod + ".weight" in plan and "diff_b" in plan[bias_mod + ".weight"]:
            w = w.to(a.device, torch.float32) + a.strength * plan[bias_mod + ".weight"]["diff_b"].to(a.device, torch.float32)
            changed, biases = True, biases + 1
        if dtype in FP8_MAX and changed:
            w = stochastic_fp8(w, dtype, gen)
        elif dtype in FP8_MAX and w.dtype != dtype:
            w = w.to(torch.float32).clamp(-FP8_MAX[dtype], FP8_MAX[dtype])
        out[tk] = w.to(dtype).to("cpu").contiguous()
        if i % 200 == 0:
            print(f"  {i}/{len(norm)} tensors, {merged} merged, {time.time() - t0:.0f}s", flush=True)

    unused_b = sum("diff_b" in p for p in plan.values()) - biases
    if unused_b:
        sys.exit(f"{unused_b} LoRA bias deltas found no bias in the model. Nothing written.")
    meta = tf.metadata() or {}
    meta["merged_lora"] = f"{a.lora.split('/')[-1]} x{a.strength}"
    print(f"writing {a.out} ...", flush=True)
    save_file(out, a.out, metadata=meta)
    print(f"done: {merged}/{len(plan)} LoRA modules merged ({biases} bias deltas) into {len(out)} tensors "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
