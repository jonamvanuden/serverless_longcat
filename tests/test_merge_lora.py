"""Checks tools/merge_lora.py on small fake models. python tests/test_merge_lora.py"""
import os, subprocess, sys, tempfile
import torch
from safetensors.torch import save_file, load_file

here = os.path.dirname(os.path.abspath(__file__))
script = os.path.join(here, "..", "tools", "merge_lora.py")
d = tempfile.mkdtemp()
torch.manual_seed(0)
P = "diffusion_model."
base = {P + "blocks.0.self_attn.q.weight": torch.randn(64, 32) * 0.1,
        P + "blocks.0.self_attn.q.bias": torch.randn(64) * 0.1,
        P + "blocks.0.norm.weight": torch.ones(32),
        P + "patch_embedding.weight": torch.randn(8, 4, 1, 2, 2) * 0.1}
base = {k: v.to(torch.bfloat16) for k, v in base.items()}
tmpl = {k: (v.to(torch.float8_e4m3fn) if k.endswith("q.weight") else v) for k, v in base.items()}
down, up = torch.randn(4, 32) * 0.1, torch.randn(64, 4) * 0.1
lora = {P + "blocks.0.self_attn.q.lora_A.weight": down.to(torch.bfloat16),
        P + "blocks.0.self_attn.q.lora_B.weight": up.to(torch.bfloat16),
        P + "blocks.0.self_attn.q.alpha": torch.tensor(2.0),
        P + "blocks.0.self_attn.q.diff_b": torch.full((64,), 0.5, dtype=torch.bfloat16)}
for name, sd in (("base", base), ("tmpl", tmpl), ("lora", lora)):
    save_file(sd, f"{d}/{name}.safetensors")

def run(*extra):
    return subprocess.run([sys.executable, script, "--template", f"{d}/tmpl.safetensors", "--lora", f"{d}/lora.safetensors",
                           "--out", f"{d}/out.safetensors", "--device", "cpu", *extra], capture_output=True, text=True)

r = run("--base", f"{d}/base.safetensors")
assert r.returncode == 0, r.stdout + r.stderr
out = load_file(f"{d}/out.safetensors")
assert set(out) == set(tmpl), "keys differ from template"
assert all(out[k].dtype == tmpl[k].dtype for k in out), "dtypes differ from template"
q = P + "blocks.0.self_attn.q.weight"
want = base[q].float() + (2.0 / 4) * up.bfloat16().float() @ down.bfloat16().float()
ulp = torch.pow(2.0, torch.floor(torch.log2(want.abs().clamp_min(2.0 ** -6))) - 3)
lo = torch.floor(want / ulp) * ulp
assert ((out[q].float() == lo) | (out[q].float() == lo + ulp)).all(), "merged weight is not one of the two fp8 neighbours of the exact value"
b = P + "blocks.0.self_attn.q.bias"
assert torch.allclose(out[b].float(), (base[b].float() + 0.5).bfloat16().float()), "diff_b wrong"
assert torch.equal(out[P + "blocks.0.norm.weight"], base[P + "blocks.0.norm.weight"]), "untouched tensor changed"
print("ok merge from bf16 base into fp8 layout")

r = run()  # no --base: merge into the fp8 template itself
assert r.returncode == 0, r.stdout + r.stderr
print("ok merge into template only")

# the bug this guards against: a tiny delta on weights already on the fp8 grid must survive on average
big = (torch.randn(256, 256) * 0.1).to(torch.float8_e4m3fn)
save_file({P + "blocks.0.ffn.0.weight": big}, f"{d}/tmpl2.safetensors")
dn, upp = torch.full((1, 256), 0.01), torch.full((256, 1), 0.1)   # delta = 0.001 everywhere (~1% of the weights)
save_file({P + "blocks.0.ffn.0.lora_A.weight": dn.bfloat16(), P + "blocks.0.ffn.0.lora_B.weight": upp.bfloat16()}, f"{d}/lora2.safetensors")
r = subprocess.run([sys.executable, script, "--template", f"{d}/tmpl2.safetensors", "--lora", f"{d}/lora2.safetensors",
                    "--out", f"{d}/out2.safetensors", "--device", "cpu"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
got = (load_file(f"{d}/out2.safetensors")[P + "blocks.0.ffn.0.weight"].float() - big.float()).mean().item()
exact = (upp.bfloat16().float() @ dn.bfloat16().float()).mean().item()
assert abs(got - exact) < 0.15 * exact, f"tiny LoRA delta lost in fp8 rounding: mean change {got:.6f}, want {exact:.6f}"
print(f"ok tiny delta survives fp8 rounding on average ({got:.6f} vs {exact:.6f})")

lora[P + "blocks.9.ffn.0.lora_A.weight"] = down.to(torch.bfloat16)
lora[P + "blocks.9.ffn.0.lora_B.weight"] = up.to(torch.bfloat16)
save_file(lora, f"{d}/lora.safetensors"); os.remove(f"{d}/out.safetensors")
r = run()
assert r.returncode != 0 and "match no model weight" in r.stdout + r.stderr and not os.path.exists(f"{d}/out.safetensors")
print("ok refuses unmatched LoRA keys, writes nothing")
print("ALL PASSED")
