"""Repack an installed package (default: sageattention) into a .whl, no rebuild.
Run on the pod with the ComfyUI venv active:
    python pack_sageattention.py [package] [out_dir]
"""
import base64, hashlib, importlib.metadata as md, os, sys, zipfile

pkg = sys.argv[1] if len(sys.argv) > 1 else "sageattention"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
dist = md.distribution(pkg)
site = str(dist.locate_file(""))
info_dir = os.path.basename(str(dist._path))           # e.g. sageattention-2.2.0.dist-info
skip = {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"}

files = [str(f) for f in dist.files
         if not f.name.endswith(".pyc") and "__pycache__" not in str(f)
         and not str(f).startswith("..")
         and not (str(f).startswith(info_dir + "/") and f.name in skip)]
tag = next(l.split(":", 1)[1].strip() for l in dist.read_text("WHEEL").splitlines() if l.startswith("Tag:"))
whl = os.path.join(out_dir, f"{dist.metadata['Name'].replace('-', '_')}-{dist.version}-{tag}.whl")

record = []
with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as z:
    for rel in files:
        data = open(os.path.join(site, rel), "rb").read()
        z.writestr(rel, data)
        h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{rel},sha256={h},{len(data)}")
    record.append(f"{info_dir}/RECORD,,")
    z.writestr(f"{info_dir}/RECORD", "\n".join(record) + "\n")
print(f"wrote {whl} ({os.path.getsize(whl) // 1024 // 1024} MB, {len(files)} files)")
