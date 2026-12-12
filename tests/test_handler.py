"""Runs handler against a fake ComfyUI HTTP server. python tests/test_handler.py"""
import base64, json, os, sys, time, tempfile, threading, http.server, importlib

tmp = tempfile.mkdtemp()
os.environ.update(COMFY_URL="http://127.0.0.1:18188", COMFY_INPUT_DIR=f"{tmp}/in",
                  COMFY_OUTPUT_DIR=f"{tmp}/out", WORKFLOW_PATH=f"{tmp}/wf.json", POLL_INTERVAL="0.1")
os.makedirs(f"{tmp}/out", exist_ok=True)
WF = {"1": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
      "2": {"class_type": "LoadAudio", "inputs": {"audio": "x.wav"}},
      "3": {"class_type": "WanVideoSampler", "inputs": {"seed": 1}},
      "4": {"class_type": "VHS_VideoCombine", "inputs": {}}}
json.dump(WF, open(f"{tmp}/wf.json", "w"))
state = {}

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/system_stats": return self._send(200, {})
        if self.path.startswith("/history/") and state.get("longform"):
            state["passes"] += 1
            stem = os.path.splitext(state["prompt"]["11"]["inputs"]["audio"])[0]
            session = stem + state["prompt"]["21"]["inputs"]["name_suffix"]
            sdir = f"{tmp}/out/longcat_longform/{session}"
            os.makedirs(f"{sdir}/.carry", exist_ok=True)
            if not state.get("stall"):
                n = min(state["passes"], state["chunks"]) - 1
                open(f"{sdir}/chunk_{n:04d}.mp4", "wb").write(b"c")
                if state["passes"] == state["chunks"]:
                    out = f"{tmp}/out/{session}.mp4"
                    open(out, "wb").write(b"FINAL")
                    open(f"{sdir}/.finished", "w").write(out + "\n")
            return self._send(200, {"p1": {"status": {"status_str": "success", "completed": True}, "outputs": {}}})
        if self.path.startswith("/history/"):
            if state.get("fail"):
                return self._send(200, {"p1": {"status": {"status_str": "error", "completed": False,
                    "messages": [["execution_error", {"exception_message": "OOM"}]]}, "outputs": {}}})
            for f in ("clip_00001.mp4", "clip_00001-audio.mp4"):
                open(f"{tmp}/out/{f}", "wb").write(b"v" * (10 if "audio" in f else 5))
            return self._send(200, {"p1": {"status": {"status_str": "success", "completed": True},
                "outputs": {"4": {"gifs": [{"filename": "clip_00001.mp4", "subfolder": "", "type": "output"},
                                           {"filename": "clip_00001-audio.mp4", "subfolder": "", "type": "output"}]}}}})
    def do_POST(self):
        state["prompt"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
        self._send(200, {"prompt_id": "p1"})

srv = http.server.HTTPServer(("127.0.0.1", 18188), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import handler as h
h.runpod.serverless.progress_update = lambda *a, **k: None

img = "data:image/jpeg;base64," + base64.b64encode(b"jpg").decode()
aud = base64.b64encode(b"wav").decode()

# 1. happy path: base64 out, audio-muxed file chosen, inputs patched, override applied, temp files cleaned
r = h.handler({"id": "j", "input": {"image": img, "audio": aud, "overrides": {"3": {"seed": 42}}}})
assert "error" not in r, r
assert r["filename"] == "clip_00001-audio.mp4" and base64.b64decode(r["video_base64"]) == b"v" * 10, r
p = state["prompt"]
assert p["1"]["inputs"]["image"].endswith(".jpg") and p["2"]["inputs"]["audio"].endswith(".wav"), p
assert p["3"]["inputs"]["seed"] == 42
assert os.listdir(f"{tmp}/in") == [], "inputs not cleaned"
assert not os.path.exists(f"{tmp}/out/clip_00001-audio.mp4"), "output not cleaned"
print("ok happy path")

# 2. workflow error surfaces
state["fail"] = True
r = h.handler({"id": "j", "input": {"image": img, "audio": aud}})
assert "OOM" in r.get("error", ""), r; state["fail"] = False
print("ok workflow error")

# 3. missing input
r = h.handler({"id": "j", "input": {"image": img}})
assert "missing input" in r.get("error", ""), r
print("ok missing input")

# 4. ambiguous loaders -> clear error
WF["5"] = {"class_type": "LoadImage", "inputs": {}}; json.dump(WF, open(f"{tmp}/wf.json", "w"))
r = h.handler({"id": "j", "input": {"image": img, "audio": aud}})
assert "IMAGE_NODE_ID" in r.get("error", ""), r
print("ok ambiguous loader")

# 5. longform: one chunk per queue, 19 chunks (~1 min audio) in one call
wf = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workflow_api.json")))
json.dump(wf, open(f"{tmp}/wf.json", "w"))
state.update(longform=True, passes=0, chunks=19)
r = h.handler({"id": "j", "input": {"image": img, "audio": aud}})
assert "error" not in r, r
assert r["passes"] == 19 and r["filename"].endswith("_final.mp4") and base64.b64decode(r["video_base64"]) == b"FINAL", r
p = state["prompt"]
assert p["21"]["inputs"]["name_suffix"] == "_final"
assert not [f for f in os.listdir(f"{tmp}/out") if f.startswith("in_")], os.listdir(f"{tmp}/out")
assert os.listdir(f"{tmp}/out/longcat_longform") == [], "session dir not cleaned"
print("ok longform 19 chunks in one call")

# 6. stall guard: passes that write no chunk -> error, not an endless GPU loop
state.update(passes=0, stall=True)
r = h.handler({"id": "j", "input": {"image": img, "audio": aud}})
assert "no progress" in r.get("error", "") and state["passes"] == 4, (r, state["passes"])
state["stall"] = False
print("ok stall guard")

# 7. real node code agrees with the handler on session + output names
import types
sys.modules.setdefault("torch", types.ModuleType("torch"))
fp = types.ModuleType("folder_paths"); fp.get_output_directory = lambda: f"{tmp}/out"
sys.modules["folder_paths"] = fp
import importlib.util
node_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "custom_nodes", "comfyui-longcat-longform")
spec = importlib.util.spec_from_file_location("lcl", os.path.join(node_dir, "__init__.py"))
lcl = importlib.util.module_from_spec(spec); spec.loader.exec_module(lcl)
patched = h.patch_workflow(json.loads(json.dumps(wf)), "in_abc.png", "in_abc.wav", None)
session = lcl._session_from_prompt(patched)
assert session == "in_abc_final", session
assert h.session_dir("in_abc").endswith(f"longcat_longform/{session}")
assert lcl._filename_from_prompt(patched, session) == "in_abc_final.mp4"
print("ok names match real node")

# 8. ComfyUI died at startup -> fail fast with its log, not a 10-minute wait
import subprocess
dead = subprocess.Popen(["true"]); dead.wait()
open("/tmp/comfyui.pid", "w").write(str(dead.pid))
open(h.COMFY_LOG, "w").write("Traceback...\nImportError: sageattention boom\n")
h.COMFY, saved = "http://127.0.0.1:1", h.COMFY
t0 = time.time()
try:
    h.wait_for_comfy(timeout=30); raise AssertionError("should fail")
except h.JobError as e:
    assert "exited during startup" in str(e) and "sageattention boom" in str(e), e
assert time.time() - t0 < 5, "did not fail fast"
h.COMFY = saved; os.remove("/tmp/comfyui.pid")
print("ok comfy crash reported with log")
print("ALL PASSED")
