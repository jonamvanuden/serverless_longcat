"""
RunPod serverless handler: image + audio -> talking-head video via a baked-in ComfyUI workflow.

Replaces /handler.py of runpod/worker-comfyui (/start.sh launches ComfyUI on 127.0.0.1:8188,
then runs this file).

Request:
{
  "input": {
    "image": "<https url | data URI | raw base64>",
    "audio": "<https url | data URI | raw base64>",
    "image_ext": "png",            # optional, only needed for raw base64
    "audio_ext": "wav",            # optional, only needed for raw base64
    "upload_url": "<presigned PUT url>",   # optional; else video is returned as base64
    "public_url": "<url the file will be reachable at>",  # optional, returned with upload_url
    "overrides": { "<node_id>": { "<input_name>": <value> } }   # optional workflow tweaks
  }
}

Response: {"video_url": ...} or {"video_base64": ..., "filename": ...}, plus "seconds".
"""
import base64
import binascii
import json
import os
import time
import uuid

import shutil

import requests
import runpod

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
INPUT_DIR = os.environ.get("COMFY_INPUT_DIR", "/comfyui/input")
OUTPUT_DIR = os.environ.get("COMFY_OUTPUT_DIR", "/comfyui/output")
WORKFLOW_PATH = os.environ.get("WORKFLOW_PATH", "/workflow_api.json")
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT", "10800"))  # 1 min audio ~ 19 chunks ~ 25 min on a 5090
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "2"))
IMAGE_NODE_ID = os.environ.get("IMAGE_NODE_ID")  # force a node if auto-detect is ambiguous
AUDIO_NODE_ID = os.environ.get("AUDIO_NODE_ID")

# class_type -> input field that takes the file
IMAGE_LOADERS = {"LoadImage": "image"}
AUDIO_LOADERS = {"LoadAudio": "audio", "VHS_LoadAudioUpload": "audio", "VHS_LoadAudio": "audio_file"}
FULL_PATH_LOADERS = {"VHS_LoadAudio"}  # these want an absolute path, not a filename
VIDEO_EXTS = (".mp4", ".webm", ".mov", ".mkv")
MAX_PASSES = int(os.environ.get("MAX_PASSES", "1000"))
STALL_PASSES = int(os.environ.get("STALL_PASSES", "3"))  # passes in a row with no new chunk -> give up
SESSION_ROOT = "longcat_longform"  # comfyui-longcat-longform: output/longcat_longform/<session>/
# comfyui-longcat-longform renders ONE window per queued prompt; we re-queue until the stitched file exists
LONGFORM_SPLIT = "LongCatLongformSplit"
LONGFORM_NAME = "LongCatLongformAudioName"
FINAL_SUFFIX = "_final"


class JobError(Exception):
    pass


# ---------- comfy ----------

COMFY_LOG = "/tmp/comfyui.log"
COMFY_START_TIMEOUT = int(os.environ.get("COMFY_START_TIMEOUT", "600"))


def comfy_log_tail(n=60):
    try:
        with open(COMFY_LOG, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return "(no ComfyUI log)"


def comfy_alive():
    """False once the ComfyUI process started by entrypoint.sh has exited."""
    try:
        with open("/tmp/comfyui.pid") as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return True  # unknown: don't claim it died
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_for_comfy(timeout=None):
    deadline = time.time() + (timeout or COMFY_START_TIMEOUT)
    while time.time() < deadline:
        try:
            if requests.get(f"{COMFY}/system_stats", timeout=5).ok:
                return
        except requests.RequestException:
            pass
        if not comfy_alive():
            raise JobError("ComfyUI exited during startup. Last log lines:\n" + comfy_log_tail())
        time.sleep(1)
    raise JobError(f"ComfyUI did not come up in {timeout or COMFY_START_TIMEOUT}s. Last log lines:\n" + comfy_log_tail())


def queue_prompt(workflow):
    r = requests.post(f"{COMFY}/prompt", json={"prompt": workflow, "client_id": str(uuid.uuid4())}, timeout=30)
    if not r.ok:
        raise JobError(f"ComfyUI rejected workflow ({r.status_code}): {r.text[:2000]}")
    return r.json()["prompt_id"]


def wait_for_history(prompt_id, job, deadline, label=""):
    start = time.time()
    last_update = 0
    while time.time() < deadline:
        r = requests.get(f"{COMFY}/history/{prompt_id}", timeout=30)
        if r.ok and prompt_id in r.json():
            entry = r.json()[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                msgs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                detail = msgs[-1][1] if msgs else status
                raise JobError(f"Workflow failed: {json.dumps(detail)[:2000]}\nComfyUI log:\n{comfy_log_tail(40)}")
            if status.get("completed", True):
                return entry
        if time.time() - last_update > 30:
            runpod.serverless.progress_update(job, {"stage": label, "elapsed_s": int(time.time() - start)})
            last_update = time.time()
        time.sleep(POLL_INTERVAL)
    raise JobError(f"Timed out after {JOB_TIMEOUT}s")


# ---------- inputs ----------

def load_bytes(value, default_ext):
    """Return (bytes, ext) from a URL, data URI or raw base64 string."""
    if not isinstance(value, str) or not value:
        raise JobError("missing input")
    if value.startswith(("http://", "https://")):
        r = requests.get(value, timeout=120)
        r.raise_for_status()
        ext = os.path.splitext(value.split("?")[0])[1].lstrip(".") or default_ext
        return r.content, ext
    ext = default_ext
    if value.startswith("data:"):
        header, _, value = value.partition(",")
        mime = header[5:].split(";")[0]  # e.g. audio/wav
        if "/" in mime:
            ext = {"jpeg": "jpg", "mpeg": "mp3", "x-wav": "wav", "wave": "wav"}.get(mime.split("/")[1], mime.split("/")[1])
    try:
        return base64.b64decode(value, validate=False), ext
    except binascii.Error as e:
        raise JobError(f"bad base64: {e}")


def find_node(workflow, loaders, forced_id, label):
    if forced_id:
        if forced_id not in workflow:
            raise JobError(f"{label} node {forced_id} not in workflow")
        return forced_id
    hits = [nid for nid, n in workflow.items() if n.get("class_type") in loaders]
    if len(hits) != 1:
        raise JobError(f"expected exactly 1 {label} loader node, found {hits}; set {label.upper()}_NODE_ID")
    return hits[0]


def patch_workflow(workflow, image_name, audio_name, overrides):
    img_id = find_node(workflow, IMAGE_LOADERS, IMAGE_NODE_ID, "image")
    aud_id = find_node(workflow, AUDIO_LOADERS, AUDIO_NODE_ID, "audio")

    img = workflow[img_id]
    img["inputs"][IMAGE_LOADERS.get(img["class_type"], "image")] = image_name

    aud = workflow[aud_id]
    field = AUDIO_LOADERS.get(aud["class_type"], "audio")
    aud["inputs"][field] = os.path.join(INPUT_DIR, audio_name) if aud["class_type"] in FULL_PATH_LOADERS else audio_name

    for n in workflow.values():
        if n.get("class_type") == LONGFORM_NAME:
            n["inputs"]["name_suffix"] = FINAL_SUFFIX
            n["inputs"]["source_title"] = ""

    for nid, inputs in (overrides or {}).items():
        if nid not in workflow:
            raise JobError(f"override node {nid} not in workflow")
        workflow[nid]["inputs"].update(inputs)
    return workflow


# ---------- outputs ----------

def find_video(history_entry):
    files = []
    for node_out in history_entry.get("outputs", {}).values():
        for key in ("gifs", "videos", "images"):
            for item in node_out.get(key, []) or []:
                name = item.get("filename", "")
                if name.lower().endswith(VIDEO_EXTS):
                    path = item.get("fullpath") or os.path.join(OUTPUT_DIR, item.get("subfolder", ""), name)
                    if os.path.exists(path):
                        files.append(path)
    if not files:
        raise JobError(f"no video in outputs: {json.dumps(history_entry.get('outputs', {}))[:1500]}")
    with_audio = [f for f in files if "-audio" in os.path.basename(f)]  # VHS writes <name>-audio.mp4 when muxing
    pool = with_audio or files
    return max(pool, key=os.path.getsize)


def session_files(stem):
    out = []
    for root, _, names in os.walk(OUTPUT_DIR):
        out += [os.path.join(root, n) for n in names if n.startswith(stem)]
    return out


def session_dir(stem):
    # session = LoadAudio file stem + name_suffix (LongCatLongformAudioName)
    return os.path.join(OUTPUT_DIR, SESSION_ROOT, stem + FINAL_SUFFIX)


def find_final(stem):
    """The stitched video, once Write/stitch has written <session>/.finished (holds its path)."""
    marker = os.path.join(session_dir(stem), ".finished")
    if not os.path.exists(marker):
        return None
    with open(marker, encoding="utf-8") as f:
        path = f.readline().strip()
    if not os.path.exists(path):  # written with ComfyUI's absolute output dir; fall back to ours
        path = os.path.join(OUTPUT_DIR, stem + FINAL_SUFFIX + ".mp4")
    if not os.path.exists(path):
        raise JobError(f".finished exists but the video is missing: {path}")
    return path


def chunks_done(stem):
    try:
        return sum(1 for n in os.listdir(session_dir(stem)) if n.startswith("chunk_") and n.endswith(".mp4"))
    except FileNotFoundError:
        return 0


def deliver(path, upload_url, public_url):
    if upload_url:
        with open(path, "rb") as f:
            r = requests.put(upload_url, data=f, headers={"Content-Type": "video/mp4"}, timeout=600)
        r.raise_for_status()
        return {"video_url": public_url or upload_url.split("?")[0]}
    with open(path, "rb") as f:
        return {"video_base64": base64.b64encode(f.read()).decode(), "filename": os.path.basename(path)}


# ---------- handler ----------

def handler(job):
    t0 = time.time()
    inp = job.get("input") or {}
    tag = uuid.uuid4().hex[:12]
    stem = f"in_{tag}"
    written = []
    video = None
    try:
        img_bytes, img_ext = load_bytes(inp.get("image"), inp.get("image_ext", "png"))
        aud_bytes, aud_ext = load_bytes(inp.get("audio"), inp.get("audio_ext", "wav"))
        image_name, audio_name = f"in_{tag}.{img_ext}", f"in_{tag}.{aud_ext}"
        os.makedirs(INPUT_DIR, exist_ok=True)
        for name, data in ((image_name, img_bytes), (audio_name, aud_bytes)):
            p = os.path.join(INPUT_DIR, name)
            with open(p, "wb") as f:
                f.write(data)
            written.append(p)

        with open(WORKFLOW_PATH) as f:
            workflow = json.load(f)
        workflow = patch_workflow(workflow, image_name, audio_name, inp.get("overrides"))

        wait_for_comfy()
        deadline = t0 + JOB_TIMEOUT
        longform = any(n.get("class_type") == LONGFORM_SPLIT for n in workflow.values())
        if not longform:
            video = find_video(wait_for_history(queue_prompt(workflow), job, deadline, "render"))
        else:
            stalled, last = 0, -1
            for i in range(1, MAX_PASSES + 1):
                # one queue item = one 93-frame window; Split picks the next unfinished chunk from disk
                wait_for_history(queue_prompt(workflow), job, deadline, f"chunk pass {i}")
                video = find_final(stem)
                if video:
                    break
                done = chunks_done(stem)
                stalled = stalled + 1 if done == last else 0
                if stalled >= STALL_PASSES:
                    raise JobError(f"no progress for {STALL_PASSES} passes at {done} chunks; check worker logs")
                last = done
                runpod.serverless.progress_update(job, {"chunks_done": done, "elapsed_s": int(time.time() - t0)})
            else:
                raise JobError(f"no final video after {MAX_PASSES} passes")
        passes = i if longform else 1
        result = deliver(video, inp.get("upload_url"), inp.get("public_url"))
        result["seconds"] = round(time.time() - t0, 1)
        result["passes"] = passes
        return result
    except (JobError, requests.RequestException) as e:
        return {"error": str(e)}
    finally:
        for p in written + ([video] if video else []) + session_files(stem):
            try:
                os.remove(p)
            except OSError:
                pass
        for root, dirs, _ in os.walk(OUTPUT_DIR):
            for d in dirs:
                if d.startswith(stem):
                    shutil.rmtree(os.path.join(root, d), ignore_errors=True)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
