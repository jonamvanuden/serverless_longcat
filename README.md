# serverless_longcat

RunPod serverless worker: **image + audio → talking-head video**. It runs your ComfyUI LongCat Avatar workflow, which is baked into the image.

## Setup (once)

1. **Export the workflow:** in ComfyUI, go to *Workflow → Export (API)* and save it as `workflow_api.json` in this folder.
   It must have exactly one `LoadImage` and one audio loader (`LoadAudio` / `VHS_LoadAudioUpload` / `VHS_LoadAudio`).
   If there are more, set the env var `IMAGE_NODE_ID` / `AUDIO_NODE_ID`.
2. **Custom nodes:** edit the `comfy-node-install` line in the `Dockerfile` so it matches `ls custom_nodes` on your pod. Add sageattention.
3. **Models → network volume:** keep them where they are on the pod (`/workspace/runpod-slim/ComfyUI/models`).
   Serverless mounts the same volume at `/runpod-volume`, and `entrypoint.sh` links ComfyUI's models folder there.
   For a different location, set the env var `MODELS_DIR`. The endpoint must be in the volume's datacenter.
4. **Cold start:** the workflow loads `LongCat-Avatar-15_fp8_e4m3fn_dmd_s0.9.safetensors` (DMD LoRA baked in at strength 0.9 with `tools/merge_lora.py --strength 0.9`: better skin texture than 1.0, same 8 steps), so there is no LoRA merge at load. Re-run the script if the LoRA or base model changes.
5. **Endpoint:** create it from this GitHub repo (RunPod builds it), pick a 5090 GPU, attach the volume, and set
   execution timeout ≥ 3 h (or match `JOB_TIMEOUT`). Turn on FlashBoot. Use 0 active workers (pay per use).

## Call it

```bash
curl -X POST https://api.runpod.ai/v2/$ENDPOINT_ID/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": {
        "image": "https://.../face.png",
        "audio": "https://.../voice.wav",
        "upload_url": "https://<presigned PUT url>",
        "public_url": "https://.../out.mp4"
      }}'
# then poll GET /v2/$ENDPOINT_ID/status/<job id>
```

- `image` / `audio` each accept a URL, a data URI, or raw base64 (add `image_ext` / `audio_ext` for raw base64).
- Without `upload_url`, the video comes back as `video_base64`. That is fine for short clips. Use `upload_url` for long ones, because RunPod caps payload size.
- `overrides`: `{"<node_id>": {"<input>": value}}` changes values per request, e.g. seed or resolution.
- Use `/run` + status polling, not `/runsync`, because jobs take minutes.
- **One call does the whole video.** The longform workflow renders one 93-frame window per ComfyUI queue item. The handler re-queues until the node writes `.finished` (1 min audio ≈ 19 chunks). `/status` shows `chunks_done` while it runs. If 3 passes in a row produce no new chunk, the job fails instead of looping.
- Set the endpoint's execution timeout to at least the longest audio × ~25 (1 min → ~25 min; the default `JOB_TIMEOUT` is 3 h).

## Test locally (no GPU)

`python tests/test_handler.py` runs the handler against a fake ComfyUI.
