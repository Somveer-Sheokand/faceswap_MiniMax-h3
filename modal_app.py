"""
MiniMax-H3 REF2VA video face swap on Modal (ComfyUI headless).

Pipeline = Workflow_Native_FaceSwap/NativeFaceSwap_Workflow.json:
  ref image + ref video -> AIToolkit H3 RefVideo -> MiniMaxH3ReferenceToVideo("Faceswap")
  -> KSampler (turbo LoRA + SS_FaceSwap LoRA) -> AV decode -> mp4 with original audio

Usage (deploy to the akashsheokand522 workspace):
  modal run    --env main modal_app.py::download_models      # one-time, ~43 GB into a Volume
  modal run    modal_app.py --face face.jpg --video in.mp4   # CLI test, writes faceswap_out.mp4
  modal deploy modal_app.py                                  # HTTP endpoint

  (select workspace first:  modal profile activate akashsheokand522)

HTTP:
  curl -L -X POST "<endpoint-url>" -F face=@face.jpg -F video=@in.mp4 -o out.mp4
"""

import json
import subprocess
import time
import uuid
from pathlib import Path

import modal

try:  # only needed inside the web container
    from fastapi import File, UploadFile
except ImportError:  # local machine without fastapi
    File = UploadFile = None

APP_NAME = "minimax-h3-faceswap"
GPU = "B200"  # Blackwell: native NVFP4 text encoder. "H200"/"H100" also work (slower TE path).

COMFY_DIR = "/root/ComfyUI"  # POSIX strings for remote paths (Windows-safe)
MODELS_DIR = "/models"
COMFY = Path(COMFY_DIR)
MODELS = Path(MODELS_DIR)
HF_REPO = "Comfy-Org/MiniMax-H3"

UNET = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
TURBO_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
FACESWAP_LORA = "SS_FaceSwap_MiniMax_H3_REF2VA.safetensors"

HF_FILES = {
    f"diffusion_models/{UNET}": "diffusion_models",
    f"text_encoders/{TEXT_ENCODER}": "text_encoders",
    f"vae/{VIDEO_VAE}": "vae",
    f"vae/{AUDIO_VAE}": "vae",
    f"loras/{TURBO_LORA}": "loras",
}

LOCAL_DIR = Path(__file__).parent

volume = modal.Volume.from_name("minimax-h3-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch", "torchvision", "torchaudio",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .run_commands(
        f"git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git {COMFY_DIR}",
        f"pip install -r {COMFY_DIR}/requirements.txt",
        f"git clone --depth 1 https://github.com/ostris/ComfyUI-AIToolkit-MiniMaxH3.git "
        f"{COMFY_DIR}/custom_nodes/ComfyUI-AIToolkit-MiniMaxH3",
    )
    .pip_install("huggingface_hub[hf_xet]", "requests", "fastapi[standard]", "python-multipart")
    .run_commands(
        # point ComfyUI at the model Volume
        f"printf 'h3:\\n  base_path: {MODELS_DIR}\\n  diffusion_models: diffusion_models\\n"
        f"  text_encoders: text_encoders\\n  vae: vae\\n  loras: loras\\n' "
        f"> {COMFY_DIR}/extra_model_paths.yaml"
    )
    .add_local_file(
        LOCAL_DIR / FACESWAP_LORA, f"{COMFY_DIR}/models/loras/{FACESWAP_LORA}"
    )
)

app = modal.App(APP_NAME, image=image)


# --------------------------------------------------------------------------- models
@app.function(volumes={MODELS_DIR: volume}, timeout=3 * 3600, cpu=16, memory=32768)
def download_models():
    import os
    from concurrent.futures import ThreadPoolExecutor

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import hf_hub_download

    def fetch(item):
        repo_path, sub = item
        dest = MODELS / sub / Path(repo_path).name
        if dest.exists():
            print(f"[skip] {dest}", flush=True)
            return
        print(f"[download] {repo_path}", flush=True)
        p = hf_hub_download(HF_REPO, repo_path, local_dir=str(MODELS / "_hf"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        Path(p).rename(dest)
        print(f"[done] {repo_path}", flush=True)

    with ThreadPoolExecutor(len(HF_FILES)) as ex:
        list(ex.map(fetch, HF_FILES.items()))
    volume.commit()
    print("done")


# --------------------------------------------------------------------------- workflow
def build_prompt(face_names, video_name, prompt="Faceswap", seed=42, steps=8,
                 target_megapixels=0.5, max_length=0, lora_strength=1.0,
                 ref_image_size="match", prefix="faceswap"):
    if isinstance(face_names, str):
        face_names = [face_names]
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "lora_name": TURBO_LORA, "strength_model": 1.0}},
        "3": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["2", 0], "lora_name": FACESWAP_LORA, "strength_model": lora_strength}},
        "4": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": TEXT_ENCODER, "type": "minimax", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "8": {"class_type": "LoadVideo", "inputs": {"file": video_name}},
        "9": {"class_type": "AIToolkitMiniMaxH3RefVideo",
              "inputs": {"video": ["8", 0], "target_megapixels": target_megapixels, "max_length": max_length}},
        "10": {"class_type": "MiniMaxH3ReferenceToVideo",
               "inputs": {
                   "clip": ["4", 0], "vae": ["5", 0], "audio_vae": ["6", 0],
                   "prompt": prompt,
                   "width": ["9", 2], "height": ["9", 3], "length": ["9", 4],
                   "ref_image_size": ref_image_size,
                   "ref_videos.ref_video_0": ["9", 0],
                   "ref_video_audios.ref_video_audio_0": ["9", 1],
               }},
        "11": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["10", 0]}},
        "12": {"class_type": "KSampler",
               "inputs": {"model": ["3", 0], "positive": ["10", 0], "negative": ["11", 0],
                          "latent_image": ["10", 1], "seed": seed, "steps": steps, "cfg": 1.0,
                          "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "13": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["12", 0]}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["5", 0]}},
        "15": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["13", 1], "vae": ["6", 0]}},
        # keep the ORIGINAL (trimmed) reference soundtrack, like the native workflow
        "16": {"class_type": "CreateVideo", "inputs": {"images": ["14", 0], "audio": ["9", 1], "fps": 24.0}},
        "17": {"class_type": "SaveVideo",
               "inputs": {"video": ["16", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
    }
    for i, name in enumerate(face_names):  # <Picture 1>, <Picture 2>, ...
        wf[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        wf["10"]["inputs"][f"ref_images.ref_image_{i}"] = [f"img{i}", 0]
    return wf


@app.cls(gpu=GPU, volumes={MODELS_DIR: volume}, timeout=60 * 60,
         scaledown_window=300, max_containers=5)
class FaceSwap:
    @modal.enter()
    def start(self):
        import requests

        self.proc = subprocess.Popen(
            ["python", "main.py", "--listen", "127.0.0.1", "--port", "8188",
             "--disable-auto-launch"],
            cwd=COMFY,
        )
        for _ in range(600):
            try:
                if requests.get("http://127.0.0.1:8188/system_stats", timeout=2).ok:
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError("ComfyUI exited during startup")
            time.sleep(1)
        raise RuntimeError("ComfyUI did not start")

    @modal.method()
    def swap(self, face: bytes, face_ext: str, video: bytes, video_ext: str,
             extra_faces: list = (), **opts) -> bytes:
        import requests

        job = uuid.uuid4().hex[:10]
        inp = COMFY / "input"
        inp.mkdir(exist_ok=True)
        video_name = f"{job}_video{video_ext}"
        (inp / video_name).write_bytes(video)
        face_names = []
        for i, (b, ext) in enumerate([(face, face_ext), *extra_faces]):
            face_names.append(f"{job}_face{i}{ext}")
            (inp / face_names[-1]).write_bytes(b)

        wf = build_prompt(face_names, video_name, prefix=f"out/{job}", **opts)
        r = requests.post("http://127.0.0.1:8188/prompt",
                          json={"prompt": wf, "client_id": job})
        if not r.ok:
            raise RuntimeError(f"ComfyUI rejected prompt: {r.text}")
        pid = r.json()["prompt_id"]

        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("ComfyUI crashed")
            h = requests.get(f"http://127.0.0.1:8188/history/{pid}").json()
            if pid in h:
                status = h[pid].get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(json.dumps(status.get("messages"), indent=1)[-4000:])
                if status.get("completed"):
                    break
            time.sleep(2)

        outs = sorted((COMFY / "output" / "out").glob(f"{job}*.mp4"))
        if not outs:
            raise RuntimeError(f"No output video. History: {json.dumps(h[pid])[:2000]}")
        data = outs[-1].read_bytes()
        for f in [*(inp / n for n in face_names), inp / video_name, *outs]:
            f.unlink(missing_ok=True)
        return data


# --------------------------------------------------------------------------- HTTP
@app.function(timeout=60 * 60)
@modal.fastapi_endpoint(method="POST", docs=True)
async def faceswap(
    face: UploadFile = File(...),
    video: UploadFile = File(...),
    face2: UploadFile | None = File(None),
    prompt: str = "Faceswap",
    seed: int = 42,
    steps: int = 8,
    target_megapixels: float = 0.5,
    max_length: int = 0,
    lora_strength: float = 1.0,
    ref_image_size: str = "match",
):
    from fastapi import Response

    extra = []
    if face2 is not None:
        extra.append((await face2.read(), Path(face2.filename or "f2.jpg").suffix or ".jpg"))

    data = await FaceSwap().swap.remote.aio(
        await face.read(), Path(face.filename or "f.jpg").suffix or ".jpg",
        await video.read(), Path(video.filename or "v.mp4").suffix or ".mp4",
        prompt=prompt, seed=seed, steps=steps, target_megapixels=target_megapixels,
        max_length=max_length, lora_strength=lora_strength,
        ref_image_size=ref_image_size, extra_faces=extra,
    )
    return Response(content=data, media_type="video/mp4",
                    headers={"Content-Disposition": 'attachment; filename="faceswap.mp4"'})


# --------------------------------------------------------------------------- CLI
@app.local_entrypoint()
def main(face: str = "Workflow_Native_FaceSwap/Example_REF_Image.jpg",
         video: str = "Workflow_Native_FaceSwap/Example_REF_Video.mp4",
         out: str = "faceswap_out.mp4", seed: int = 42, steps: int = 8,
         target_megapixels: float = 0.5, max_length: int = 0, face2: str = "",
         prompt: str = "Faceswap", ref_image_size: str = "match", lora_strength: float = 1.0):
    fp, vp = Path(face), Path(video)
    extra = [(Path(face2).read_bytes(), Path(face2).suffix)] if face2 else []
    t = time.time()
    data = FaceSwap().swap.remote(
        fp.read_bytes(), fp.suffix, vp.read_bytes(), vp.suffix,
        seed=seed, steps=steps, target_megapixels=target_megapixels, max_length=max_length,
        prompt=prompt, ref_image_size=ref_image_size, lora_strength=lora_strength,
        extra_faces=extra,
    )
    Path(out).write_bytes(data)
    print(f"saved {out} ({len(data)/1e6:.1f} MB) in {time.time()-t:.0f}s")
