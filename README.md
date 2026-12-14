---
license: apache-2.0
---

- This LoRA applies on MiniMaxh3 ref2va model
- Changes the Reference video identity face with the Reference(s) one(s)
- Uses a single Trigger word (Faceswap)
- Uses at strenght 1 
- The LoRA is pruned from blocks under the set fro treshold (less heavy, less lora artifacts, identical strength to trained base)
- Workflow is shared (CRT-Nodes), you can use your own (make sure your input video respect the MH3 format)

You can help me training cool models with runpod referal https://runpod.io?ref=u7b2habt so we both benefits, or with https://buymeacoffee.com/designedbycrt if you want to support these models. Thanks

## Examples

<div align="center">
<video width="100%" controls>
<source src="https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/main/videos/Faceswap_00120.mp4" type="video/mp4">
</video>
</div>

<details>
<summary><b>More examples</b></summary>
<br>

<table width="100%">
<tr>
<td width="50%" align="center"><video width="100%" controls><source src="https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/main/videos/Faceswap_00114.mp4" type="video/mp4"></video></td>
<td width="50%" align="center"><video width="100%" controls><source src="https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/main/videos/Faceswap_00058.mp4" type="video/mp4"></video></td>
</tr>
<tr>
<td width="50%" align="center"><video width="100%" controls><source src="https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/main/videos/Faceswap_00109.mp4" type="video/mp4"></video></td>
<td width="50%" align="center"><video width="100%" controls><source src="https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/main/videos/Faceswap_00107.mp4" type="video/mp4"></video></td>
</tr>
<tr>
<td width="50%" align="center"><video width="100%" controls><source src="https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/main/videos/Faceswap_00039.mp4" type="video/mp4"></video></td>
<td width="50%" align="center"><video width="100%" controls><source src="https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/main/videos/Faceswap_00040.mp4" type="video/mp4"></video></td>
</tr>
<tr>
<td colspan="2" align="center"><video width="50%" controls><source src="https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/main/videos/Faceswap_00013.mp4" type="video/mp4"></video></td>
</tr>
</table>

</details>

## Run on Modal (video faceswap API)

`modal_app.py` runs the native ComfyUI faceswap workflow (MiniMax-H3 ref2va + turbo LoRA + this LoRA) headless on a Modal B200.

```bash
modal run modal_app.py::download_models          # one-time: base models (~43 GB) into a Modal Volume
modal run modal_app.py --face face.jpg --video in.mp4 --out result.mp4 \
    --target-megapixels 0.92 --steps 12 --ref-image-size max
modal deploy modal_app.py                        # HTTP endpoint
```

```bash
curl -L -X POST "https://<workspace>--minimax-h3-faceswap-faceswap.us-east.modal.run" \
  -F face=@face.jpg -F video=@in.mp4 -o result.mp4
```

Optional fields: `face2`, `prompt`, `seed`, `steps`, `target_megapixels`, `max_length`, `lora_strength`, `ref_image_size`.
Tip: crop the reference photo to the head so clothing from the photo does not leak into the video.
