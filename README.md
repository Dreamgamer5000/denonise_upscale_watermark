# denonise_upscale_watermark

Simple web GUI for:
1. Separate noise generation step (can combine multiple noise types)
2. Denoising with `models/inception_resnet.keras`
3. Upscaling with `RealESRGAN_x4plus` (x4)

## Files

- `app.py`: Gradio web UI
- `pipeline.py`: End-to-end inference pipeline
- `model_utils.py`: Denoiser loading + trial-image inference strategy
- `realesrgan_utils.py`: RealESRGAN weight download/init + upscale
- `noise.py`: Existing noise functions

## Setup

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python app.py
```

## UI Flow

1. Upload `Source Image`.
2. (Optional) Select one or more noise types and click `Generate Noise`.
	- This updates `Noise Output` and sets `Pipeline Input Image`.
3. You can also click `Use Original as Pipeline Input`.
4. Click `Run Denoise` to verify denoiser output first.
5. Click `Run Upscale` to upscale the denoised image.
6. Or click `Run Denoise + Upscale` to run both stages together.

## Outputs

- `Denoised Output`: result of only the Keras denoiser.
- `Denoised + x4 Upscaled Output`: denoised result passed through RealESRGAN_x4plus.
- `Status`: shows per-stage runtime in seconds.

## Speed Tips

- For faster results, use these UI settings:
	- `Upscale Factor`: `2`
	- `Max Input Side Before ESRGAN`: `640` (or lower)
- Larger images and `x4` upscale take much longer.

## GPU / CUDA Notes

- RealESRGAN runs in stable CPU mode by default.
- Enable GPU explicitly (faster, but may be unstable on some driver setups):

```bash
REALESRGAN_USE_GPU=1 python app.py
```

- You can tune ESRGAN tile size (default is `0` = no tiling):

```bash
REALESRGAN_TILE=256 python app.py
```

On startup/first use, the app ensures this file exists:

- `models/RealESRGAN_x4plus.pth`

If missing, it is downloaded automatically from the official Real-ESRGAN release URL.

## Notes

- `noise.py` is used as-is.
- Denoiser input compatibility is handled by trial inference:
	- tries original input size first,
	- then tries model-fixed size (if any),
	- then falls back to common square sizes.
- Output shown in the GUI is the final denoised + x4 upscaled image.
