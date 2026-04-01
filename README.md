# denonise_upscale_watermark

Simple web GUI with two phases:
1. Generate degraded image variants and choose one as pipeline input
2. Upscale with `RealESRGAN_x4plus` and then embed Invisimark watermark

## Files

- `app.py`: Gradio web UI
- `pipeline.py`: RealESRGAN upscaling pipeline
- `realesrgan_utils.py`: RealESRGAN weight download/init + upscale
- `invisimark/degraded.py`: Degraded-variant generators
- `invisimark/watermark.py`: Watermark embed/detect implementation
- `invisimark/pipeline_bridge.py`: Bridge helpers for degraded variants + zip + embed/detect I/O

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
2. Click `Generate Degraded Variants`.
3. Pick a variant in `Degraded Variant Selection`.
4. Click `Preview Selected Variant` and then `Use Selected as Pipeline Input`.
5. (Optional) Click `Generate ZIP (All Degraded)` to download all variants.
6. Click `Run Upscale + Watermark` to upscale and embed watermark before output.
7. In the `Watermark Detection` section, choose an image and click `Detect Watermark`.

## Outputs

- `Watermarked Upscaled Output`: RealESRGAN result after invisimark embed step.
- `Status`: runtime/device plus embed metrics (`PSNR`, `SSIM`).
- `Detection Result`: `detected`, `message`, `bit_error_rate`, `confidence`.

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

- `invisimark/watermark.py` is used directly and not modified by UI logic.
- Embed uses fixed key/message internally as defined in `watermark.py`.
