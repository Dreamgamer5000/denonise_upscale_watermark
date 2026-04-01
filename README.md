# denonise_upscale_watermark

Simple web GUI that:
1. Upscales with `RealESRGAN_x4plus`
2. Embeds and verifies Invisimark watermark

## Files

- `app.py`: Gradio web UI
- `realesrgan_utils.py`: RealESRGAN weight download/init + upscale
- `invisimark/degraded.py`: Degraded-variant generators
- `invisimark/watermark.py`: Watermark embed/detect implementation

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
2. Click `Run Restore + Embed Watermark` to upscale and embed watermark before output.
3. Review structured restore metrics (`Runtime`, `Device`, `PSNR`, `SSIM`) and summary feedback.
4. In the `Verify` tab, choose an image and click `Verify Watermark`.
5. Review visual verification feedback (`VERIFIED` / `NOT VERIFIED`) plus confidence and bit error rate.

## Outputs

- `Restored + Watermarked`: RealESRGAN result after invisimark embed step.
- `Restore Metrics`: dedicated fields for runtime/device/PSNR/SSIM plus a summary panel.
- `Verification Metrics`: clear verdict, embedded message, confidence, and bit error rate.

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

- `app.py` directly calls `realesrgan_utils.py` and `invisimark/watermark.py`.
- `invisimark/degraded.py` remains available as a standalone CLI utility for degraded variant generation.
- Embed uses fixed key/message internally as defined in `watermark.py`.
