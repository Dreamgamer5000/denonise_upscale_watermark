from __future__ import annotations

import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from invisimark import watermark
from realesrgan_utils import get_last_upscale_device
from realesrgan_utils import upscale_realesrgan


def _save_temp_png(image) -> str:
    output_dir = Path(tempfile.mkdtemp(prefix="restore_result_"))
    output_path = output_dir / "restored_watermarked.png"
    image.convert("RGB").save(output_path, format="PNG")
    return str(output_path)


def restore_handler(source_image, upscale_factor, max_input_side):
    if source_image is None:
        raise gr.Error("Please upload an image first.")

    start = time.perf_counter()
    rgb_input = source_image.convert("RGB")
    upscaled_array = upscale_realesrgan(
        np.array(rgb_input),
        outscale=float(upscale_factor),
        max_input_side=int(max_input_side),
    )
    upscaled = Image.fromarray(upscaled_array)

    temp_dir = Path(tempfile.mkdtemp(prefix="watermark_embed_"))
    input_path = temp_dir / "upscaled_input.png"
    output_path = temp_dir / "upscaled_watermarked.png"
    upscaled.convert("RGB").save(input_path, format="PNG")
    embed_metrics = watermark.embed(
        str(input_path),
        watermark.FIXED_KEY,
        watermark.FIXED_MESSAGE,
        str(output_path),
    )
    watermarked = Image.open(output_path).convert("RGB")
    elapsed = time.perf_counter() - start
    device = get_last_upscale_device()
    psnr = float(embed_metrics.get("psnr", 0.0))
    ssim = float(embed_metrics.get("ssim", 0.0))
    download_path = _save_temp_png(watermarked)
    return watermarked, download_path, elapsed, device, psnr, ssim


def verify_handler(source_image):
    if source_image is None:
        raise gr.Error("Please upload an image first.")

    temp_dir = Path(tempfile.mkdtemp(prefix="watermark_detect_"))
    input_path = temp_dir / "detect_input.png"
    source_image.convert("RGB").save(input_path, format="PNG")
    result = watermark.detect(str(input_path), watermark.FIXED_KEY)
    detected = bool(result.get("detected"))
    message = result.get("message")
    bit_error_rate = float(result.get("bit_error_rate", 0.0))
    confidence = float(result.get("confidence", 0.0))

    verdict = "VERIFIED" if detected else "NOT VERIFIED"
    verdict_text = "Watermark detected successfully." if detected else "No valid watermark detected."
    display_message = message if message else "N/A"
    return verdict, display_message, confidence, bit_error_rate


with gr.Blocks(title="Restore + Verify") as demo:
    gr.Markdown("# Restore and Verify")

    with gr.Tab("Restore"):
        restore_input = gr.Image(type="pil", label="Input Image")

        with gr.Row():
            upscale_factor = gr.Dropdown(
                choices=[2, 3, 4],
                value=2,
                label="Upscale Factor",
            )
            max_input_side = gr.Slider(
                minimum=256,
                maximum=2048,
                step=64,
                value=640,
                label="Max Input Side",
            )

        run_restore_button = gr.Button("Restore Image")
        restore_output_image = gr.Image(type="pil", label="Restored + Watermarked")
        restore_download_file = gr.File(label="Download Result")
        restore_summary = gr.Markdown("### Waiting for restore run")

        with gr.Row():
            restore_runtime = gr.Number(label="Runtime (s)", precision=2, interactive=False)
            restore_device = gr.Textbox(label="Device", interactive=False)
            restore_psnr = gr.Number(label="PSNR", precision=3, interactive=False)
            restore_ssim = gr.Number(label="SSIM", precision=5, interactive=False)

        run_restore_button.click(
            fn=restore_handler,
            inputs=[restore_input, upscale_factor, max_input_side],
            outputs=[
                restore_output_image,
                restore_download_file,
                restore_runtime,
                restore_device,
                restore_psnr,
                restore_ssim,
            ],
        )

    with gr.Tab("Verify"):
        verify_input = gr.Image(type="pil", label="Image To Verify")
        run_verify_button = gr.Button("Verify Watermark")
        verify_summary = gr.Markdown("### Waiting for verification")

        with gr.Row():
            verify_verdict = gr.Textbox(label="Verification", interactive=False)
            verify_message = gr.Textbox(label="Embedded Message", interactive=False)

        with gr.Row():
            verify_confidence = gr.Number(label="Confidence", precision=4, interactive=False)
            verify_ber = gr.Number(label="Bit Error Rate", precision=4, interactive=False)

        run_verify_button.click(
            fn=verify_handler,
            inputs=[verify_input],
            outputs=[
                verify_verdict,
                verify_message,
                verify_confidence,
                verify_ber,
            ],
        )

if __name__ == "__main__":
    demo.launch()
