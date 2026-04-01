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


CSS = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")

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

    verdict = "✦ VERIFIED" if detected else "✕ NOT VERIFIED"
    display_message = message if message else "N/A"
    return verdict, display_message, confidence, bit_error_rate

with gr.Blocks(title="InvisiMark — Restore & Verify") as demo:

    # ── Wordmark ──────────────────────────────────────────────────────────────
    gr.HTML("""
    <div id="app-header">
      <div class="title">INVISI<span>MARK</span></div>
      <div class="subtitle">Image Restoration &amp; Watermark Verification</div>
      <div class="rule"></div>
    </div>
    """, elem_id="header-shell")

    with gr.Tabs():

        # ── Restore tab ───────────────────────────────────────────────────────
        with gr.Tab("Restore"):
            with gr.Row(equal_height=False):

                # Left: inputs
                with gr.Column(scale=1):
                    with gr.Group():
                        gr.HTML('<div class="section-label">Source</div>')
                        restore_input = gr.Image(
                            type="pil",
                            label="Input Image",
                            elem_classes=["image-upload"],
                        )

                    with gr.Group():
                        gr.HTML('<div class="section-label">Parameters</div>')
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
                                label="Max Input Side (px)",
                            )

                    run_restore_button = gr.Button(
                        "Run Restoration",
                        variant="primary",
                        elem_id="restore-btn",
                    )

                # Right: outputs
                with gr.Column(scale=1, elem_classes=["output-col"]):
                    with gr.Group():
                        gr.HTML('<div class="section-label">Output</div>')
                        restore_output_image = gr.Image(
                            type="pil",
                            label="Restored + Watermarked",
                            elem_classes=["image-upload"],
                        )
                        restore_download_file = gr.File(label="Download Result (.png)")

            # Stats row
            with gr.Group():
                gr.HTML('<div class="section-label">Embed Statistics</div>')
                with gr.Row():
                    restore_runtime = gr.Number(
                        label="Runtime (s)",
                        precision=2,
                        interactive=False,
                        elem_id="stat-runtime",
                    )
                    restore_psnr = gr.Number(
                        label="PSNR (dB)",
                        precision=3,
                        interactive=False,
                        elem_id="stat-psnr",
                    )
                    restore_ssim = gr.Number(
                        label="SSIM",
                        precision=5,
                        interactive=False,
                        elem_id="stat-ssim",
                    )
                    restore_device = gr.Textbox(
                        label="Device",
                        interactive=False,
                        elem_id="stat-device",
                    )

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

        # ── Verify tab ────────────────────────────────────────────────────────
        with gr.Tab("Verify"):
            with gr.Row(equal_height=False):

                # Left: input
                with gr.Column(scale=1):
                    with gr.Group():
                        gr.HTML('<div class="section-label">Source</div>')
                        verify_input = gr.Image(
                            type="pil",
                            label="Image To Verify",
                            elem_classes=["image-upload"],
                        )
                    run_verify_button = gr.Button(
                        "Verify Watermark",
                        variant="primary",
                        elem_id="verify-btn",
                    )

                # Right: results
                with gr.Column(scale=1, elem_classes=["output-col"]):
                    with gr.Group():
                        gr.HTML('<div class="section-label">Verdict</div>')
                        with gr.Row():
                            verify_verdict = gr.Textbox(
                                label="Status",
                                interactive=False,
                                elem_id="verify-verdict",
                            )
                            verify_message = gr.Textbox(
                                label="Message",
                                interactive=False,
                                elem_id="verify-message",
                            )

                    with gr.Group():
                        gr.HTML('<div class="section-label">Signal Metrics</div>')
                        with gr.Row():
                            verify_confidence = gr.Number(
                                label="Confidence",
                                precision=4,
                                interactive=False,
                                elem_id="stat-confidence",
                            )
                            verify_ber = gr.Number(
                                label="Bit Error Rate",
                                precision=4,
                                interactive=False,
                                elem_id="stat-ber",
                            )

                    # Dynamic verdict banner injected by JS after result
                    gr.HTML("""
                    <div id="verdict-banner" style="display:none; margin-top:12px;"
                         class="verdict-panel">
                      <span class="verdict-icon" id="verdict-icon"></span>
                      <span class="verdict-text" id="verdict-text"></span>
                    </div>
                    <script>
                    (function() {
                      function updateBanner() {
                        const verdictEl = document.querySelector('#verify-verdict input, #verify-verdict textarea');
                        if (!verdictEl) return;
                        const val = (verdictEl.value || '').trim();
                        if (!val) return;
                        const banner = document.getElementById('verdict-banner');
                        const icon   = document.getElementById('verdict-icon');
                        const text   = document.getElementById('verdict-text');
                        if (!banner) return;
                        if (val.includes('VERIFIED') && !val.includes('NOT')) {
                          banner.className = 'verdict-panel verified';
                          icon.textContent  = '✦';
                          text.textContent  = val;
                        } else if (val.includes('NOT')) {
                          banner.className = 'verdict-panel unverified';
                          icon.textContent  = '✕';
                          text.textContent  = val;
                        }
                        banner.style.display = 'flex';
                      }
                      // Poll for changes (Gradio re-renders components dynamically)
                      setInterval(updateBanner, 800);
                    })();
                    </script>
                    """)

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
    demo.launch(
        css=CSS,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.orange,
            neutral_hue=gr.themes.colors.slate,
            font=gr.themes.GoogleFont("DM Sans"),
        ),
    )