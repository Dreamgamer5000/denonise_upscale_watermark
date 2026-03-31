from __future__ import annotations

import time

import gradio as gr

from pipeline import apply_noise_combo, run_denoise, run_pipeline, run_upscale
from realesrgan_utils import get_last_upscale_device


def generate_noisy_image(source_image, selected_noises):
    if source_image is None:
        raise gr.Error("Please upload an input image first.")
    noisy = apply_noise_combo(source_image, selected_noises)
    return noisy, noisy, "Noise generated. Pipeline input updated."


def process_pipeline(source_image, pipeline_input_image, upscale_factor, max_input_side):
    image_for_pipeline = pipeline_input_image or source_image
    if image_for_pipeline is None:
        raise gr.Error("Please upload an input image first.")

    start = time.perf_counter()
    denoised, upscaled = run_pipeline(
        image_for_pipeline,
        outscale=float(upscale_factor),
        max_input_side=int(max_input_side),
    )
    elapsed = time.perf_counter() - start
    device = get_last_upscale_device()
    return denoised, upscaled, (
        f"Done in {elapsed:.1f}s (ESRGAN device: {device}, x{upscale_factor}, max-side {int(max_input_side)}px)"
    )


def process_denoise(source_image, pipeline_input_image):
    image_for_pipeline = pipeline_input_image or source_image
    if image_for_pipeline is None:
        raise gr.Error("Please upload an input image first.")

    start = time.perf_counter()
    denoised = run_denoise(image_for_pipeline)
    elapsed = time.perf_counter() - start
    return denoised, denoised, f"Denoise done in {elapsed:.1f}s"


def process_upscale(source_image, pipeline_input_image, denoised_output, upscale_factor, max_input_side):
    image_for_upscale = denoised_output or pipeline_input_image or source_image
    if image_for_upscale is None:
        raise gr.Error("Please provide an image to upscale.")

    start = time.perf_counter()
    try:
        upscaled = run_upscale(
            image_for_upscale,
            outscale=float(upscale_factor),
            max_input_side=int(max_input_side),
        )
    except Exception as exc:
        raise gr.Error(
            "Upscale failed. If your driver is unstable, run default CPU mode. "
            "Only enable GPU explicitly with REALESRGAN_USE_GPU=1. "
            f"Details: {exc}"
        ) from exc
    elapsed = time.perf_counter() - start
    device = get_last_upscale_device()
    return upscaled, (
        f"Upscale done in {elapsed:.1f}s (ESRGAN device: {device}, x{upscale_factor}, max-side {int(max_input_side)}px)"
    )


with gr.Blocks(title="Denoise + RealESRGAN x4") as demo:
    gr.Markdown("# Denoise + Upscale WebGUI")
    gr.Markdown(
        "Step 1: Upload and optionally generate combined noise. Step 2: run denoise, upscale, or both."
    )

    with gr.Row():
        source_image = gr.Image(type="pil", label="Source Image")
        noisy_preview = gr.Image(type="pil", label="Noise Output")
        pipeline_input_image = gr.Image(type="pil", label="Pipeline Input Image")

    with gr.Row():
        denoised_output = gr.Image(type="pil", label="Denoised Output")
        final_output = gr.Image(type="pil", label="Denoised + x4 Upscaled Output")

    with gr.Row():
        noise_types = gr.CheckboxGroup(
            choices=["gaussian", "blur", "salt_pepper"],
            value=["gaussian"],
            label="Noise Combination (applied in selected order)",
        )
        generate_noise_button = gr.Button("Generate Noise")

    with gr.Row():
        copy_original_button = gr.Button("Use Original as Pipeline Input")
        denoise_button = gr.Button("Run Denoise")
        upscale_button = gr.Button("Run Upscale")
        run_button = gr.Button("Run Denoise + Upscale")

    with gr.Row():
        upscale_factor = gr.Dropdown(
            choices=[2, 3, 4],
            value=2,
            label="Upscale Factor (lower = faster)",
        )
        max_input_side = gr.Slider(
            minimum=256,
            maximum=2048,
            step=64,
            value=640,
            label="Max Input Side Before ESRGAN (lower = faster)",
        )

    status_text = gr.Textbox(label="Status", interactive=False)

    generate_noise_button.click(
        fn=generate_noisy_image,
        inputs=[source_image, noise_types],
        outputs=[noisy_preview, pipeline_input_image, status_text],
    )

    copy_original_button.click(
        fn=lambda image: (image, "Original image copied to pipeline input."),
        inputs=[source_image],
        outputs=[pipeline_input_image, status_text],
    )

    denoise_button.click(
        fn=process_denoise,
        inputs=[source_image, pipeline_input_image],
        outputs=[denoised_output, pipeline_input_image, status_text],
    )

    upscale_button.click(
        fn=process_upscale,
        inputs=[source_image, pipeline_input_image, denoised_output, upscale_factor, max_input_side],
        outputs=[final_output, status_text],
    )

    run_button.click(
        fn=process_pipeline,
        inputs=[source_image, pipeline_input_image, upscale_factor, max_input_side],
        outputs=[denoised_output, final_output, status_text],
    )

if __name__ == "__main__":
    demo.launch()
