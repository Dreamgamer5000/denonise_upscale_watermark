from __future__ import annotations

import numpy as np
from PIL import Image

from model_utils import denoise_with_trial_inference
from noise import apply_noise
from realesrgan_utils import upscale_realesrgan_x4


VALID_NOISES = {"gaussian", "blur", "salt_pepper"}


def apply_noise_combo(input_image: Image.Image, noise_types: list[str] | None) -> Image.Image:
    if input_image is None:
        raise ValueError("Please provide an input image.")

    output = input_image.convert("RGB")
    if not noise_types:
        return output

    for noise_type in noise_types:
        if noise_type not in VALID_NOISES:
            continue
        output = apply_noise(output, noise_type=noise_type)

    return output


def run_pipeline(
    input_image: Image.Image,
) -> tuple[Image.Image, Image.Image]:
    denoised = run_denoise(input_image)
    upscaled = run_upscale(denoised)
    return denoised, upscaled


def run_denoise(input_image: Image.Image) -> Image.Image:
    if input_image is None:
        raise ValueError("Please provide an input image.")

    rgb_input = input_image.convert("RGB")
    noisy_array = np.array(rgb_input)
    denoised_array = denoise_with_trial_inference(noisy_array)
    return Image.fromarray(denoised_array)


def run_upscale(input_image: Image.Image) -> Image.Image:
    if input_image is None:
        raise ValueError("Please provide an input image.")

    rgb_input = input_image.convert("RGB")
    image_array = np.array(rgb_input)
    upscaled_array = upscale_realesrgan_x4(image_array)

    return Image.fromarray(upscaled_array)
