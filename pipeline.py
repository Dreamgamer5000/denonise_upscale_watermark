from __future__ import annotations

import numpy as np
from PIL import Image

from realesrgan_utils import upscale_realesrgan


def run_pipeline(
    input_image: Image.Image,
    outscale: float = 4.0,
    max_input_side: int = 0,
) -> Image.Image:
    return run_upscale(input_image, outscale=outscale, max_input_side=max_input_side)


def run_upscale(
    input_image: Image.Image,
    outscale: float = 4.0,
    max_input_side: int = 0,
) -> Image.Image:
    if input_image is None:
        raise ValueError("Please provide an input image.")

    rgb_input = input_image.convert("RGB")
    image_array = np.array(rgb_input)
    upscaled_array = upscale_realesrgan(
        image_array,
        outscale=outscale,
        max_input_side=max_input_side,
    )

    return Image.fromarray(upscaled_array)
