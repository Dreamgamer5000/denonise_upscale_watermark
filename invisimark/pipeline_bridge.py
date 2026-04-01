from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

from PIL import Image

from invisimark import watermark


def generate_degraded_variants(source_image: Image.Image) -> dict[str, Image.Image]:
    if source_image is None:
        raise ValueError("Please provide an input image.")

    from invisimark.degraded import build_attack_specs

    src = source_image.convert("RGB")
    variants: dict[str, Image.Image] = {"original": src}

    for attack_name, param_tag, attack_fn in build_attack_specs():
        label = f"{attack_name}:{param_tag}"
        variants[label] = attack_fn(src)

    return variants


def create_degraded_zip(variants: dict[str, Image.Image]) -> str:
    if not variants:
        raise ValueError("No degraded variants available. Generate them first.")

    temp_dir = Path(tempfile.mkdtemp(prefix="degraded_variants_"))
    zip_path = temp_dir / "degraded_variants.zip"

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for label, image in variants.items():
            safe_label = label.replace(":", "_").replace("/", "_").replace(" ", "_")
            image_path = temp_dir / f"{safe_label}.png"
            image.convert("RGB").save(image_path, format="PNG")
            zf.write(image_path, arcname=image_path.name)

    return str(zip_path)


def embed_watermark_on_image(image: Image.Image) -> tuple[Image.Image, dict]:
    if image is None:
        raise ValueError("Please provide an image to watermark.")

    temp_dir = Path(tempfile.mkdtemp(prefix="watermark_embed_"))
    input_path = temp_dir / "upscaled_input.png"
    output_path = temp_dir / "upscaled_watermarked.png"

    image.convert("RGB").save(input_path, format="PNG")
    metrics = watermark.embed(str(input_path), watermark.FIXED_KEY, watermark.FIXED_MESSAGE, str(output_path))

    watermarked = Image.open(output_path).convert("RGB")
    return watermarked, metrics


def detect_watermark_on_image(image: Image.Image) -> dict:
    if image is None:
        raise ValueError("Please provide an image for detection.")

    temp_dir = Path(tempfile.mkdtemp(prefix="watermark_detect_"))
    input_path = temp_dir / "detect_input.png"

    image.convert("RGB").save(input_path, format="PNG")
    return watermark.detect(str(input_path), watermark.FIXED_KEY)
