from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys
import types
from urllib.request import urlretrieve

import cv2
import numpy as np
import torch

try:
    import torchvision.transforms.functional_tensor  # type: ignore
except ModuleNotFoundError:
    import torchvision.transforms.functional as tv_functional

    functional_tensor_module = types.ModuleType("torchvision.transforms.functional_tensor")
    setattr(functional_tensor_module, "rgb_to_grayscale", tv_functional.rgb_to_grayscale)
    sys.modules["torchvision.transforms.functional_tensor"] = functional_tensor_module

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

MODELS_DIR = Path(__file__).resolve().parent / "models"
REALESRGAN_X4PLUS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
REALESRGAN_X4PLUS_WEIGHTS = MODELS_DIR / "RealESRGAN_x4plus.pth"
_LAST_UPSCALE_DEVICE = "unknown"


def ensure_realesrgan_weights() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not REALESRGAN_X4PLUS_WEIGHTS.exists():
        urlretrieve(REALESRGAN_X4PLUS_URL, REALESRGAN_X4PLUS_WEIGHTS)
    return REALESRGAN_X4PLUS_WEIGHTS


def _get_tile_size() -> int:
    tile_from_env = os.getenv("REALESRGAN_TILE", "").strip()
    if tile_from_env:
        try:
            return max(int(tile_from_env), 0)
        except ValueError:
            pass
    return 0


@lru_cache(maxsize=1)
def get_realesrgan_upsampler() -> RealESRGANer:
    model_path = ensure_realesrgan_weights()
    rrdb_model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4,
    )
    use_gpu = os.getenv("REALESRGAN_USE_GPU", "0").strip() == "1"
    use_cuda = torch.cuda.is_available() and use_gpu
    tile_size = _get_tile_size()
    return RealESRGANer(
        scale=4,
        model_path=str(model_path),
        model=rrdb_model,
        tile=tile_size,
        tile_pad=10,
        pre_pad=0,
        half=use_cuda,
        device=torch.device("cuda" if use_cuda else "cpu"),
    )


def get_last_upscale_device() -> str:
    return _LAST_UPSCALE_DEVICE


def upscale_realesrgan(
    image_rgb_uint8: np.ndarray,
    outscale: float = 4.0,
    max_input_side: int = 0,
) -> np.ndarray:
    image_rgb_uint8 = np.asarray(image_rgb_uint8)
    if max_input_side > 0:
        height, width = image_rgb_uint8.shape[:2]
        longest_side = max(height, width)
        if longest_side > max_input_side:
            scale = max_input_side / float(longest_side)
            target_width = max(1, int(round(width * scale)))
            target_height = max(1, int(round(height * scale)))
            image_rgb_uint8 = cv2.resize(
                image_rgb_uint8,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )

    image_bgr = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2BGR)
    global _LAST_UPSCALE_DEVICE
    upsampler = get_realesrgan_upsampler()
    _LAST_UPSCALE_DEVICE = "cuda" if upsampler.device.type == "cuda" else "cpu"
    output_bgr, _ = upsampler.enhance(image_bgr, outscale=outscale)
    return cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)


def upscale_realesrgan_x4(image_rgb_uint8: np.ndarray) -> np.ndarray:
    return upscale_realesrgan(image_rgb_uint8, outscale=4.0, max_input_side=0)
