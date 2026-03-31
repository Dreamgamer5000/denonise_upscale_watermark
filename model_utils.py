from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import keras
import numpy as np
import tensorflow as tf

MODEL_PATH = Path(__file__).resolve().parent / "models" / "inception_resnet.keras"


@keras.saving.register_keras_serializable()
class CropToMatch(keras.layers.Layer):
    def call(self, inputs, *args, **kwargs):
        skip, target = inputs
        skip_shape = tf.shape(skip)
        target_shape = tf.shape(target)
        delta_h = skip_shape[1] - target_shape[1]
        delta_w = skip_shape[2] - target_shape[2]
        return skip[
            :,
            delta_h // 2: skip_shape[1] - (delta_h - delta_h // 2),
            delta_w // 2: skip_shape[2] - (delta_w - delta_w // 2),
            :,
        ]

    def compute_output_shape(self, input_shape):
        skip_shape, target_shape = input_shape
        return (skip_shape[0], target_shape[1], target_shape[2], skip_shape[3])

    def get_config(self):
        return super().get_config()


@keras.saving.register_keras_serializable()
class ResizeTo(keras.layers.Layer):
    def __init__(self, target_h: int, target_w: int, **kwargs):
        super().__init__(**kwargs)
        self.target_h = target_h
        self.target_w = target_w

    def call(self, inputs, *args, **kwargs):
        return tf.image.resize(inputs, (self.target_h, self.target_w))

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.target_h, self.target_w, input_shape[3])

    def get_config(self):
        return {
            **super().get_config(),
            "target_h": self.target_h,
            "target_w": self.target_w,
        }


def _to_float01(image_rgb_uint8: np.ndarray) -> np.ndarray:
    return image_rgb_uint8.astype(np.float32) / 255.0


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 4:
        image = image[0]
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0.0, 1.0) if image.max() <= 1.1 else np.clip(image, 0.0, 255.0)
        if image.max() <= 1.1:
            image = (image * 255.0).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    return image


@lru_cache(maxsize=1)
def load_denoiser_model() -> keras.Model:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Denoiser model not found at: {MODEL_PATH}")
    return keras.models.load_model(
        MODEL_PATH,
        custom_objects={"CropToMatch": CropToMatch, "ResizeTo": ResizeTo},
        compile=False,
    )


def _predict_once(model: keras.Model, image_rgb_uint8: np.ndarray) -> np.ndarray:
    batch = np.expand_dims(_to_float01(image_rgb_uint8), axis=0)
    pred = model.predict(batch, verbose=0)
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    return _to_uint8_rgb(pred)


def denoise_with_trial_inference(image_rgb_uint8: np.ndarray) -> np.ndarray:
    model = load_denoiser_model()

    original_h, original_w = image_rgb_uint8.shape[:2]
    candidates: list[tuple[int, int]] = [(original_w, original_h)]

    model_input_shape = getattr(model, "input_shape", None)
    if isinstance(model_input_shape, list):
        model_input_shape = model_input_shape[0]

    if isinstance(model_input_shape, tuple) and len(model_input_shape) >= 4:
        model_h, model_w = model_input_shape[1], model_input_shape[2]
        if isinstance(model_h, int) and isinstance(model_w, int):
            if (model_w, model_h) not in candidates:
                candidates.append((model_w, model_h))

    for s in (128, 256, 512):
        if (s, s) not in candidates:
            candidates.append((s, s))

    last_error: Exception | None = None

    for target_w, target_h in candidates:
        try:
            if (target_w, target_h) == (original_w, original_h):
                trial = image_rgb_uint8
            else:
                trial = cv2.resize(image_rgb_uint8, (target_w, target_h), interpolation=cv2.INTER_AREA)

            denoised = _predict_once(model, trial)

            if denoised.shape[:2] != (original_h, original_w):
                denoised = cv2.resize(denoised, (original_w, original_h), interpolation=cv2.INTER_CUBIC)

            return denoised
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Denoiser trial inference failed for all candidate sizes: {candidates}") from last_error
