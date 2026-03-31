import cv2
import numpy as np
from PIL import Image

def gaussian_blur(image: np.ndarray) -> np.ndarray:
    """Apply Gaussian blur to a single image array."""
    return cv2.GaussianBlur(image, (35, 35), cv2.BORDER_DEFAULT)

def gaussian_noise(image: np.ndarray) -> np.ndarray:
    """Add Gaussian noise to a single image array."""
    # Convert to float to prevent uint8 overflow wrap-around when adding noise
    img = image.astype(np.float32)

    mean = 10
    std = 50
    noise = np.random.normal(mean, std, img.shape)
    
    # Add noise, clip values to valid image range, and convert back
    noisy = np.clip(img + noise, 0, 255).astype(np.uint8)
    return noisy

def salt_and_pepper_noise(image: np.ndarray, p: float = 0.05) -> np.ndarray:
    """Apply salt-and-pepper noise to a single image array."""
    out = image.copy()
    h, w, c = out.shape
    rand = np.random.random((h, w))

    out[rand < p / 2] = 0        # pepper
    out[(rand >= p / 2) & (rand < p)] = 255  # salt
    return out

# ---------------------------------------------------------------------------
# GUI Integration Wrapper
# ---------------------------------------------------------------------------

def apply_noise(pil_image: Image.Image, noise_type: str = "gaussian") -> Image.Image:
    """
    Wrapper function called by app.py. 
    Takes a PIL Image, converts it, applies noise, and returns a PIL Image.
    """
    # 1. Convert PIL Image to Numpy Array
    img_array = np.array(pil_image)
    
    # 2. Apply chosen noise (Defaulting to Gaussian here)
    if noise_type == "gaussian":
        noisy_array = gaussian_noise(img_array)
    elif noise_type == "blur":
        noisy_array = gaussian_blur(img_array)
    elif noise_type == "salt_pepper":
        noisy_array = salt_and_pepper_noise(img_array)
    else:
        noisy_array = img_array # Fallback

    # 3. Convert back to PIL Image for the Gradio GUI
    return Image.fromarray(noisy_array)