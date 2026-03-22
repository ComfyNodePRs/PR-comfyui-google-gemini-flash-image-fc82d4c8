from __future__ import annotations

import io
import logging
import os

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


def get_api_key() -> str:
    """Retrieve the Google API key from environment variables.

    Checks ``GOOGLE_API_KEY`` first, then falls back to ``GEMINI_API_KEY``.

    Returns:
        The API key string.

    Raises:
        RuntimeError: If neither environment variable is set.
    """
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "API key not found. Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable."
        )
    return key


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a ComfyUI image tensor to a PIL Image.

    Args:
        tensor: Image tensor of shape ``(B, H, W, C)`` with float32 values in
            ``[0, 1]``. Only the first batch element is used; remaining
            elements are silently ignored (a warning is logged).

    Returns:
        A PIL RGB Image.
    """
    if tensor.shape[0] > 1:
        logger.warning(
            "tensor_to_pil received batch size %d; only the first element is used.",
            tensor.shape[0],
        )
    arr = (tensor[0].cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a PIL Image to a ComfyUI image tensor.

    Args:
        image: A PIL Image (any mode -- will be converted to RGB).

    Returns:
        Tensor of shape ``(1, H, W, C)`` with float32 values in ``[0, 1]``.
    """
    arr = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None,]


def tensor_to_png_bytes(tensor: torch.Tensor) -> bytes:
    """Convert a ComfyUI image tensor to PNG-encoded bytes.

    Args:
        tensor: Image tensor of shape ``(B, H, W, C)``.

    Returns:
        PNG-encoded bytes of the first batch element.
    """
    pil_image = tensor_to_pil(tensor)
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()
