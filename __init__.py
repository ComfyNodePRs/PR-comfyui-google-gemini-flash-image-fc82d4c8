from __future__ import annotations

try:
    from .nodes.gemini_flash_image_node import GeminiFlashImage
except ImportError:
    from nodes.gemini_flash_image_node import GeminiFlashImage

NODE_CLASS_MAPPINGS = {
    "GeminiFlashImage": GeminiFlashImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiFlashImage": "Gemini Flash Image",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
