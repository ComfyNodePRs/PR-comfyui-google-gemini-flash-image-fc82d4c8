from __future__ import annotations

import hashlib
import logging

import torch
from google.genai import types

try:
    from ..api.gemini_flash_image_api import GeminiFlashImageAPI
    from ..constants import (
        ASPECT_RATIOS,
        IMAGE_SIZES,
        MAX_OUTPUT_TOKENS_DEFAULT,
        MAX_SEED,
        MODELS,
        OUTPUT_FORMATS,
        SAFETY_CATEGORIES,
        THINKING_LEVELS,
        THRESHOLD_OPTIONS,
    )
    from ..utils import get_api_key, pil_to_tensor, tensor_to_png_bytes
except ImportError:
    from api.gemini_flash_image_api import GeminiFlashImageAPI
    from constants import (
        ASPECT_RATIOS,
        IMAGE_SIZES,
        MAX_OUTPUT_TOKENS_DEFAULT,
        MAX_SEED,
        MODELS,
        OUTPUT_FORMATS,
        SAFETY_CATEGORIES,
        THINKING_LEVELS,
        THRESHOLD_OPTIONS,
    )
    from utils import get_api_key, pil_to_tensor, tensor_to_png_bytes

logger = logging.getLogger(__name__)


class GeminiFlashImage:
    """ComfyUI node for Gemini Flash Image generation and editing.

    When optional image inputs are connected the node operates in *editing*
    mode; otherwise it generates an image from the text prompt alone.  The
    node may return multiple images in a single batch if the model produces
    more than one result.
    """

    CATEGORY = "Google AI/Gemini Flash Image"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "text")
    OUTPUT_TOOLTIPS = (
        "Generated or edited image(s) as a tensor batch.",
        "Text response from the model (e.g. thinking, descriptions). Empty if IMAGE_ONLY mode.",
    )
    OUTPUT_NODE = False
    DESCRIPTION = (
        "Generate or edit images using Google Gemini Flash Image models. "
        "Connect input images for editing mode, or use a text prompt alone for generation."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": (MODELS, {
                    "default": MODELS[1],
                    "tooltip": "Gemini model to use. gemini-3.1-flash-image-preview (Nano Banana 2) is the newest with pro-level quality at Flash speed.",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Text prompt describing what to generate or how to edit the input image(s).",
                }),
                "output_format": (OUTPUT_FORMATS, {
                    "default": OUTPUT_FORMATS[0],
                    "tooltip": "Output image format. The returned image will be re-encoded to this format.",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {
                    "default": "Auto",
                    "tooltip": "Output aspect ratio. 'Auto' lets the model decide (matches input image ratio, or defaults to 1:1).",
                }),
                "image_size": (IMAGE_SIZES, {
                    "default": IMAGE_SIZES[0],
                    "tooltip": "Output resolution. '512' is only supported by gemini-3.1-flash-image-preview.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.85,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.01,
                    "tooltip": "Controls randomness. Lower values produce more deterministic results, higher values more creative.",
                }),
                "thinking_level": (THINKING_LEVELS, {
                    "default": THINKING_LEVELS[0],
                    "tooltip": "How much reasoning the model performs before generating. Higher levels may produce better results but take longer.",
                }),
                "response_modalities": (
                    ["TEXT_AND_IMAGE", "IMAGE_ONLY"],
                    {
                        "default": "TEXT_AND_IMAGE",
                        "tooltip": "TEXT_AND_IMAGE returns both image and text (e.g. descriptions). IMAGE_ONLY returns only the image.",
                    },
                ),
            },
            "optional": {
                "seed": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": MAX_SEED,
                    "tooltip": "Random seed for reproducible generation. -1 means random (no seed).",
                }),
                "top_p": ("FLOAT", {
                    "default": 0.95,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Nucleus sampling: only tokens with cumulative probability up to this value are considered.",
                }),
                "top_k": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 100,
                    "tooltip": "Top-k sampling: number of highest-probability tokens to consider at each step. -1 means use server default.",
                }),
                "max_output_tokens": ("INT", {
                    "default": 65536,
                    "min": 1,
                    "max": 65536,
                    "tooltip": "Maximum number of tokens the model can output.",
                }),
                "system_instruction": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "System-level instruction to steer model behavior (e.g. style, constraints).",
                }),
                "google_search": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Enable Google Search grounding for real-time information in generation.",
                }),
                "image_search": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable Image Search (includes web search). Supported by gemini-3.1-flash-image-preview.",
                }),
                "image1": ("IMAGE", {
                    "tooltip": "Optional input image for editing mode. Connect to enable image editing.",
                }),
                "image2": ("IMAGE", {
                    "tooltip": "Optional second reference image for editing.",
                }),
                "image3": ("IMAGE", {
                    "tooltip": "Optional third reference image for editing.",
                }),
                "harassment_threshold": (THRESHOLD_OPTIONS, {
                    "default": "BLOCK_MEDIUM_AND_ABOVE",
                    "tooltip": "Safety filter threshold for harassment content.",
                }),
                "hate_speech_threshold": (THRESHOLD_OPTIONS, {
                    "default": "BLOCK_MEDIUM_AND_ABOVE",
                    "tooltip": "Safety filter threshold for hate speech content.",
                }),
                "sexually_explicit_threshold": (THRESHOLD_OPTIONS, {
                    "default": "BLOCK_MEDIUM_AND_ABOVE",
                    "tooltip": "Safety filter threshold for sexually explicit content.",
                }),
                "dangerous_content_threshold": (THRESHOLD_OPTIONS, {
                    "default": "BLOCK_MEDIUM_AND_ABOVE",
                    "tooltip": "Safety filter threshold for dangerous content.",
                }),
            },
        }

    def generate(
        self,
        model: str,
        prompt: str,
        output_format: str,
        aspect_ratio: str,
        image_size: str,
        temperature: float,
        thinking_level: str,
        response_modalities: str,
        seed: int = -1,
        top_p: float = 0.95,
        top_k: int = -1,
        max_output_tokens: int = 65536,
        system_instruction: str = "",
        google_search: bool = True,
        image_search: bool = False,
        image1: torch.Tensor | None = None,
        image2: torch.Tensor | None = None,
        image3: torch.Tensor | None = None,
        harassment_threshold: str = "BLOCK_MEDIUM_AND_ABOVE",
        hate_speech_threshold: str = "BLOCK_MEDIUM_AND_ABOVE",
        sexually_explicit_threshold: str = "BLOCK_MEDIUM_AND_ABOVE",
        dangerous_content_threshold: str = "BLOCK_MEDIUM_AND_ABOVE",
    ) -> tuple:
        # 1. API key -----------------------------------------------------------
        api_key = get_api_key()

        # 2. Input validation --------------------------------------------------
        if not prompt.strip() and not any(
            img is not None for img in (image1, image2, image3)
        ):
            raise RuntimeError(
                "Empty prompt with no input images. "
                "Provide a text prompt or connect at least one input image."
            )

        # 3. Client caching ----------------------------------------------------
        api_key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        if (
            not hasattr(self, "_api")
            or self._api is None
            or getattr(self, "_api_key_hash", None) != api_key_hash
        ):
            self._api = GeminiFlashImageAPI(api_key)
            self._api_key_hash = api_key_hash

        # 4. Input images ------------------------------------------------------
        input_images: list[bytes] = []
        for img_tensor in (image1, image2, image3):
            if img_tensor is not None:
                input_images.append(tensor_to_png_bytes(img_tensor))

        # 5. Seed / top_k ------------------------------------------------------
        actual_seed: int | None = None if seed == -1 else seed
        actual_top_k: int | None = None if top_k == -1 else top_k

        # 6. Response modalities -----------------------------------------------
        if response_modalities == "IMAGE_ONLY":
            modalities = ["IMAGE"]
        else:
            modalities = ["TEXT", "IMAGE"]

        # 7. System instruction ------------------------------------------------
        sys_instr: str | None = system_instruction if system_instruction else None

        # 8. Safety settings ---------------------------------------------------
        threshold_map = {
            "HARM_CATEGORY_HATE_SPEECH": hate_speech_threshold,
            "HARM_CATEGORY_DANGEROUS_CONTENT": dangerous_content_threshold,
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": sexually_explicit_threshold,
            "HARM_CATEGORY_HARASSMENT": harassment_threshold,
        }
        safety_settings = [
            types.SafetySetting(category=cat, threshold=threshold_map[cat])
            for cat in SAFETY_CATEGORIES
        ]

        # 9. Tools -------------------------------------------------------------
        # NOTE: The Gemini API requires web_search to be present in SearchTypes
        # when using image_search. Therefore, enabling image_search always
        # includes web_search as well. This is an API-level constraint.
        tools: list | None = None
        if google_search or image_search:
            if image_search:
                tools = [
                    types.Tool(
                        google_search=types.GoogleSearch(
                            search_types=types.SearchTypes(
                                web_search=types.WebSearch(),
                                image_search=types.ImageSearch(),
                            )
                        )
                    )
                ]
            else:
                tools = [types.Tool(google_search=types.GoogleSearch())]

        # 10. API call ---------------------------------------------------------
        result = self._api.generate_image(
            model=model,
            prompt=prompt,
            output_format=output_format,
            aspect_ratio=aspect_ratio,
            image_size=image_size,
            temperature=temperature,
            top_p=top_p,
            top_k=actual_top_k,
            max_output_tokens=max_output_tokens,
            seed=actual_seed,
            thinking_level=thinking_level,
            response_modalities=modalities,
            system_instruction=sys_instr,
            tools=tools,
            safety_settings=safety_settings,
            input_images=input_images,
        )

        # 11. Convert results --------------------------------------------------
        output_tensors = [pil_to_tensor(img) for img in result.images]
        if len(output_tensors) > 1:
            first_shape = output_tensors[0].shape[1:3]  # (H, W)
            for i, t in enumerate(output_tensors[1:], start=1):
                if t.shape[1:3] != first_shape:
                    raise RuntimeError(
                        f"API returned images with different resolutions: "
                        f"image 0 is {first_shape[0]}x{first_shape[1]}, "
                        f"image {i} is {t.shape[1]}x{t.shape[2]}. "
                        f"Cannot batch images of different sizes."
                    )
        batched_tensor = torch.cat(output_tensors, dim=0)

        return (batched_tensor, result.text)
