from __future__ import annotations

import logging
from dataclasses import dataclass, field
from io import BytesIO

from google import genai
from google.genai import types
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class GenerateResult:
    """Result returned by :meth:`GeminiFlashImageAPI.generate_image`."""

    images: list[Image.Image] = field(default_factory=list)
    text: str = ""


class GeminiFlashImageAPI:
    """Wrapper around the Google GenAI client for Gemini Flash Image models."""

    def __init__(self, api_key: str) -> None:
        """Initialise the GenAI client.

        Args:
            api_key: A valid Google API key.

        Raises:
            RuntimeError: If client initialisation fails.
        """
        try:
            self.client = genai.Client(api_key=api_key)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Gemini client: {e}") from e

    def generate_image(
        self,
        model: str,
        prompt: str,
        *,
        output_format: str,
        aspect_ratio: str,
        image_size: str,
        temperature: float,
        top_p: float,
        top_k: int | None,
        max_output_tokens: int,
        seed: int | None,
        thinking_level: str,
        response_modalities: list[str],
        system_instruction: str | None,
        tools: list | None,
        safety_settings: list[types.SafetySetting],
        input_images: list[bytes],
    ) -> GenerateResult:
        """Call the Gemini Flash Image API and return parsed results.

        Args:
            model: Model identifier (e.g. ``"gemini-2.5-flash-image"``).
            prompt: Text prompt.
            output_format: Desired output format (``"PNG"`` or ``"JPEG"``).
                Used only for post-processing the returned image.
            aspect_ratio: Aspect ratio string (e.g. ``"16:9"``).
            image_size: Image size (``"1K"``, ``"2K"``, ``"4K"``, ``"512"``).
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            top_k: Top-k sampling parameter.
            max_output_tokens: Maximum output tokens.
            seed: Random seed. ``None`` means no seed.
            thinking_level: One of ``MINIMAL``, ``LOW``, ``MEDIUM``, ``HIGH``.
            response_modalities: e.g. ``["TEXT", "IMAGE"]`` or ``["IMAGE"]``.
            system_instruction: Optional system instruction (``None`` to omit).
            tools: Optional list of ``types.Tool`` objects.
            safety_settings: Safety settings for content filtering.
            input_images: List of PNG-encoded image bytes for editing mode.

        Returns:
            A :class:`GenerateResult` containing generated images and text.

        Raises:
            RuntimeError: On API errors or when no image is returned.
        """
        # Build config ---------------------------------------------------------
        actual_aspect_ratio = None if aspect_ratio == "Auto" else aspect_ratio

        # NOTE: person_generation is Vertex AI only; the Gemini Developer API
        # raises ValueError if it is included in ImageConfig.
        config = types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            max_output_tokens=max_output_tokens,
            response_modalities=response_modalities,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
            image_config=types.ImageConfig(
                aspect_ratio=actual_aspect_ratio,
                image_size=image_size,
            ),
            system_instruction=system_instruction,
            tools=tools,
            safety_settings=safety_settings,
        )

        # Build contents -------------------------------------------------------
        contents: list[types.Part] = [types.Part.from_text(text=prompt)]
        for idx, img_bytes in enumerate(input_images):
            contents.append(
                types.Part.from_bytes(data=img_bytes, mime_type="image/png")
            )
            logger.debug("Appended input image %d to contents.", idx + 1)

        logger.info(
            "Calling Gemini API: model=%s, images=%d", model, len(input_images)
        )
        logger.debug(
            "Parameters: temperature=%.2f, top_p=%.2f, top_k=%d, seed=%s, "
            "aspect_ratio=%s, image_size=%s, thinking_level=%s, "
            "response_modalities=%s",
            temperature,
            top_p,
            top_k,
            seed,
            aspect_ratio,
            image_size,
            thinking_level,
            response_modalities,
        )

        # Call API -------------------------------------------------------------
        try:
            response = self.client.models.generate_content(
                model=model, contents=contents, config=config
            )
        except Exception as e:
            logger.error("Gemini API call failed: %s", e)
            raise RuntimeError(f"Gemini API error: {e}") from e

        # Parse response -------------------------------------------------------
        try:
            return self._parse_response(response)
        except RuntimeError:
            raise
        except Exception as e:
            logger.error("Failed to parse API response: %s", e)
            raise RuntimeError(f"Failed to parse API response: {e}") from e

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        response: object,
    ) -> GenerateResult:
        """Extract images and text from the API response.

        Raises:
            RuntimeError: When the response contains no image.
        """
        images: list[Image.Image] = []
        text_parts: list[str] = []

        candidates = getattr(response, "candidates", None)
        if not candidates:
            self._raise_no_image_error(response)

        candidate = candidates[0]
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) if content else None

        if parts:
            for part in parts:
                if getattr(part, "inline_data", None) is not None:
                    pil_img = Image.open(BytesIO(part.inline_data.data))
                    pil_img = pil_img.convert("RGB")
                    images.append(pil_img)
                elif getattr(part, "text", None) is not None:
                    text_parts.append(part.text)

        if not images:
            self._raise_no_image_error(response)

        return GenerateResult(images=images, text="\n".join(text_parts))

    @staticmethod
    def _raise_no_image_error(response: object) -> None:
        """Build an informative error from the API response and raise."""
        # Try to extract blocking information
        candidates = getattr(response, "candidates", None)
        if candidates:
            candidate = candidates[0]
            finish_reason = getattr(candidate, "finish_reason", None)
            safety_ratings = getattr(candidate, "safety_ratings", None)
            if finish_reason and str(finish_reason) != "STOP":
                details = f"finish_reason={finish_reason}"
                if safety_ratings:
                    ratings_str = ", ".join(
                        f"{getattr(r, 'category', '?')} ({getattr(r, 'probability', '?')})"
                        for r in safety_ratings
                    )
                    details += f", safety_ratings=[{ratings_str}]"
                raise RuntimeError(
                    f"Image generation blocked: {details}"
                )

        prompt_feedback = getattr(response, "prompt_feedback", None)
        if prompt_feedback:
            block_reason = getattr(prompt_feedback, "block_reason", None)
            if block_reason:
                raise RuntimeError(
                    f"Image generation blocked by prompt filter: {block_reason}"
                )

        raise RuntimeError(
            "No image was generated. Check your prompt and parameters."
        )
