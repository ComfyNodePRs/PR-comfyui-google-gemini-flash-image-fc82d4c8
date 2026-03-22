from __future__ import annotations

import io
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from api.gemini_flash_image_api import GeminiFlashImageAPI, GenerateResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    """Create a minimal PNG image in memory."""
    img = Image.new("RGB", (width, height), (255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_image_part(png_bytes: bytes | None = None) -> SimpleNamespace:
    if png_bytes is None:
        png_bytes = _make_png_bytes()
    return SimpleNamespace(
        inline_data=SimpleNamespace(data=png_bytes),
        text=None,
    )


def _make_text_part(text: str) -> SimpleNamespace:
    return SimpleNamespace(inline_data=None, text=text)


def _make_response(parts: list, finish_reason: str = "STOP") -> SimpleNamespace:
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=parts),
                finish_reason=finish_reason,
                safety_ratings=None,
            )
        ],
        prompt_feedback=None,
    )


def _default_kwargs(**overrides) -> dict:
    defaults = dict(
        model="gemini-2.5-flash-image",
        prompt="a cat",
        output_format="PNG",
        aspect_ratio="1:1",
        image_size="1K",
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        max_output_tokens=8192,
        seed=None,
        thinking_level="MINIMAL",
        response_modalities=["TEXT", "IMAGE"],
        system_instruction=None,
        tools=None,
        safety_settings=[],
        input_images=[],
    )
    defaults.update(overrides)
    return defaults


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGenerateTextToImage:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_returns_images(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_image_part()]
        )

        api = GeminiFlashImageAPI(api_key="test-key")
        result = api.generate_image(**_default_kwargs())

        assert isinstance(result, GenerateResult)
        assert len(result.images) == 1
        assert isinstance(result.images[0], Image.Image)
        assert result.text == ""


class TestGenerateWithTextResponse:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_text_and_image(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_text_part("Here is the image"), _make_image_part()]
        )

        api = GeminiFlashImageAPI(api_key="test-key")
        result = api.generate_image(**_default_kwargs())

        assert len(result.images) == 1
        assert "Here is the image" in result.text


class TestGenerateNoImageInResponse:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_raises_runtime_error(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_text_part("Sorry, I cannot generate that.")]
        )

        api = GeminiFlashImageAPI(api_key="test-key")
        with pytest.raises(RuntimeError, match="No image was generated"):
            api.generate_image(**_default_kwargs())


class TestGenerateApiError:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_wraps_exception(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.side_effect = Exception("quota exceeded")

        api = GeminiFlashImageAPI(api_key="test-key")
        with pytest.raises(RuntimeError, match="Gemini API error"):
            api.generate_image(**_default_kwargs())


class TestConfigConstruction:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_parameters_passed_correctly(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_image_part()]
        )

        api = GeminiFlashImageAPI(api_key="test-key")
        api.generate_image(**_default_kwargs(temperature=0.5, aspect_ratio="16:9"))

        call_kwargs = mock_client.models.generate_content.call_args
        config = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        assert config.temperature == 0.5
        assert config.image_config.aspect_ratio == "16:9"
        assert config.thinking_config.thinking_level == "MINIMAL"


class TestToolsGoogleSearch:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_google_search_tool(self, mock_genai: mock.MagicMock) -> None:
        from google.genai import types

        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_image_part()]
        )

        tools = [types.Tool(google_search=types.GoogleSearch())]
        api = GeminiFlashImageAPI(api_key="test-key")
        api.generate_image(**_default_kwargs(tools=tools))

        call_kwargs = mock_client.models.generate_content.call_args
        config = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        assert config.tools is not None
        assert len(config.tools) == 1


class TestToolsImageSearch:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_image_search_tool(self, mock_genai: mock.MagicMock) -> None:
        from google.genai import types

        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_image_part()]
        )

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
        api = GeminiFlashImageAPI(api_key="test-key")
        api.generate_image(**_default_kwargs(tools=tools))

        call_kwargs = mock_client.models.generate_content.call_args
        config = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        assert config.tools is not None


class TestSeedHandling:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_seed_none(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_image_part()]
        )

        api = GeminiFlashImageAPI(api_key="test-key")
        api.generate_image(**_default_kwargs(seed=None))

        call_kwargs = mock_client.models.generate_content.call_args
        config = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        assert config.seed is None

    @mock.patch("api.gemini_flash_image_api.genai")
    def test_seed_zero_is_valid(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_image_part()]
        )

        api = GeminiFlashImageAPI(api_key="test-key")
        api.generate_image(**_default_kwargs(seed=0))

        call_kwargs = mock_client.models.generate_content.call_args
        config = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        assert config.seed == 0


class TestSystemInstructionEmpty:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_none_passed_through(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.return_value = _make_response(
            [_make_image_part()]
        )

        api = GeminiFlashImageAPI(api_key="test-key")
        api.generate_image(**_default_kwargs(system_instruction=None))

        call_kwargs = mock_client.models.generate_content.call_args
        config = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        assert config.system_instruction is None


class TestBlockedResponse:
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_safety_block_error_message(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client

        response = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[_make_text_part("blocked")]),
                    finish_reason="SAFETY",
                    safety_ratings=[
                        SimpleNamespace(
                            category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                            probability="HIGH",
                        )
                    ],
                )
            ],
            prompt_feedback=None,
        )
        mock_client.models.generate_content.return_value = response

        api = GeminiFlashImageAPI(api_key="test-key")
        with pytest.raises(RuntimeError, match="Image generation blocked"):
            api.generate_image(**_default_kwargs())
