from __future__ import annotations

import io
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from PIL import Image

from nodes.gemini_flash_image_node import GeminiFlashImage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_png_bytes(w: int = 64, h: int = 64) -> bytes:
    img = Image.new("RGB", (w, h), (200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _default_generate_kwargs(**overrides) -> dict:
    defaults = dict(
        model="gemini-2.5-flash-image",
        prompt="a dog",
        output_format="PNG",
        aspect_ratio="1:1",
        image_size="1K",
        temperature=1.0,
        thinking_level="MINIMAL",
        response_modalities="TEXT_AND_IMAGE",
    )
    defaults.update(overrides)
    return defaults


# ---------------------------------------------------------------------------
# ComfyUI protocol tests
# ---------------------------------------------------------------------------

class TestComfyUIProtocol:
    def test_has_input_types(self) -> None:
        assert hasattr(GeminiFlashImage, "INPUT_TYPES")
        assert callable(GeminiFlashImage.INPUT_TYPES)

    def test_has_function(self) -> None:
        assert hasattr(GeminiFlashImage, "FUNCTION")
        func_name = GeminiFlashImage.FUNCTION
        assert hasattr(GeminiFlashImage, func_name)

    def test_has_return_types(self) -> None:
        assert hasattr(GeminiFlashImage, "RETURN_TYPES")

    def test_has_category(self) -> None:
        assert hasattr(GeminiFlashImage, "CATEGORY")


class TestReturnTypes:
    def test_return_types(self) -> None:
        assert GeminiFlashImage.RETURN_TYPES == ("IMAGE", "STRING")

    def test_return_names(self) -> None:
        assert GeminiFlashImage.RETURN_NAMES == ("image", "text")


class TestInputTypesStructure:
    def test_required_keys(self) -> None:
        it = GeminiFlashImage.INPUT_TYPES()
        assert "required" in it
        required = it["required"]
        expected_keys = [
            "model", "prompt", "output_format", "aspect_ratio",
            "image_size", "temperature", "thinking_level",
            "response_modalities",
        ]
        for key in expected_keys:
            assert key in required, f"Missing required key: {key}"

    def test_optional_keys(self) -> None:
        it = GeminiFlashImage.INPUT_TYPES()
        assert "optional" in it
        optional = it["optional"]
        expected_keys = [
            "seed", "top_p", "top_k", "max_output_tokens",
            "system_instruction", "google_search", "image_search",
            "image1", "image2", "image3",
            "harassment_threshold", "hate_speech_threshold",
            "sexually_explicit_threshold", "dangerous_content_threshold",
        ]
        for key in expected_keys:
            assert key in optional, f"Missing optional key: {key}"


# ---------------------------------------------------------------------------
# generate() tests with mocked API
# ---------------------------------------------------------------------------

class TestGenerateTextToImage:
    @mock.patch("nodes.gemini_flash_image_node.get_api_key", return_value="fake-key")
    @mock.patch("nodes.gemini_flash_image_node.GeminiFlashImageAPI")
    def test_returns_tensor_and_text(
        self, MockAPI: mock.MagicMock, mock_get_key: mock.MagicMock
    ) -> None:
        from api.gemini_flash_image_api import GenerateResult

        pil_img = Image.new("RGB", (64, 64), (128, 128, 128))
        mock_api_instance = MockAPI.return_value
        mock_api_instance.generate_image.return_value = GenerateResult(
            images=[pil_img], text="hello"
        )

        node = GeminiFlashImage()
        result = node.generate(**_default_generate_kwargs())

        assert isinstance(result, tuple)
        assert len(result) == 2
        tensor, text = result
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (1, 64, 64, 3)
        assert tensor.dtype == torch.float32
        assert text == "hello"


class TestGenerateWithInputImages:
    @mock.patch("nodes.gemini_flash_image_node.get_api_key", return_value="fake-key")
    @mock.patch("nodes.gemini_flash_image_node.GeminiFlashImageAPI")
    def test_input_images_passed(
        self, MockAPI: mock.MagicMock, mock_get_key: mock.MagicMock
    ) -> None:
        from api.gemini_flash_image_api import GenerateResult

        pil_img = Image.new("RGB", (64, 64), (128, 128, 128))
        mock_api_instance = MockAPI.return_value
        mock_api_instance.generate_image.return_value = GenerateResult(
            images=[pil_img], text=""
        )

        node = GeminiFlashImage()
        img_tensor = torch.rand((1, 32, 32, 3), dtype=torch.float32)
        node.generate(**_default_generate_kwargs(image1=img_tensor))

        call_kwargs = mock_api_instance.generate_image.call_args.kwargs
        assert len(call_kwargs["input_images"]) == 1
        # Should be PNG bytes
        assert call_kwargs["input_images"][0][:4] == b"\x89PNG"


class TestGenerateImageOnlyMode:
    @mock.patch("nodes.gemini_flash_image_node.get_api_key", return_value="fake-key")
    @mock.patch("nodes.gemini_flash_image_node.GeminiFlashImageAPI")
    def test_image_only_modalities(
        self, MockAPI: mock.MagicMock, mock_get_key: mock.MagicMock
    ) -> None:
        from api.gemini_flash_image_api import GenerateResult

        pil_img = Image.new("RGB", (64, 64), (128, 128, 128))
        mock_api_instance = MockAPI.return_value
        mock_api_instance.generate_image.return_value = GenerateResult(
            images=[pil_img], text=""
        )

        node = GeminiFlashImage()
        node.generate(**_default_generate_kwargs(response_modalities="IMAGE_ONLY"))

        call_kwargs = mock_api_instance.generate_image.call_args.kwargs
        assert call_kwargs["response_modalities"] == ["IMAGE"]


class TestGenerateMultipleImagesBatch:
    @mock.patch("nodes.gemini_flash_image_node.get_api_key", return_value="fake-key")
    @mock.patch("nodes.gemini_flash_image_node.GeminiFlashImageAPI")
    def test_batch_dim(
        self, MockAPI: mock.MagicMock, mock_get_key: mock.MagicMock
    ) -> None:
        from api.gemini_flash_image_api import GenerateResult

        pil1 = Image.new("RGB", (64, 64), (128, 128, 128))
        pil2 = Image.new("RGB", (64, 64), (64, 64, 64))
        mock_api_instance = MockAPI.return_value
        mock_api_instance.generate_image.return_value = GenerateResult(
            images=[pil1, pil2], text=""
        )

        node = GeminiFlashImage()
        tensor, _ = node.generate(**_default_generate_kwargs())

        assert tensor.shape[0] == 2


# ---------------------------------------------------------------------------
# Integration test: node -> real API wrapper -> mock genai.Client
# ---------------------------------------------------------------------------

class TestNodeToApiIntegration:
    @mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "integration-key"}, clear=False)
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_full_chain(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client

        png_bytes = _make_png_bytes()
        img_part = SimpleNamespace(
            inline_data=SimpleNamespace(data=png_bytes), text=None
        )
        text_part = SimpleNamespace(inline_data=None, text="Generated!")
        mock_client.models.generate_content.return_value = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[text_part, img_part]),
                    finish_reason="STOP",
                    safety_ratings=None,
                )
            ],
            prompt_feedback=None,
        )

        node = GeminiFlashImage()
        tensor, text = node.generate(**_default_generate_kwargs())

        assert isinstance(tensor, torch.Tensor)
        assert tensor.ndim == 4
        assert tensor.shape[0] == 1
        assert tensor.shape[3] == 3
        assert text == "Generated!"


class TestFullParameterPassthrough:
    @mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "pass-key"}, clear=False)
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_params_reach_api(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client

        png_bytes = _make_png_bytes()
        img_part = SimpleNamespace(
            inline_data=SimpleNamespace(data=png_bytes), text=None
        )
        mock_client.models.generate_content.return_value = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[img_part]),
                    finish_reason="STOP",
                    safety_ratings=None,
                )
            ],
            prompt_feedback=None,
        )

        node = GeminiFlashImage()
        node.generate(
            **_default_generate_kwargs(
                temperature=0.7,
                seed=42,
                response_modalities="IMAGE_ONLY",
                system_instruction="Be creative",
            )
        )

        call_kwargs = mock_client.models.generate_content.call_args
        config = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        assert config.temperature == 0.7
        assert config.seed == 42
        assert config.response_modalities == ["IMAGE"]
        assert config.system_instruction == "Be creative"


class TestSafetySettingsPassthrough:
    @mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "safety-key"}, clear=False)
    @mock.patch("api.gemini_flash_image_api.genai")
    def test_safety_settings_reach_api(self, mock_genai: mock.MagicMock) -> None:
        mock_client = mock.MagicMock()
        mock_genai.Client.return_value = mock_client

        png_bytes = _make_png_bytes()
        img_part = SimpleNamespace(
            inline_data=SimpleNamespace(data=png_bytes), text=None
        )
        mock_client.models.generate_content.return_value = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[img_part]),
                    finish_reason="STOP",
                    safety_ratings=None,
                )
            ],
            prompt_feedback=None,
        )

        node = GeminiFlashImage()
        node.generate(
            **_default_generate_kwargs(
                harassment_threshold="BLOCK_NONE",
                hate_speech_threshold="BLOCK_LOW_AND_ABOVE",
                sexually_explicit_threshold="BLOCK_ONLY_HIGH",
                dangerous_content_threshold="BLOCK_MEDIUM_AND_ABOVE",
            )
        )

        call_kwargs = mock_client.models.generate_content.call_args
        config = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        safety_map = {s.category: s.threshold for s in config.safety_settings}
        assert safety_map["HARM_CATEGORY_HARASSMENT"] == "BLOCK_NONE"
        assert safety_map["HARM_CATEGORY_HATE_SPEECH"] == "BLOCK_LOW_AND_ABOVE"
        assert safety_map["HARM_CATEGORY_SEXUALLY_EXPLICIT"] == "BLOCK_ONLY_HIGH"
        assert safety_map["HARM_CATEGORY_DANGEROUS_CONTENT"] == "BLOCK_MEDIUM_AND_ABOVE"


class TestEmptyPromptValidation:
    def test_empty_prompt_no_images_raises(self) -> None:
        with mock.patch("nodes.gemini_flash_image_node.get_api_key", return_value="k"):
            node = GeminiFlashImage()
            with pytest.raises(RuntimeError, match="Empty prompt"):
                node.generate(**_default_generate_kwargs(prompt=""))

    def test_whitespace_prompt_no_images_raises(self) -> None:
        with mock.patch("nodes.gemini_flash_image_node.get_api_key", return_value="k"):
            node = GeminiFlashImage()
            with pytest.raises(RuntimeError, match="Empty prompt"):
                node.generate(**_default_generate_kwargs(prompt="   "))

    @mock.patch("nodes.gemini_flash_image_node.get_api_key", return_value="k")
    @mock.patch("nodes.gemini_flash_image_node.GeminiFlashImageAPI")
    def test_empty_prompt_with_image_ok(
        self, MockAPI: mock.MagicMock, mock_key: mock.MagicMock
    ) -> None:
        from api.gemini_flash_image_api import GenerateResult

        pil_img = Image.new("RGB", (64, 64), (128, 128, 128))
        mock_api_instance = MockAPI.return_value
        mock_api_instance.generate_image.return_value = GenerateResult(
            images=[pil_img], text=""
        )

        node = GeminiFlashImage()
        img_tensor = torch.rand((1, 32, 32, 3), dtype=torch.float32)
        # Should not raise - empty prompt with image is valid (editing mode)
        node.generate(**_default_generate_kwargs(prompt="", image1=img_tensor))
