from __future__ import annotations

import os
from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image

from utils import get_api_key, pil_to_tensor, tensor_to_pil, tensor_to_png_bytes


# ---------------------------------------------------------------------------
# get_api_key
# ---------------------------------------------------------------------------

class TestGetApiKey:
    def test_google_api_key(self) -> None:
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "gkey"}, clear=False):
            # Remove GEMINI_API_KEY if present
            env = os.environ.copy()
            env.pop("GEMINI_API_KEY", None)
            with mock.patch.dict(os.environ, env, clear=True):
                os.environ["GOOGLE_API_KEY"] = "gkey"
                assert get_api_key() == "gkey"

    def test_gemini_api_key_fallback(self) -> None:
        env = {"GEMINI_API_KEY": "gemkey"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert get_api_key() == "gemkey"

    def test_google_takes_priority(self) -> None:
        env = {"GOOGLE_API_KEY": "gkey", "GEMINI_API_KEY": "gemkey"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert get_api_key() == "gkey"

    def test_missing_raises(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with pytest.raises(RuntimeError, match="API key not found"):
                get_api_key()


# ---------------------------------------------------------------------------
# tensor <-> PIL conversions
# ---------------------------------------------------------------------------

class TestTensorToPil:
    def test_basic_conversion(self) -> None:
        tensor = torch.full((1, 64, 64, 3), 0.5, dtype=torch.float32)
        img = tensor_to_pil(tensor)
        assert isinstance(img, Image.Image)
        assert img.size == (64, 64)
        # Pixel values should be ~127-128
        pixel = img.getpixel((0, 0))
        for ch in pixel:
            assert 126 <= ch <= 128

    def test_uses_first_batch(self) -> None:
        tensor = torch.zeros((2, 32, 32, 3), dtype=torch.float32)
        tensor[0] = 0.5
        tensor[1] = 1.0
        img = tensor_to_pil(tensor)
        pixel = img.getpixel((0, 0))
        for ch in pixel:
            assert 126 <= ch <= 128


class TestPilToTensor:
    def test_basic_conversion(self) -> None:
        img = Image.new("RGB", (64, 64), (128, 128, 128))
        tensor = pil_to_tensor(img)
        assert tensor.shape == (1, 64, 64, 3)
        assert tensor.dtype == torch.float32
        assert torch.allclose(tensor, torch.tensor(128.0 / 255.0), atol=0.01)

    def test_rgba_to_rgb(self) -> None:
        img = Image.new("RGBA", (32, 32), (128, 128, 128, 255))
        tensor = pil_to_tensor(img)
        assert tensor.shape == (1, 32, 32, 3)


class TestRoundtrip:
    def test_tensor_pil_tensor(self) -> None:
        original = torch.rand((1, 48, 48, 3), dtype=torch.float32)
        img = tensor_to_pil(original)
        recovered = pil_to_tensor(img)
        # Allow quantisation error: 1/255 ≈ 0.004
        assert torch.allclose(original, recovered, atol=0.005)


class TestTensorToPngBytes:
    def test_returns_bytes(self) -> None:
        tensor = torch.rand((1, 16, 16, 3), dtype=torch.float32)
        data = tensor_to_png_bytes(tensor)
        assert isinstance(data, bytes)
        assert len(data) > 0

    def test_png_signature(self) -> None:
        tensor = torch.rand((1, 16, 16, 3), dtype=torch.float32)
        data = tensor_to_png_bytes(tensor)
        # PNG magic bytes
        assert data[:4] == b"\x89PNG"
