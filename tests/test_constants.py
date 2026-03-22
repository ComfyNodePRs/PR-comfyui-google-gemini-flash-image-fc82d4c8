from __future__ import annotations

from constants import (
    ASPECT_RATIOS,
    IMAGE_SIZES,
    MAX_OUTPUT_TOKENS_DEFAULT,
    MAX_SEED,
    MODELS,
    OUTPUT_FORMATS,
    PERSON_GENERATION_OPTIONS,
    SAFETY_CATEGORIES,
    THINKING_LEVELS,
    THRESHOLD_OPTIONS,
)


class TestModels:
    def test_not_empty(self) -> None:
        assert len(MODELS) > 0

    def test_contains_expected_models(self) -> None:
        assert "gemini-2.5-flash-image" in MODELS
        assert "gemini-3.1-flash-image-preview" in MODELS


class TestAspectRatios:
    def test_not_empty(self) -> None:
        assert len(ASPECT_RATIOS) > 0

    def test_contains_expected(self) -> None:
        expected = ["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"]
        for ratio in expected:
            assert ratio in ASPECT_RATIOS


class TestImageSizes:
    def test_not_empty(self) -> None:
        assert len(IMAGE_SIZES) > 0

    def test_contains_expected(self) -> None:
        for size in ["1K", "2K", "4K", "512"]:
            assert size in IMAGE_SIZES


class TestThinkingLevels:
    def test_not_empty(self) -> None:
        assert len(THINKING_LEVELS) > 0

    def test_contains_expected(self) -> None:
        for level in ["MINIMAL", "LOW", "MEDIUM", "HIGH"]:
            assert level in THINKING_LEVELS


class TestPersonGenerationOptions:
    def test_not_empty(self) -> None:
        assert len(PERSON_GENERATION_OPTIONS) > 0


class TestOutputFormats:
    def test_not_empty(self) -> None:
        assert len(OUTPUT_FORMATS) > 0

    def test_contains_png_jpeg(self) -> None:
        assert "PNG" in OUTPUT_FORMATS
        assert "JPEG" in OUTPUT_FORMATS


class TestThresholdOptions:
    def test_not_empty(self) -> None:
        assert len(THRESHOLD_OPTIONS) > 0

    def test_contains_all_four(self) -> None:
        expected = [
            "BLOCK_NONE",
            "BLOCK_ONLY_HIGH",
            "BLOCK_MEDIUM_AND_ABOVE",
            "BLOCK_LOW_AND_ABOVE",
        ]
        for opt in expected:
            assert opt in THRESHOLD_OPTIONS


class TestSafetyCategories:
    def test_not_empty(self) -> None:
        assert len(SAFETY_CATEGORIES) > 0

    def test_has_four_categories(self) -> None:
        assert len(SAFETY_CATEGORIES) == 4


class TestScalars:
    def test_max_output_tokens_default(self) -> None:
        assert MAX_OUTPUT_TOKENS_DEFAULT == 8192

    def test_max_seed(self) -> None:
        assert MAX_SEED == 0xFFFFFFFF
