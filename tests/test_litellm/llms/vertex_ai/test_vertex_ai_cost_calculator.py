"""
Unit tests for litellm/llms/vertex_ai/cost_calculator.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("../../../.."))

import litellm
from litellm.llms.vertex_ai.cost_calculator import cost_per_character
from litellm.types.utils import Usage

TEST_MODEL_KEY = "vertex_ai/litellm-test-char-pricing-model"


@pytest.fixture
def register_char_pricing_model():
    """
    Registers a synthetic vertex_ai model with character-based pricing,
    including the `_above_128k_tokens` tiers, for the duration of the test.
    """
    litellm.model_cost[TEST_MODEL_KEY] = {
        "litellm_provider": "vertex_ai",
        "mode": "chat",
        "input_cost_per_character": 0.000001,
        "input_cost_per_character_above_128k_tokens": 0.000002,
        "output_cost_per_character": 0.000003,
        "output_cost_per_character_above_128k_tokens": 0.000004,
    }
    yield
    litellm.model_cost.pop(TEST_MODEL_KEY, None)


def test_cost_per_character_above_128k_uses_characters_not_tokens(
    register_char_pricing_model,
):
    """
    Regression test for the vertex_ai/gemini character-pricing cost calculator.

    When the completion is large enough to cross the 128k-token-equivalent
    threshold, the cost must be `completion_characters * output_cost_per_character_above_128k_tokens`,
    matching how the >128k prompt-side cost is computed just above it in the
    same function. The completion-side branch was instead multiplying by
    `usage.completion_tokens` (a token count) against a per-CHARACTER rate,
    silently under/over-billing whenever completion_tokens != completion_characters.
    """
    # completion_tokens is deliberately very different from completion_characters
    # so that multiplying by the wrong quantity produces a clearly wrong result.
    usage = Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20)
    completion_characters = 50_000  # 50_000 * 4 = 200_000 tokens > 128_000 threshold

    _, completion_cost = cost_per_character(
        model="litellm-test-char-pricing-model",
        custom_llm_provider="vertex_ai",
        usage=usage,
        prompt_characters=100,
        completion_characters=completion_characters,
    )

    model_info = litellm.get_model_info(
        model="litellm-test-char-pricing-model", custom_llm_provider="vertex_ai"
    )
    expected_completion_cost = (
        completion_characters
        * model_info["output_cost_per_character_above_128k_tokens"]
    )

    assert completion_cost == pytest.approx(expected_completion_cost)
