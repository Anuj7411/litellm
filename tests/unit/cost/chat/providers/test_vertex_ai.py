import pytest

from litellm.cost.chat.providers.vertex_ai import cost_per_character
from litellm.types.utils import ModelInfo, Usage


def test_cost_per_character_above_128k_bills_output_by_characters_not_tokens():
    """The below-128k output branch and the input branches already price by character
    count; the above-128k output branch must do the same instead of pricing by the
    (much smaller) token count, or character-priced Vertex completions over the
    threshold are undercharged."""
    model_info: ModelInfo = {
        "key": "vertex_ai/gemini-1.5-pro-001",
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "litellm_provider": "vertex_ai",
        "mode": "chat",
        "supported_openai_params": None,
        "input_cost_per_character": 5e-07,
        "output_cost_per_character": 5e-07,
        "input_cost_per_character_above_128k_tokens": 1e-06,
        "output_cost_per_character_above_128k_tokens": 4e-06,
    }
    usage = Usage(prompt_tokens=25, completion_tokens=10_000, total_tokens=10_025)

    prompt_cost, completion_cost = cost_per_character(
        model="gemini-1.5-pro-001",
        custom_llm_provider="vertex_ai",
        usage=usage,
        prompt_characters=100,
        completion_characters=40_000,
        row=model_info,
    )

    assert prompt_cost == pytest.approx(100 * 5e-07)
    assert completion_cost == pytest.approx(40_000 * 4e-06)
