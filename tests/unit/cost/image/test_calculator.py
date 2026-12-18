from typing import Final

import pytest

from litellm.cost.image.calculator import (
    ImageGenerationCostCalculator,
    ImageGenerationCostRequest,
    ProviderImageGenerationCostCalculator,
)
from litellm.types.utils import ImageObject, ImageResponse, ImageUsage, ImageUsageInputTokensDetails


@pytest.mark.parametrize("image_count", [1, 3])
def test_image_calculator_uses_deployment_prices_for_every_generated_image(image_count: int) -> None:
    calculator: Final[ImageGenerationCostCalculator] = ProviderImageGenerationCostCalculator()
    request: Final = ImageGenerationCostRequest(
        model="test-image",
        custom_llm_provider="openai",
        completion_response=ImageResponse(data=[ImageObject(url="https://example.com/image")] * image_count),
        model_info={"output_cost_per_image": 0.04},
        n=image_count,
        include_breakdown=True,
    )

    cost: Final = calculator.calculate(request)

    assert (cost.total_cost, cost.input_cost, cost.output_cost, cost.tool_cost, cost.token_breakdown) == (
        pytest.approx(image_count * 0.04),
        0.0,
        pytest.approx(image_count * 0.04),
        None,
        None,
    )


def test_image_calculator_applies_data_residency_uplift_for_token_priced_models() -> None:
    """Regression test for https://github.com/BerriAI/litellm/issues/46407: a gpt-image deployment
    served from an OpenAI regional host (data_residency="eu"/"us"/"fedramp") must bill the configured
    regional-processing uplift the same way chat/responses calls already do. Before this fix,
    ImageGenerationCostRequest had no way to carry data_residency at all, so the uplift was silently
    dropped for every image generation call."""
    model_info: Final = {
        "input_cost_per_image_token": 5e-06,
        "output_cost_per_image_token": 4e-05,
        "regional_processing_uplift_multiplier_eu": 1.1,
    }
    usage: Final = ImageUsage(
        input_tokens=100,
        output_tokens=1000,
        total_tokens=1100,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=100, image_tokens=0),
    )
    completion_response: Final = ImageResponse(usage=usage)
    calculator: Final[ImageGenerationCostCalculator] = ProviderImageGenerationCostCalculator()

    global_cost: Final = calculator.calculate(
        ImageGenerationCostRequest(
            model="gpt-image-2.5-flare",
            custom_llm_provider="openai",
            completion_response=completion_response,
            model_info=model_info,
        )
    ).total_cost
    eu_cost: Final = calculator.calculate(
        ImageGenerationCostRequest(
            model="gpt-image-2.5-flare",
            custom_llm_provider="openai",
            completion_response=completion_response,
            model_info=model_info,
            data_residency="eu",
        )
    ).total_cost

    assert global_cost == pytest.approx(100 * 5e-06 + 1000 * 4e-05)
    assert eu_cost == pytest.approx(global_cost * 1.1)
