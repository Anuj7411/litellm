from typing import Final

import pytest

from litellm.cost.image.calculator import (
    ImageGenerationCostCalculator,
    ImageGenerationCostRequest,
    ProviderImageGenerationCostCalculator,
)
from litellm.types.utils import (
    ImageObject,
    ImageResponse,
    ImageUsage,
    ImageUsageInputTokensDetails,
)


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


def _gpt_image_request(*, data_residency: str | None) -> ImageGenerationCostRequest:
    usage: Final = ImageUsage(
        input_tokens=100,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=100, image_tokens=0, cached_tokens=0),
        output_tokens=200,
        total_tokens=300,
    )
    return ImageGenerationCostRequest(
        model="gpt-image-regression-test",
        custom_llm_provider="openai",
        completion_response=ImageResponse(
            data=[ImageObject(url="https://example.com/image")],
            usage=usage,
        ),
        model_info={
            "input_cost_per_token": 5e-06,
            "output_cost_per_image_token": 3e-05,
            "regional_processing_uplift_multiplier_eu": 1.1,
        },
        data_residency=data_residency,
    )


def test_image_calculator_applies_data_residency_uplift_to_token_based_pricing() -> None:
    """A deployment's ``data_residency`` must reach the token-based image cost path the same way it

    reaches chat/completions, so a regional (e.g. EU) uplift bills image generation too. Regression
    test for https://github.com/BerriAI/litellm/issues/46407: ``data_residency`` was dropped
    somewhere between ``image_cost`` and ``generic_cost_per_token``, so the uplift never applied.
    """
    calculator: Final[ImageGenerationCostCalculator] = ProviderImageGenerationCostCalculator()

    global_cost: Final = calculator.calculate(_gpt_image_request(data_residency=None)).total_cost
    eu_cost: Final = calculator.calculate(_gpt_image_request(data_residency="eu")).total_cost

    expected_global_cost: Final = 100 * 5e-06 + 200 * 3e-05
    assert global_cost == pytest.approx(expected_global_cost)
    assert eu_cost == pytest.approx(expected_global_cost * 1.1)
