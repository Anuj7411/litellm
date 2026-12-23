from openai.types.image import Image

from litellm.llms.bedrock.image_generation.amazon_stability1_transformation import (
    AmazonStabilityConfig,
)
from litellm.types.utils import ImageResponse


def _single_image_response() -> ImageResponse:
    response = ImageResponse()
    response.data = [Image(b64_json="fake")]
    return response


def test_cost_calculator_v0_default_size_uses_512():
    # stability.stable-diffusion-xl-v0 defaults to 512x512; the pricing map has no
    # 1024-x-1024 entry for it, so defaulting to 1024 must not be used here.
    cost = AmazonStabilityConfig.cost_calculator(
        model="stability.stable-diffusion-xl-v0",
        image_response=_single_image_response(),
        optional_params={},
    )
    assert cost == 0.018


def test_cost_calculator_v1_default_size_uses_1024():
    cost = AmazonStabilityConfig.cost_calculator(
        model="stability.stable-diffusion-xl-v1",
        image_response=_single_image_response(),
        optional_params={},
    )
    assert cost == 0.04


def test_cost_calculator_v0_explicit_size_is_honored():
    # a caller that explicitly requested a non-default size via width/height
    # (as map_openai_params stores it) must be billed for that size, not 1024x1024.
    cost = AmazonStabilityConfig.cost_calculator(
        model="stability.stable-diffusion-xl-v0",
        image_response=_single_image_response(),
        optional_params={"width": 512, "height": 512, "steps": 60},
    )
    assert cost == 0.036
