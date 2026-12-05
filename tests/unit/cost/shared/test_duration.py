import pytest

import litellm
from litellm.cost.shared.duration import per_second_pricing_cost_from_info


def test_output_only_priced_model_bills_the_output_rate_not_zero():
    # soniox/stt-async-v6 is billed purely on output_cost_per_second; its
    # input_cost_per_second is an explicit 0.0, not "unset".
    model_info = litellm.get_model_info("soniox/stt-async-v6")
    assert model_info.get("input_cost_per_second") == 0.0
    assert model_info.get("output_cost_per_second") == pytest.approx(2.77778e-05)

    result = per_second_pricing_cost_from_info(
        model_info, response_time_ms=None, audio_seconds=60.0, bills_audio_seconds=True
    )

    assert result is not None
    prompt_cost, completion_cost = result
    assert prompt_cost == pytest.approx(2.77778e-05 * 60.0)
    assert completion_cost == 0.0


def test_input_only_priced_model_still_bills_the_input_rate():
    # soniox/stt-rt-v5 only declares input_cost_per_second; make sure the
    # fix for the explicit-zero case above didn't disturb the common case.
    model_info = litellm.get_model_info("soniox/stt-rt-v5")
    assert model_info.get("input_cost_per_second") == pytest.approx(3.333e-05)
    assert model_info.get("output_cost_per_second") is None

    result = per_second_pricing_cost_from_info(
        model_info, response_time_ms=None, audio_seconds=60.0, bills_audio_seconds=True
    )

    assert result is not None
    prompt_cost, completion_cost = result
    assert prompt_cost == pytest.approx(3.333e-05 * 60.0)
    assert completion_cost == 0.0
