import numpy as np
import pytest

from transfer_sink.metrics import paired_effects, trapezoid_auc


@pytest.mark.parametrize(
    "values,expected",
    [
        ([0.0, 0.0], 0.0),
        ([1.0, 1.0], 1.0),
        ([0.0, 1.0], 0.5),
    ],
)
def test_known_auc_curves(values, expected):
    assert trapezoid_auc(values, [0, 100], 100) == pytest.approx(expected)


def test_paired_effects_and_nonpositive_denominator():
    effects = paired_effects(
        {"scratch": 0.8, "carry_all": 0.3, "carry_actor_reset_critic": 0.6}
    )
    assert effects["sink_gap"] == pytest.approx(0.5)
    assert effects["critic_rescue"] == pytest.approx(0.3)
    assert effects["rescue_fraction"] == pytest.approx(0.6)
    not_applicable = paired_effects(
        {"scratch": 0.2, "carry_all": 0.3, "carry_actor_reset_critic": 0.4}
    )
    assert not_applicable["rescue_fraction"] is None
