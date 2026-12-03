import math

import pytest

from src.metrics import (
    erlang_c_service_level,
    erlang_c_wait_probability,
    find_minimum_agents_erlang_c,
)


def test_default_case_matches_erlang_c_reference_values():
    assert erlang_c_service_level(2.0, 180.0, 8, 30.0) == pytest.approx(
        0.7442118746852948, abs=1e-12
    )
    assert erlang_c_service_level(2.0, 180.0, 9, 30.0) == pytest.approx(
        0.8811315677315654, abs=1e-12
    )


def test_erlang_c_finds_nine_agents_as_the_minimum_for_default_target():
    assert find_minimum_agents_erlang_c(
        arrival_rate_per_minute=2.0,
        mean_service_time_seconds=180.0,
        target_service_level=0.80,
        target_wait_sec=30.0,
        max_agents=12,
    ) == 9


def test_eight_agents_miss_and_nine_agents_meet_eighty_percent():
    assert erlang_c_service_level(2.0, 180.0, 8, 30.0) < 0.80
    assert erlang_c_service_level(2.0, 180.0, 9, 30.0) >= 0.80


def test_unstable_queue_raises_for_wait_probability_and_service_level():
    # Offered load is 6 Erlangs, so six or fewer agents are not stable.
    with pytest.raises(ValueError, match="unstable"):
        erlang_c_wait_probability(2.0, 180.0, 6)
    with pytest.raises(ValueError, match="unstable"):
        erlang_c_service_level(2.0, 180.0, 6, 30.0)


def test_zero_arrival_rate_has_no_wait_and_full_service_level():
    assert erlang_c_wait_probability(0.0, 180.0, 1) == 0.0
    assert erlang_c_service_level(0.0, 180.0, 1, 30.0) == 1.0


def test_zero_wait_target_is_one_minus_probability_of_waiting():
    wait_probability = erlang_c_wait_probability(2.0, 180.0, 9)
    assert erlang_c_service_level(2.0, 180.0, 9, 0.0) == pytest.approx(
        1.0 - wait_probability
    )


@pytest.mark.parametrize(
    "arrival_rate, mean_service_time, agents",
    [
        (-1.0, 180.0, 9),
        (math.nan, 180.0, 9),
        (2.0, 0.0, 9),
        (2.0, math.inf, 9),
        (2.0, 180.0, 0),
        (2.0, 180.0, True),
    ],
)
def test_erlang_c_rejects_invalid_queue_inputs(
    arrival_rate, mean_service_time, agents
):
    with pytest.raises(ValueError):
        erlang_c_service_level(arrival_rate, mean_service_time, agents, 30.0)


@pytest.mark.parametrize("bad_target", [-1.0, math.nan, math.inf, True])
def test_erlang_c_rejects_invalid_wait_targets(bad_target):
    with pytest.raises(ValueError):
        erlang_c_service_level(2.0, 180.0, 9, bad_target)


def test_minimum_agent_search_returns_none_when_limit_is_too_low():
    assert find_minimum_agents_erlang_c(
        2.0, 180.0, target_service_level=0.80, target_wait_sec=30.0, max_agents=8
    ) is None


def test_minimum_agent_search_rejects_invalid_target_and_limit():
    with pytest.raises(ValueError):
        find_minimum_agents_erlang_c(2.0, 180.0, target_service_level=1.1)
    with pytest.raises(ValueError):
        find_minimum_agents_erlang_c(2.0, 180.0, max_agents=0)
