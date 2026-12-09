"""Fast version of runs/erlang_validation.py (a few seconds, not minutes)."""
import pytest

from runs.erlang_validation import mean_and_ci, simulate_service_level
from src.metrics import erlang_c_service_level

SEEDS = list(range(100, 120))  # 20 replications -> 19 degrees of freedom


def test_mean_and_ci_known_values():
    mean, low, high = mean_and_ci([0.5] * 20)
    assert mean == pytest.approx(0.5)
    assert low == pytest.approx(0.5) and high == pytest.approx(0.5)


@pytest.mark.parametrize("n_agents", [8, 9])
def test_simulation_agrees_with_erlang_c(n_agents):
    levels = simulate_service_level(n_agents, calls=20_000, warmup=2_000, seeds=SEEDS)
    mean, low, high = mean_and_ci(levels)
    theory = erlang_c_service_level(2.0, 180.0, n_agents, 30.0)
    # Either the formula is inside the 95% CI, or the gap is tiny.
    assert low <= theory <= high or abs(mean - theory) < 0.01


def test_nine_agents_meet_target_and_eight_do_not():
    mean9 = mean_and_ci(simulate_service_level(9, 20_000, 2_000, SEEDS))[0]
    mean8 = mean_and_ci(simulate_service_level(8, 20_000, 2_000, SEEDS))[0]
    assert mean9 >= 0.80
    assert mean8 < 0.80
