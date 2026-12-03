import math

import pytest
from numpy.random import SeedSequence

from src.data_gen import generate_call_data
from src.parallel_pool import run_parallel
from src.parallel_numpy import run_numpy
from src.sim_core import simulate_call_center


def sequential_reference(
    *, n_replications, n_calls, n_agents, arrival_rate, service_time, seed, target_wait
):
    child_seeds = SeedSequence(seed).spawn(n_replications)
    total_calls = 0
    total_answered = 0
    total_wait = 0.0

    for child in child_seeds:
        task_seed = int(child.generate_state(1)[0])
        calls = generate_call_data(
            n_calls=n_calls,
            arrival_rate_per_minute=arrival_rate,
            mean_service_time_seconds=service_time,
            seed=task_seed,
        )
        summary, _ = simulate_call_center(
            calls, n_agents=n_agents, target_wait_sec=target_wait
        )
        total_calls += summary["n_calls"]
        total_answered += summary["answered_within_target"]
        total_wait += summary["average_wait_sec"] * summary["n_calls"]

    return {
        "n_calls": total_calls,
        "answered_within_target": total_answered,
        "service_level": total_answered / total_calls,
        "average_wait_sec": total_wait / total_calls,
    }


def assert_matches_reference(reference, result):
    assert result["n_calls"] == reference["n_calls"]
    assert result["answered_within_target"] == reference["answered_within_target"]
    assert result["service_level"] == reference["service_level"]
    assert math.isclose(
        result["average_wait_sec"],
        reference["average_wait_sec"],
        rel_tol=1e-9,
        abs_tol=1e-12,
    )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("chunksize", [1, 3])
def test_process_pool_matches_sequential_for_worker_and_chunk_choices(
    workers, chunksize
):
    params = dict(
        n_replications=7,
        n_calls=250,
        n_agents=5,
        arrival_rate=2.0,
        service_time=180.0,
        seed=2026,
        target_wait=30.0,
    )
    reference = sequential_reference(**params)
    result = run_parallel(workers=workers, chunksize=chunksize, **params)
    assert_matches_reference(reference, result)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("batch_size", [1, 4, 20])
def test_numpy_batches_match_sequential_for_worker_and_batch_choices(
    workers, batch_size
):
    params = dict(
        n_replications=7,
        n_calls=250,
        n_agents=5,
        arrival_rate=2.0,
        service_time=180.0,
        seed=2026,
        target_wait=30.0,
    )
    reference = sequential_reference(**params)
    result = run_numpy(workers=workers, batch_size=batch_size, **params)
    assert_matches_reference(reference, result)
