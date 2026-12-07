import math

import numpy as np
import pytest
from numpy.random import SeedSequence


sim_cython = pytest.importorskip(
    "src.sim_cython", reason="build first: python setup.py build_ext --inplace"
)

from src.data_gen import generate_arrival_times, generate_call_data, generate_service_times  # noqa: E402
from src.parallel_cython import run_cython  # noqa: E402
from src.parallel_pool import run_parallel  # noqa: E402
from src.sim_core import simulate_call_center  # noqa: E402

# for testing if src/sim_cython.pyx matches simulate_call_center in src/sim_core.py
@pytest.mark.parametrize("n_agents", [1, 3, 7, 9, 12])
@pytest.mark.parametrize("seed", [0, 7, 42])
def test_kernel_matches_sim_core_exactly(seed, n_agents):
    n_calls, rate, service, target = 3000, 2.0, 180, 30
    ref, _ = simulate_call_center(
        generate_call_data(n_calls, rate, service, seed=seed), n_agents, target
    )
    arrivals = generate_arrival_times(n_calls, rate, seed=seed) * 60
    services = generate_service_times(n_calls, service, seed=seed + 1)

    for kernel in (sim_cython.simulate, sim_cython.simulate_nogil):
        answered, total_wait = kernel(arrivals, services, n_agents, target)
        assert answered == ref["answered_within_target"]
        assert total_wait / n_calls == ref["average_wait_sec"]  # bit-for-bit


def test_kernel_rejects_bad_agents():
    a = np.zeros(3)
    with pytest.raises(ValueError):
        sim_cython.simulate(a, a, 0)
    with pytest.raises(ValueError):
        sim_cython.simulate(a, a, True)

# for testing if run_cython in src/parallel_cython.py matches run_parallel in src/parallel_pool.py
@pytest.mark.parametrize("workers,backend,chunksize", [
    (1, "process", None), (3, "process", 2), (4, "thread", None),
])
def test_run_cython_matches_pool(workers, backend, chunksize):
    kw = dict(n_replications=10, n_calls=1500, n_agents=9, seed=42)
    ref = run_parallel(workers=1, **kw)
    out = run_cython(workers=workers, backend=backend, chunksize=chunksize, **kw)
    assert out["answered_within_target"] == ref["answered_within_target"]
    assert out["n_calls"] == ref["n_calls"]
    assert math.isclose(out["average_wait_sec"], ref["average_wait_sec"], rel_tol=1e-9)
    assert out["workers"] == workers
