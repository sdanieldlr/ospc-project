# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
# this file is a rewrite of simulate_call_center in src/sim_core.py
# it's rewritten in Cython (then the cython compiler translates it into C code)

from libc.stdlib cimport malloc, free

# the simulation in pure C
    # it starts with every agent free a time 0
    # scans the agent to find the one free soonest
    # call starts when it arrives / agent is free
    # when wait is <= 30, it counts as answered on time
    # agent is busy until call ends
    # writes the number of calls answered on time and total wait
cdef void _run(const double[::1] arrivals, const double[::1] services,
               double* agent_free, int n_agents, double target_wait,
               long* answered_out, double* total_wait_out) noexcept nogil:
    cdef Py_ssize_t i, n = arrivals.shape[0]
    cdef int a, best
    cdef double arrival, start, wait, best_free, total_wait = 0.0
    cdef long answered = 0

    for a in range(n_agents):
        agent_free[a] = 0.0

    for i in range(n):
        arrival = arrivals[i]

        # earliest-free agent by linear scan (n_agents is small, ~10)
        best = 0
        best_free = agent_free[0]
        for a in range(1, n_agents):
            if agent_free[a] < best_free:
                best_free = agent_free[a]
                best = a

        start = arrival if arrival > best_free else best_free  # max(arrival, earliest_free)
        wait = start - arrival
        if wait <= target_wait:
            answered += 1
        total_wait += wait
        agent_free[best] = start + services[i]

    answered_out[0] = answered
    total_wait_out[0] = total_wait

# rejects bad input
def _check(arrivals, services, n_agents):
    if isinstance(n_agents, bool) or not isinstance(n_agents, int) or n_agents <= 0:
        raise ValueError("n_agents must be a positive integer")
    if arrivals.shape[0] != services.shape[0]:
        raise ValueError("arrivals and services must have the same length")

# reserves a small piece of memory for the agents' free times
# runs the simulation and then hands memory back
# it returns (answer, total_wait)
def simulate(const double[::1] arrivals, const double[::1] services,
             n_agents, double target_wait=30.0):
    """Simulate one replication. Holds the GIL throughout.

    arrivals: arrival times in seconds, sorted ascending (float64, contiguous)
    services: service times in seconds (float64, contiguous)
    Returns (answered_within_target, total_wait_sec).
    """
    _check(arrivals, services, n_agents)
    cdef int c = n_agents
    cdef long answered
    cdef double total_wait
    cdef double* agent_free = <double*> malloc(c * sizeof(double))
    if agent_free == NULL:
        raise MemoryError()
    try:
        _run(arrivals, services, agent_free, c, target_wait, &answered, &total_wait)
    finally:
        free(agent_free)
    return answered, total_wait

# for threads, similar to simulate
def simulate_nogil(const double[::1] arrivals, const double[::1] services,
                   n_agents, double target_wait=30.0):
    """Same as simulate(), but releases the GIL around the loop so several
    threads can run replications truly in parallel."""
    _check(arrivals, services, n_agents)
    cdef int c = n_agents
    cdef long answered
    cdef double total_wait
    cdef double* agent_free = <double*> malloc(c * sizeof(double))
    if agent_free == NULL:
        raise MemoryError()
    try:
        with nogil:
            _run(arrivals, services, agent_free, c, target_wait, &answered, &total_wait)
    finally:
        free(agent_free)
    return answered, total_wait
