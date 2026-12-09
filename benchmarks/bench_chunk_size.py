"""Effect of chunk_size (frequencies evaluated together) on the JAX overlap and PTA.

Each configuration runs in a fresh subprocess, so peak memory (RSS) is per case.
Run from the repository root:
    python benchmarks/bench_chunk_size.py
"""

import multiprocessing as mp
import resource
import statistics
import sys
import time

import numpy as np

REPEATS = 3


def _peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def _worker(kind, chunk, queue):
    import gwbird.jax  # noqa: F401
    import gwbird.jax.overlap as jov

    if kind == "LIGO H-L, 1000 freq":
        f = np.logspace(0, 3, 1000)
        call = lambda: jov.overlap('LIGO H', 'LIGO L', f, 't', 0, chunk_size=chunk).block_until_ready()
    elif kind == "LISA T-T, 1000 freq":
        f = np.logspace(-5, 0, 1000)
        call = lambda: jov.overlap('LISA T', 'LISA T', f, 't', 0, chunk_size=chunk).block_until_ready()
    else:  # PTA: catalog from the golden file, so that PINT parsing is excluded
        golden = np.load("tests/data/golden_numpy.npz")
        p, D = golden["pulsars_xyz"], golden["pulsars_dist"]
        f = np.logspace(-9, -7, 100)
        call = lambda: jov.pta_overlap_matrix(f, 't', 0, p=p, D=D, chunk_size=chunk).block_until_ready()

    t0 = time.perf_counter()
    call()
    first = time.perf_counter() - t0
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    queue.put((first, statistics.median(times), _peak_rss_mib()))


def run(kind, chunk):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(kind, chunk, queue))
    proc.start()
    result = queue.get()
    proc.join()
    return result


def main():
    configs = {
        "LIGO H-L, 1000 freq": [8, 16, 32, 64, 128, 256],
        "LISA T-T, 1000 freq": [8, 16, 32, 64, 128, 256],
        "PTA, 100 freq": [1, 2, 4, 8],
    }
    for kind, chunks in configs.items():
        print(f"\n{kind}")
        print(f"  {'chunk':>6s} {'1st call':>10s} {'steady':>10s} {'peak RSS':>10s}")
        for chunk in chunks:
            first, steady, rss = run(kind, chunk)
            print(f"  {chunk:6d} {first:9.3f}s {steady:9.3f}s {rss:8.0f}MB", flush=True)


if __name__ == "__main__":
    main()
