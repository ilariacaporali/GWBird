"""numpy vs JAX benchmark for the GWBird response functions.

Each case runs in a fresh subprocess, so that the peak resident memory (RSS) is
measured per case and JAX compilation caches do not leak between cases.

Run from the repository root:
    python benchmarks/bench_jax.py
"""

import json
import multiprocessing as mp
import resource
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "benchmarks" / "results_jax.json"
REPEATS = 5

GOLDEN_PATH = ROOT / "tests" / "data" / "golden_numpy.npz"

CASES = {
    "overlap_LIGO_HL_t":        dict(kind="overlap", args=('LIGO H', 'LIGO L', 't'), f=(0, 3, 100)),
    "overlap_LISA_TT_t":        dict(kind="overlap", args=('LISA T', 'LISA T', 't'), f=(-5, 0, 100)),
    "overlap_LIGO_HL_t_nf1000": dict(kind="overlap", args=('LIGO H', 'LIGO L', 't'), f=(0, 3, 1000)),
    "overlap_LISA_TT_t_nf1000": dict(kind="overlap", args=('LISA T', 'LISA T', 't'), f=(-5, 0, 1000)),
    "pls_LIGO_HL":              dict(kind="pls", args=('LIGO H', 'LIGO L', 10, 1, 1), f=(0, 3, 100)),
    "pls_LISA_network":         dict(kind="pls", args=('LISA', 'Network', 1e-2, 10, 3), f=(-5, 0, 1000)),
    # numpy PTA timings are taken from the baseline (minutes each) minus the
    # catalog parsing; the pulsar catalog is loaded from the golden file so
    # that PINT parsing is excluded from every measurement
    "overlap_PTA_t":            dict(kind="overlap_pta", f=(-9, -7, 100)),
    "pls_PTA_t":                dict(kind="pls_pta", f=(-9, -7, 100)),
}
PTA_KINDS = ("overlap_pta", "pls_pta")


def _peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def _golden_pulsars():
    import numpy as np
    golden = np.load(GOLDEN_PATH)
    p, D = golden["pulsars_xyz"], golden["pulsars_dist"]
    return len(p), p, D


def numpy_gram_overlap_matrix(f, p, D, n_grid=200):
    '''Same Gram-matrix algorithm as gwbird.jax, written in numpy (tensor pol only).'''
    import numpy as np
    theta = np.linspace(0, np.pi, n_grid)
    phi = np.linspace(0, 2 * np.pi, n_grid)
    Theta, Phi = np.meshgrid(theta, phi)
    ct, st, cp, sp = np.cos(Theta), np.sin(Theta), np.cos(Phi), np.sin(Phi)
    m = np.stack([cp * ct, sp * ct, -st])
    n = np.stack([-sp, cp, np.zeros_like(Theta)])
    omega = np.stack([cp * st, sp * st, ct])
    a = np.einsum('pi,i...->p...', p, m)
    b = np.einsum('pi,i...->p...', p, n)
    one_plus = 1 + np.einsum('pi,i...->p...', p, omega)
    F = 0.5 * np.stack([a * a - b * b, 2 * a * b], axis=1) / one_plus[:, None]
    def trap_w(x):
        w = np.zeros_like(x)
        w[:-1] += np.diff(x) / 2
        w[1:] += np.diff(x) / 2
        return w
    W = trap_w(phi)[:, None] * trap_w(theta)[None, :] * st
    out = np.empty((len(f), len(p), len(p)))
    for k, fk in enumerate(f):
        q = 1 - np.exp(-2j * np.pi * ((fk / 1e-9) * (D / 1e19) / 3.0 * 1e2)[:, None, None] * one_plus)
        G = (F * q[:, None]).reshape(len(p), -1)
        Gw = (F * q[:, None] * W).reshape(len(p), -1)
        out[k] = 3 / (8 * np.pi) * np.real(Gw @ np.conj(G).T)
    return out


def _make_call(backend, case):
    import numpy as np
    f = np.logspace(*case["f"])
    kind = case["kind"]

    if backend == "jax":
        import gwbird.jax  # noqa: F401
        import gwbird.jax.overlap as jov
        if kind in PTA_KINDS:
            jov.nanograv_pulsars = _golden_pulsars
    elif backend == "numpy" and kind in PTA_KINDS:
        from gwbird import detectors
        detectors.get_NANOGrav_pulsars = _golden_pulsars

    if kind == "overlap":
        det1, det2, pol = case["args"]
        if backend == "numpy":
            from gwbird.overlap import Response
            return lambda: Response.overlap(det1, det2, f, pol, 0)
        return lambda: jov.overlap(det1, det2, f, pol, 0).block_until_ready()

    if kind == "pls":
        det1, det2, fref, snr, Tobs = case["args"]
        if backend == "numpy":
            from gwbird import pls
            return lambda: pls.PLS(det1, det2, f, fref, 't', snr, Tobs, 0)
        from gwbird.jax.pls import PLS
        return lambda: PLS(det1, det2, f, fref, 't', snr, Tobs, 0).block_until_ready()

    if kind == "overlap_pta":
        if backend == "numpy":
            from gwbird.overlap import Response
            return lambda: Response.overlap_PTA(f, 't', 0)
        if backend == "numpy_gram":
            _, p, D = _golden_pulsars()
            return lambda: numpy_gram_overlap_matrix(f, p, D)
        return lambda: jov.overlap_PTA(f, 't', 0).block_until_ready()

    if kind == "pls_pta":
        if backend == "numpy":
            from gwbird import pls
            return lambda: pls.PLS_PTA(f, 1, 15, 't', 0)
        from gwbird.jax.pls import PLS_PTA
        return lambda: PLS_PTA(f, 1, 15, 't', 0).block_until_ready()

    raise ValueError(kind)


def _worker(backend, name, queue):
    call = _make_call(backend, CASES[name])
    t0 = time.perf_counter()
    call()
    first = time.perf_counter() - t0
    if CASES[name]["kind"] in PTA_KINDS:
        # the original numpy PTA takes minutes and has no warm-up cost: one run
        repeats = 0 if backend == "numpy" else 2
    else:
        repeats = REPEATS
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    steady = statistics.median(times) if times else first
    queue.put(dict(first=first, steady=steady, peak_rss_MiB=_peak_rss_mib()))


def run(backend, name):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(backend, name, queue))
    proc.start()
    result = queue.get()
    proc.join()
    return result


def main():
    results = {}
    header = f"{'case':26s} {'numpy':>9s} {'np gram':>9s} {'jax 1st':>9s} {'jax':>9s} {'speedup':>8s} {'RSS np':>8s} {'RSS jax':>8s}"
    print(header)
    print("-" * len(header))
    for name, case in CASES.items():
        np_res = run("numpy", name)
        gram_res = run("numpy_gram", name) if case["kind"] == "overlap_pta" else None
        jax_res = run("jax", name)
        speedup = np_res["steady"] / jax_res["steady"]
        results[name] = dict(numpy=np_res, numpy_gram=gram_res, jax=jax_res, speedup=speedup)
        gram_txt = f"{gram_res['steady']:8.3f}s" if gram_res else f"{'-':>9s}"
        print(f"{name:26s} {np_res['steady']:8.3f}s {gram_txt} {jax_res['first']:8.3f}s {jax_res['steady']:8.3f}s "
              f"{speedup:7.1f}x {np_res['peak_rss_MiB']:6.0f}MB {jax_res['peak_rss_MiB']:6.0f}MB", flush=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print("\nPTA cases exclude the PINT parsing of the pulsar catalog (once per call in numpy, once per session in gwbird.jax)")
    print(f"wrote {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
