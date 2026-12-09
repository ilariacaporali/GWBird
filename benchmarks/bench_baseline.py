"""Baseline timings and golden reference outputs for the numpy implementation.

Run from the repository root:
    python benchmarks/bench_baseline.py            # all cases
    python benchmarks/bench_baseline.py --skip-pta # skip the slow PTA cases

Writes tests/data/golden_numpy.npz (reference outputs for the JAX regression
tests) and benchmarks/results_baseline.json (timings and peak memory).
"""

import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from gwbird import detectors, pls, snr
from gwbird.anisotropy import AngularResponse, Sensitivity_ell
from gwbird.overlap import Response

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tests" / "data" / "golden_numpy.npz"
RESULTS_PATH = ROOT / "benchmarks" / "results_baseline.json"


def measure(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, elapsed, peak / 2**20


def cases(skip_pta):
    f_ground = np.logspace(0, 3, 100)
    f_ground_big = np.logspace(0, 3, 1000)
    f_lisa = np.logspace(-5, 0, 100)
    f_lisa_big = np.logspace(-5, 0, 1000)
    f_et = np.logspace(0, 4, 100)
    f_pta = np.logspace(-9, -7, 100)

    yield "overlap_LIGO_HL_t", f_ground, lambda: Response.overlap('LIGO H', 'LIGO L', f_ground, 't', 0)
    yield "overlap_ET2L45_t", f_ground, lambda: Response.overlap('ET L1', 'ET L2', f_ground, 't', 0, shift_angle=np.pi/4)
    yield "overlap_LIGO_HL_V", f_ground, lambda: Response.overlap('LIGO H', 'LIGO L', f_ground, 'V', 0)
    yield "overlap_LISA_AA_t", f_lisa, lambda: Response.overlap('LISA A', 'LISA A', f_lisa, 't', 0)
    yield "overlap_LISA_TT_t", f_lisa, lambda: Response.overlap('LISA T', 'LISA T', f_lisa, 't', 0)
    yield "overlap_LISA_TT_V", f_lisa, lambda: Response.overlap('LISA T', 'LISA T', f_lisa, 'V', 0)
    yield "overlap_ET_TT_t", f_et, lambda: Response.overlap('ET T', 'ET T', f_et, 't', 0)
    yield "overlap_LIGO_HL_t_nf1000", f_ground_big, lambda: Response.overlap('LIGO H', 'LIGO L', f_ground_big, 't', 0)
    yield "overlap_LISA_TT_t_nf1000", f_lisa_big, lambda: Response.overlap('LISA T', 'LISA T', f_lisa_big, 't', 0)
    yield "pls_LIGO_HL", f_ground, lambda: pls.PLS('LIGO H', 'LIGO L', f_ground, 10, 't', 1, 1, 0)
    yield "pls_LISA_network", f_lisa_big, lambda: pls.PLS('LISA', 'Network', f_lisa_big, 1e-2, 't', 10, 3, 0)
    yield "pls_ET_triangular", f_ground, lambda: pls.PLS('ET triangular', 'Network', f_ground, 10, 't', 1, 1, 0)

    # custom detector: Virgo geometry passed as a list, with Virgo's PSD
    c, xA, xB, l, _ = detectors.detector('Virgo')
    custom = [c, xA, xB, l, 'Custom Virgo']
    fV, PnV = detectors.detector_Pn('Virgo')
    yield "overlap_custom_t", f_ground, lambda: Response.overlap('LIGO H', custom, f_ground, 't', 0)
    yield "pls_custom", f_ground, lambda: pls.PLS('LIGO H', custom, f_ground, 10, 't', 1, 1, 0, fJ=fV, PnJ=PnV)

    yield "pls_2pol_HLV_v", f_ground, lambda: pls.PLS_2pol('LIGO H', 'LIGO L', 'Virgo', f_ground, 10, 'v', 1, 1, 0)
    yield "pls_3pol_HLV_t", f_ground, lambda: pls.PLS_3pol('LIGO H', 'LIGO L', 'Virgo', f_ground, 10, 't', 1, 1, 0)
    yield "pls_3pol_HLV_s", f_ground, lambda: pls.PLS_3pol('LIGO H', 'LIGO L', 'Virgo', f_ground, 10, 's', 1, 1, 0)

    yield "snr_LIGO_HL", f_ground, lambda: snr.SNR(1, f_ground, [-9, 0, 25], ['LIGO H', 'LIGO L'], 't', 0)
    yield "snr_HLV", f_ground, lambda: snr.SNR(1, f_ground, [-9, 0, 25], ['LIGO H', 'LIGO L', 'Virgo'], 't', 0)
    yield "snr_ET2L45", f_ground, lambda: snr.SNR(1, f_ground, [-10, 0, 25], ['ET L1', 'ET L2'], 't', 0,
                                                 shift_angle=np.pi / 4)
    yield "snr_LISA", f_lisa_big, lambda: snr.SNR(3, f_lisa_big, [-12, 0, 1e-2], ['LISA'], 't', 0)

    names = ['LIGO H', 'LIGO L', 'Virgo', 'KAGRA', 'CE', 'ET X', 'ET Y', 'ET Z', 'ET L1', 'LISA X', 'LISA Y', 'LISA Z']
    yield "det_geometry", None, lambda: np.array([np.concatenate([*detectors.detector(n)[:3], [detectors.detector(n)[3]]])
                                                   for n in names])
    yield "det_geometry_ET_L2", None, lambda: np.array([np.concatenate([*detectors.detector('ET L2', a)[:3], [1.5e4]])
                                                         for a in (None, 0.3, np.pi / 4)])
    yield "lisa_noise_AET", f_lisa_big, lambda: np.array([detectors.LISA_noise_AET(f_lisa_big, ch) for ch in 'AET'])

    # anisotropies: plain detector pairs only (the numpy AET formulas are not used as reference)
    for ell in (0, 1, 2):
        yield f"aniso_R_ell_LIGO_HL_l{ell}", f_ground, lambda ell=ell: np.real(AngularResponse.R_ell(ell, 'LIGO H', 'LIGO L', f_ground, 't', 0))
    yield "aniso_R_ell_ETXY_l2_v", f_ground, lambda: np.real(AngularResponse.R_ell(2, 'ET X', 'ET Y', f_ground, 'v', 0))
    yield "aniso_APLS_ell_LIGO_HL_l2", f_ground, lambda: Sensitivity_ell.APLS_ell('LIGO H', 'LIGO L', 2, f_ground, 't', 0, 10, 1, 1, 1e-2)

    if skip_pta:
        return
    f_pta_small = np.logspace(-9, -7, 20)
    yield "aniso_R_ell_PTA_l1", f_pta_small, lambda: AngularResponse.R_ell_PTA(1, f_pta_small, 't', 0)
    yield "aniso_APLS_ell_PTA_l1", f_pta_small, lambda: Sensitivity_ell.APLS_ell_PTA(1, f_pta_small, 1, 15, 1e-2, 't', 0)
    yield "get_NANOGrav_pulsars", None, lambda: detectors.get_NANOGrav_pulsars()
    yield "overlap_PTA_t", f_pta, lambda: Response.overlap_PTA(f_pta, 't', 0)
    yield "pls_PTA_t", f_pta, lambda: pls.PLS_PTA(f_pta, 1, 15, 't', 0)
    yield "snr_PTA", f_pta, lambda: snr.SNR(15, f_pta, [-9, 0, 1e-8], ['pulsars'], 't', 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-pta", action="store_true")
    parser.add_argument("--only", nargs="+", help="run only the cases whose name starts with one of these prefixes")
    args = parser.parse_args()

    golden = {}
    results = {}
    for name, f, fn in cases(args.skip_pta):
        if args.only and not name.startswith(tuple(args.only)):
            continue
        out, elapsed, peak_mb = measure(fn)
        results[name] = {"seconds": elapsed, "peak_MiB": peak_mb}
        print(f"{name:28s} {elapsed:9.3f} s   peak {peak_mb:9.1f} MiB", flush=True)
        if name == "get_NANOGrav_pulsars":
            n, xyz, dist = out
            golden["pulsars_xyz"] = xyz
            golden["pulsars_dist"] = dist
            continue
        if f is not None:
            golden[f"{name}__f"] = f
        golden[f"{name}__out"] = np.asarray(out)

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    if GOLDEN_PATH.exists():
        golden = {**dict(np.load(GOLDEN_PATH)), **golden}
    np.savez(GOLDEN_PATH, **golden)

    if RESULTS_PATH.exists():
        results = {**json.loads(RESULTS_PATH.read_text()), **results}
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {GOLDEN_PATH.relative_to(ROOT)} and {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
