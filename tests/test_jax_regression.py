"""Compare the JAX backend against reference outputs of the numpy implementation.

The references in tests/data/golden_numpy.npz are produced by
benchmarks/bench_baseline.py from the numpy code.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

import gwbird.jax  # noqa: F401  (enables float64 in JAX)
from gwbird.jax.overlap import overlap

GOLDEN = np.load(Path(__file__).parent / "data" / "golden_numpy.npz")

DEFAULT_TOL = dict(rtol=1e-9, atol_scale=1e-12)

OVERLAP_CASES = {
    "overlap_LIGO_HL_t": (('LIGO H', 'LIGO L', 't'), dict(), DEFAULT_TOL),
    "overlap_ET2L45_t": (('ET L1', 'ET L2', 't'), dict(shift_angle=np.pi / 4), DEFAULT_TOL),
    "overlap_LIGO_HL_V": (('LIGO H', 'LIGO L', 'V'), dict(), DEFAULT_TOL),
    "overlap_LISA_AA_t": (('LISA A', 'LISA A', 't'), dict(), DEFAULT_TOL),
    # null channel: compared in relative terms down to ~1e-23, where the
    # low-frequency cancellation would show up
    "overlap_LISA_TT_t": (('LISA T', 'LISA T', 't'), dict(), dict(rtol=1e-6, atol_scale=0.0)),
    # circular-polarization auto-response of T is zero to roundoff (~1e-18)
    "overlap_LISA_TT_V": (('LISA T', 'LISA T', 'V'), dict(), dict(rtol=0.0, atol=1e-15)),
    "overlap_ET_TT_t": (('ET T', 'ET T', 't'), dict(), DEFAULT_TOL),
    "overlap_LIGO_HL_t_nf1000": (('LIGO H', 'LIGO L', 't'), dict(), DEFAULT_TOL),
    "overlap_LISA_TT_t_nf1000": (('LISA T', 'LISA T', 't'), dict(), dict(rtol=1e-6, atol_scale=0.0)),
}


@pytest.mark.parametrize("name", OVERLAP_CASES)
def test_overlap_matches_numpy(name):
    (det1, det2, pol), kwargs, tol = OVERLAP_CASES[name]
    f = GOLDEN[f"{name}__f"]
    ref = GOLDEN[f"{name}__out"]
    out = np.asarray(overlap(det1, det2, f, pol, 0, **kwargs))
    atol = tol.get("atol", tol.get("atol_scale", 0.0) * np.max(np.abs(ref)))
    np.testing.assert_allclose(out, ref, rtol=tol["rtol"], atol=atol)


@pytest.mark.parametrize("name, args", [
    ("pls_LIGO_HL", ('LIGO H', 'LIGO L', 10, 1, 1)),
    ("pls_LISA_network", ('LISA', 'Network', 1e-2, 10, 3)),
])
def test_pls_matches_numpy(name, args):
    from gwbird.jax.pls import PLS
    det1, det2, fref, snr, Tobs = args
    f = GOLDEN[f"{name}__f"]
    out = np.asarray(PLS(det1, det2, f, fref, 't', snr, Tobs, 0))
    np.testing.assert_allclose(out, GOLDEN[f"{name}__out"], rtol=1e-9)


def test_pulsar_catalog_matches_numpy():
    from gwbird.jax.overlap import nanograv_pulsars
    _, p, D = nanograv_pulsars()
    np.testing.assert_array_equal(p, GOLDEN["pulsars_xyz"])
    np.testing.assert_array_equal(D, GOLDEN["pulsars_dist"])


def test_overlap_PTA_matches_numpy():
    from gwbird.jax.overlap import overlap_PTA
    f = GOLDEN["overlap_PTA_t__f"]
    out = np.asarray(overlap_PTA(f, 't', 0))
    ref = GOLDEN["overlap_PTA_t__out"]
    np.testing.assert_allclose(out, ref, rtol=1e-8, atol=1e-12 * np.max(np.abs(ref)))


def test_pls_PTA_matches_numpy():
    from gwbird.jax.pls import PLS_PTA
    f = GOLDEN["pls_PTA_t__f"]
    out = np.asarray(PLS_PTA(f, 1, 15, 't', 0))
    np.testing.assert_allclose(out, GOLDEN["pls_PTA_t__out"], rtol=1e-8)


DETECTOR_NAMES = ['LIGO H', 'LIGO L', 'Virgo', 'KAGRA', 'CE', 'ET X', 'ET Y', 'ET Z', 'ET L1',
                  'LISA X', 'LISA Y', 'LISA Z']


def test_detector_geometry_matches_numpy():
    from gwbird.jax.detectors import detector
    out = np.array([np.concatenate([*detector(n)[:3], [detector(n)[3]]]) for n in DETECTOR_NAMES])
    np.testing.assert_allclose(out, GOLDEN["det_geometry__out"], rtol=1e-14, atol=1e-9)


def test_ET_L2_orientation_matches_numpy():
    from gwbird.jax.detectors import detector
    out = np.array([np.concatenate([*detector('ET L2', a)[:3], [1.5e4]]) for a in (None, 0.3, np.pi / 4)])
    np.testing.assert_allclose(out, GOLDEN["det_geometry_ET_L2__out"], rtol=1e-14, atol=1e-9)


def test_LISA_noise_matches_numpy():
    from gwbird.jax.detectors import LISA_noise_AET
    f = GOLDEN["lisa_noise_AET__f"]
    out = np.array([LISA_noise_AET(f, ch) for ch in 'AET'])
    np.testing.assert_allclose(out, GOLDEN["lisa_noise_AET__out"], rtol=1e-12)


def _custom_virgo():
    from gwbird import detectors
    c, xA, xB, l, _ = detectors.detector('Virgo')
    return [c, xA, xB, l, 'Custom Virgo']


def test_overlap_custom_detector_matches_numpy():
    f = GOLDEN["overlap_custom_t__f"]
    out = np.asarray(overlap('LIGO H', _custom_virgo(), f, 't', 0))
    ref = GOLDEN["overlap_custom_t__out"]
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-12 * np.max(np.abs(ref)))


@pytest.mark.parametrize("name", ["pls_ET_triangular", "pls_custom", "pls_2pol_HLV_v", "pls_3pol_HLV_t",
                                  "pls_3pol_HLV_s"])
def test_more_pls_matches_numpy(name):
    from gwbird import detectors
    from gwbird.jax.pls import PLS, PLS_2pol, PLS_3pol
    f = GOLDEN[f"{name}__f"]
    if name == "pls_ET_triangular":
        out = PLS('ET triangular', 'Network', f, 10, 't', 1, 1, 0)
    elif name == "pls_custom":
        fV, PnV = detectors.detector_Pn('Virgo')
        out = PLS('LIGO H', _custom_virgo(), f, 10, 't', 1, 1, 0, fJ=fV, PnJ=PnV)
    elif name == "pls_2pol_HLV_v":
        out = PLS_2pol('LIGO H', 'LIGO L', 'Virgo', f, 10, 'v', 1, 1, 0)
    else:
        out = PLS_3pol('LIGO H', 'LIGO L', 'Virgo', f, 10, name[-1], 1, 1, 0)
    np.testing.assert_allclose(np.asarray(out), GOLDEN[f"{name}__out"], rtol=1e-9)


@pytest.mark.parametrize("name, args, kwargs", [
    ("snr_LIGO_HL", (1, [-9, 0, 25], ['LIGO H', 'LIGO L']), {}),
    ("snr_HLV", (1, [-9, 0, 25], ['LIGO H', 'LIGO L', 'Virgo']), {}),
    ("snr_ET2L45", (1, [-10, 0, 25], ['ET L1', 'ET L2']), dict(shift_angle=np.pi / 4)),
    ("snr_LISA", (3, [-12, 0, 1e-2], ['LISA']), {}),
    ("snr_PTA", (15, [-9, 0, 1e-8], ['pulsars']), {}),
])
def test_snr_matches_numpy(name, args, kwargs):
    from gwbird.jax.snr import SNR
    Tobs, gw_params, dets = args
    f = GOLDEN[f"{name}__f"]
    out = float(SNR(Tobs, f, gw_params, dets, 't', 0, **kwargs))
    np.testing.assert_allclose(out, GOLDEN[f"{name}__out"], rtol=1e-9)


def test_overlap_gradient_in_ET_L2_angle():
    '''The geometry is in JAX, so the overlap can be differentiated in the ET L2 orientation.'''
    import jax
    f = np.logspace(0, 3, 50)

    def total(angle):
        return overlap('ET L1', 'ET L2', f, 't', 0, shift_angle=angle).sum()

    angle, h = 0.3, 1e-5
    grad = jax.grad(total)(angle)
    finite_diff = (total(angle + h) - total(angle - h)) / (2 * h)
    np.testing.assert_allclose(grad, finite_diff, rtol=1e-6)


def test_invalid_channel_combination():
    with pytest.raises(ValueError):
        overlap('LISA A', 'LISA T', np.logspace(-3, -1, 5), 't', 0)


def test_unknown_polarization():
    with pytest.raises(ValueError):
        overlap('LIGO H', 'LIGO L', np.logspace(0, 1, 5), 'q', 0)


# =============================================================================
# Anisotropies
# =============================================================================

@pytest.mark.parametrize("name, args", [
    ("aniso_R_ell_LIGO_HL_l0", (0, 'LIGO H', 'LIGO L', 't')),
    ("aniso_R_ell_LIGO_HL_l1", (1, 'LIGO H', 'LIGO L', 't')),
    ("aniso_R_ell_LIGO_HL_l2", (2, 'LIGO H', 'LIGO L', 't')),
    ("aniso_R_ell_ETXY_l2_v", (2, 'ET X', 'ET Y', 'v')),
])
def test_R_ell_matches_numpy(name, args):
    from gwbird.jax.anisotropy import R_ell
    ell, det1, det2, pol = args
    f = GOLDEN[f"{name}__f"]
    ref = GOLDEN[f"{name}__out"]
    out = np.asarray(R_ell(ell, det1, det2, f, pol, 0))
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-12 * np.max(np.abs(ref)))


def test_APLS_ell_matches_numpy():
    from gwbird.jax.anisotropy import APLS_ell
    f = GOLDEN["aniso_APLS_ell_LIGO_HL_l2__f"]
    out = np.asarray(APLS_ell('LIGO H', 'LIGO L', 2, f, 't', 0, 10, 1, 1, 1e-2))
    np.testing.assert_allclose(out, GOLDEN["aniso_APLS_ell_LIGO_HL_l2__out"], rtol=1e-9)


def test_R_ell_PTA_matches_numpy():
    from gwbird.jax.anisotropy import R_ell_PTA
    f = GOLDEN["aniso_R_ell_PTA_l1__f"]
    np.testing.assert_allclose(np.asarray(R_ell_PTA(1, f, 't', 0)), GOLDEN["aniso_R_ell_PTA_l1__out"], rtol=1e-8)


def test_APLS_ell_PTA_matches_numpy():
    from gwbird.jax.anisotropy import APLS_ell_PTA
    f = GOLDEN["aniso_APLS_ell_PTA_l1__f"]
    np.testing.assert_allclose(np.asarray(APLS_ell_PTA(1, f, 1, 15, 1e-2, 't', 0)),
                               GOLDEN["aniso_APLS_ell_PTA_l1__out"], rtol=1e-8)


@pytest.mark.parametrize("net, f", [('LISA', np.logspace(-4, 0, 12)), ('ET', np.logspace(1, 4, 12))])
@pytest.mark.parametrize("ell", [0, 1, 2, 3])
def test_AET_rotation_commutes_with_multipoles(net, f, ell):
    '''R_lm^{AB} with rotated amplitudes equals sum_{d,d'} W_Ad W_Bd' R_lm^{dd'} for every m.'''
    from gwbird.jax.anisotropy import R_ellm, _AET_COEFFS
    arms = [f'{net} {a}' for a in 'XYZ']
    pair = {(i, j): np.asarray(R_ellm(ell, arms[i], arms[j], f, 't', 0)) for i in range(3) for j in range(3)}
    scale = max(np.max(np.abs(v)) for v in pair.values())
    for c1, c2 in [('A', 'A'), ('T', 'T'), ('A', 'E'), ('A', 'T'), ('E', 'T')]:
        W1, W2 = np.array(_AET_COEFFS[c1]), np.array(_AET_COEFFS[c2])
        combined = sum(W1[i] * W2[j] * pair[(i, j)] for i in range(3) for j in range(3))
        rotated = np.asarray(R_ellm(ell, f'{net} {c1}', f'{net} {c2}', f, 't', 0))
        np.testing.assert_allclose(rotated, combined, rtol=0, atol=1e-13 * scale)


def _direct_numpy_R_ell(ell, net, c1, c2, f, n_grid=100):
    '''Independent reference: numpy gwbird antenna patterns of X, Y, Z, rotated, projected on Y_lm (scipy).'''
    from scipy.special import sph_harm
    from gwbird import detectors
    from gwbird.jax.anisotropy import _AET_COEFFS
    from gwbird.skymap import AngularPatternFunction
    theta = np.linspace(0, np.pi, n_grid)
    phi = np.linspace(0, 2 * np.pi, n_grid)
    T, P = np.meshgrid(theta, phi)
    F = []
    for arm in 'XYZ':
        c, xA, xB, L, _ = detectors.detector(f'{net} {arm}')
        F.append(np.array(AngularPatternFunction.F(T, P, 0, c, xA, xB, f, L)))
    W1, W2 = np.array(_AET_COEFFS[c1]), np.array(_AET_COEFFS[c2])
    FA = sum(W1[d] * F[d] for d in range(3))
    FB = sum(W2[d] * F[d] for d in range(3))
    gamma = 5 / (8 * np.pi) * (FA[0] * np.conj(FB[0]) + FA[1] * np.conj(FB[1]))
    total = 0
    for m in range(-ell, ell + 1):
        integrand = gamma * sph_harm(m, ell, P, T) * np.sqrt(4 * np.pi) * np.sin(T)
        total = total + np.abs(np.trapezoid(np.trapezoid(integrand, theta, axis=2), phi, axis=1)) ** 2
    return np.sqrt(total)


@pytest.mark.parametrize("ell, net, c1, c2, f", [
    (0, 'LISA', 'A', 'A', np.array([1e-4, 3e-3, 3e-2, 0.3])),
    (2, 'LISA', 'A', 'A', np.array([1e-4, 3e-3, 3e-2, 0.3])),
    (2, 'LISA', 'T', 'T', np.array([1e-3, 3e-3, 3e-2, 0.3])),
    (2, 'LISA', 'A', 'T', np.array([1e-3, 3e-3, 3e-2, 0.3])),
    (2, 'ET', 'A', 'A', np.array([10., 100., 1000., 5000.])),
    (2, 'ET', 'T', 'T', np.array([100., 1000., 5000.])),
    (1, 'ET', 'A', 'T', np.array([10., 100., 1000., 5000.])),
    (3, 'ET', 'E', 'T', np.array([10., 100., 1000., 5000.])),
])
def test_AET_R_ell_matches_direct_numpy_definition(ell, net, c1, c2, f):
    from gwbird.jax.anisotropy import R_ell
    out = np.asarray(R_ell(ell, f'{net} {c1}', f'{net} {c2}', f, 't', 0))
    np.testing.assert_allclose(out, _direct_numpy_R_ell(ell, net, c1, c2, f), rtol=1e-7)
