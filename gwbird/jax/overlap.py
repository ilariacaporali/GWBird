"""Overlap reduction functions in JAX (same API and results as gwbird.overlap.Response)."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.numpy import pi

from gwbird.jax import detectors
from gwbird.jax.detectors import get_NANOGrav_pulsars as nanograv_pulsars
from gwbird.jax.skymap import COMPONENTS, antenna_pattern, basis, detector_geometry, pulsar_pattern

_SQ2, _SQ3, _SQ6 = np.sqrt(2), np.sqrt(3), np.sqrt(6)
_A = (-1 / _SQ2, 0.0, 1 / _SQ2)
_E = (1 / _SQ6, -2 / _SQ6, 1 / _SQ6)
_T = (1 / _SQ3, 1 / _SQ3, 1 / _SQ3)

# A = (Z-X)/sqrt(2), E = (X-2Y+Z)/sqrt(6), T = (X+Y+Z)/sqrt(3), built by rotating
# the response amplitudes of the three real arms (see gwbird.overlap.overlap_func_rotated).
_SPECIAL = {
    ('LISA A', 'LISA A'): (('LISA X', 'LISA Y', 'LISA Z'), _A),
    ('LISA E', 'LISA E'): (('LISA X', 'LISA Y', 'LISA Z'), _E),
    ('LISA T', 'LISA T'): (('LISA X', 'LISA Y', 'LISA Z'), _T),
    ('ET A', 'ET A'): (('ET X', 'ET Y', 'ET Z'), _A),
    ('ET E', 'ET E'): (('ET X', 'ET Y', 'ET Z'), _E),
    ('ET T', 'ET T'): (('ET X', 'ET Y', 'ET Z'), _T),
}
_SPECIAL_CHANNELS = {'LISA A', 'LISA E', 'LISA T', 'ET A', 'ET E', 'ET T'}

DEFAULT_CHUNK = 32


def _gamma(F1, F2, pol):
    if pol in ('t', 'I', 'v'):
        return 5 / (8 * pi) * (F1[0] * jnp.conj(F2[0]) + F1[1] * jnp.conj(F2[1]))
    if pol == 's':
        return 5 / (4 * pi) * F1[0] * jnp.conj(F2[0])
    if pol == 'V':
        return 1j * 5 / (8 * pi) * (F1[0] * jnp.conj(F2[1]) - F1[1] * jnp.conj(F2[0]))
    raise ValueError('Unknown polarization')


@partial(jax.jit, static_argnames=('pol', 'n_grid', 'chunk_size'))
def _overlap_kernel(c_dets, e1_dets, e2_dets, L_dets, weights, f, psi, pol, n_grid, chunk_size):
    '''
    Overlap between two channels, each a linear combination (rows of `weights`)
    of the D detectors described by the stacked arrays c_dets, e1_dets, e2_dets
    (D, 3) and L_dets (D,).
    '''
    theta = jnp.linspace(0, pi, n_grid)
    phi = jnp.linspace(0, 2 * pi, n_grid)
    Theta, Phi = jnp.meshgrid(theta, phi)
    m, n, omega = basis(Theta, Phi, psi)
    components = COMPONENTS[pol]
    geoms = jax.vmap(lambda cd, a, b: detector_geometry(cd, a, b, m, n, omega, components))(
        c_dets, e1_dets, e2_dets)
    sin_theta = jnp.sin(Theta)

    def per_frequency(fk):
        F = jax.vmap(lambda L, g: antenna_pattern(fk, L, g))(L_dets, geoms)
        F1, F2 = jnp.einsum('kd,d...->k...', weights, F)
        integrand = _gamma(F1, F2, pol) * sin_theta
        return jnp.real(jnp.trapezoid(jnp.trapezoid(integrand, theta, axis=1), phi))

    return jax.lax.map(per_frequency, f, batch_size=chunk_size)


def _detector_params(det, shift_angle):
    if isinstance(det, str):
        return detectors.detector(det, shift_angle)[:4]
    if isinstance(det, list) and len(det) == 5:
        c, xA, xB, l, _ = det
        return jnp.asarray(c), jnp.asarray(xA), jnp.asarray(xB), l
    raise ValueError(f"Invalid detector format: {det}")


def overlap(det1, det2, f, pol, psi, shift_angle=None, n_grid=100, chunk_size=DEFAULT_CHUNK):
    '''
    Overlap reduction function between two detectors, as
    gwbird.overlap.Response.overlap (same arguments and conventions).

    Extra parameters:
    - n_grid: int (number of points per angular direction of the sky grid)
    - chunk_size: int (frequencies evaluated together; trades memory for speed)

    Return:
    - overlap: jax.Array (Overlap reduction function between the two detectors)
    '''
    if pol not in COMPONENTS:
        raise ValueError('Unknown polarization')
    name1 = det1[4] if isinstance(det1, list) else det1
    name2 = det2[4] if isinstance(det2, list) else det2

    if (name1, name2) in _SPECIAL:
        names, coeffs = _SPECIAL[(name1, name2)]
        dets = [detectors.detector(d, shift_angle=None)[:4] for d in names]
        weights = np.array([coeffs, coeffs])
    elif name1 in _SPECIAL_CHANNELS or name2 in _SPECIAL_CHANNELS:
        raise ValueError("Put a valid combination of channels")
    else:
        dets = [_detector_params(det1, shift_angle), _detector_params(det2, shift_angle)]
        weights = np.eye(2)

    # jnp.stack (not np.array) keeps the geometry traceable, e.g. for jax.grad in shift_angle
    c_dets, e1_dets, e2_dets, L_dets = (jnp.stack([jnp.asarray(d[i], dtype=float) for d in dets]) for i in range(4))
    return _overlap_kernel(
        c_dets, e1_dets, e2_dets, L_dets,
        jnp.asarray(weights), jnp.asarray(f, dtype=float), psi,
        pol=pol, n_grid=n_grid, chunk_size=chunk_size)


# =============================================================================
# Pulsar timing arrays
# =============================================================================

COMPONENTS_PTA = {'t': (0, 1), 'I': (0, 1), 'v': (2, 3), 's': (4,), 'l': (5,), 'V': (0, 1)}
DEFAULT_PTA_CHUNK = 1


def _trapezoid_weights(x):
    dx = jnp.diff(x)
    return jnp.zeros_like(x).at[:-1].add(dx / 2).at[1:].add(dx / 2)


@partial(jax.jit, static_argnames=('pol', 'n_grid', 'chunk_size'))
def _pta_overlap_matrix(f, p, D, psi, pol, n_grid, chunk_size):
    '''
    Pairwise overlaps gamma_ij(f) of all pulsars at once, shape (nf, N, N).

    For each frequency, gamma_ij = (3/8pi) Re sum_grid W G_i conj(G_j) with
    G_i = F_i(Omega) q_i(f, Omega), q_i = 1 - exp(-2 pi i f D_i (1 + Omega.p_i)/c)
    and W the trapezoid weights times sin(theta). Since the pulsar antenna
    patterns F_i are real, Re(q_i conj(q_j)) F_i F_j = Re(G_i conj(G_j)), i.e. the
    same integrand as gwbird.overlap.Response.overlap_pairwise, but every
    pulsar term is computed once and all pairs come from one matrix product.
    '''
    theta = jnp.linspace(0, pi, n_grid)
    phi = jnp.linspace(0, 2 * pi, n_grid)
    Theta, Phi = jnp.meshgrid(theta, phi)
    m, n, omega = basis(Theta, Phi, psi)
    components = COMPONENTS_PTA[pol]
    F, one_plus = jax.vmap(lambda pp: pulsar_pattern(pp, m, n, omega, components))(p)
    weights = _trapezoid_weights(phi)[:, None] * _trapezoid_weights(theta)[None, :] * jnp.sin(Theta)
    n_pulsar = p.shape[0]

    # same rescaling as gwbird.overlap.Response.overlap_pairwise (f/1e-9, D/1e19, c = 3e8)
    D_scaled = D / 1e19

    def per_frequency(fk):
        fDc = (fk / 1e-9) * D_scaled / 3.0 * 1e2
        q = 1 - jnp.exp(-2j * pi * fDc[:, None, None] * one_plus)
        G = (F * q[:, None]).reshape(n_pulsar, -1)
        Gw = (F * q[:, None] * weights).reshape(n_pulsar, -1)
        return 3 / (8 * pi) * jnp.real(Gw @ jnp.conj(G).T)

    return jax.lax.map(per_frequency, f, batch_size=chunk_size)


def pta_overlap_matrix(f, pol, psi, p=None, D=None, n_grid=200, chunk_size=DEFAULT_PTA_CHUNK):
    '''
    Matrix of pairwise pulsar overlaps gamma_ij(f), shape (nf, N, N), for the
    NANOGrav catalog (or the pulsars given by p (N, 3) and D (N,) in meters).

    Note: with pol='V' the numpy implementation takes the real part of a purely
    imaginary integrand and therefore always returns 0; this returns 0 as well.
    '''
    if pol not in COMPONENTS_PTA:
        raise ValueError('Unknown polarization')
    if p is None or D is None:
        _, p, D = nanograv_pulsars()
    f = jnp.asarray(f, dtype=float)
    if pol == 'V':
        return jnp.zeros((f.shape[0], len(p), len(p)))
    return _pta_overlap_matrix(f, jnp.asarray(p, dtype=float), jnp.asarray(D, dtype=float), psi,
                               pol=pol, n_grid=n_grid, chunk_size=chunk_size)


def overlap_pairwise(f, pi_, pj, Di, Dj, pol, psi, n_grid=200):
    '''Overlap between two pulsars, as gwbird.overlap.Response.overlap_pairwise.'''
    gamma = pta_overlap_matrix(f, pol, psi, p=np.stack([pi_, pj]), D=np.array([Di, Dj]), n_grid=n_grid)
    return gamma[:, 0, 1]


def overlap_PTA(f, pol, psi, n_grid=200, chunk_size=DEFAULT_PTA_CHUNK):
    '''
    Sum of the pairwise overlaps over all pulsar pairs i < j of the NANOGrav
    catalog, as gwbird.overlap.Response.overlap_PTA.
    '''
    gamma = pta_overlap_matrix(f, pol, psi, n_grid=n_grid, chunk_size=chunk_size)
    return 0.5 * (gamma.sum(axis=(1, 2)) - jnp.trace(gamma, axis1=1, axis2=2))
