"""Anisotropic response and sensitivity in JAX (same API as gwbird.anisotropy).

Differences from the numpy implementation, by design:

- LISA/ET A, E, T channels are built by rotating the response amplitudes of the
  three real arms X, Y, Z pointwise on the sky (as for the monopole in
  gwbird.overlap), then projecting on Y_lm. Since the rotation coefficients do not
  depend on the sky direction, R_lm^{AB} = sum_{d,d'} W_Ad W_Bd' R_lm^{dd'} exactly
  for every l, m: the rotation commutes with the multipole projection, it only
  avoids the cancellation of large X/Y/Z terms in the T channel at low frequency.
- The numpy code derives the AET responses from R_lm^{XX} and R_lm^{XY} only, using
  phases from the 120-degree symmetry of the triangle around the z axis. Here every
  channel is computed directly from X, Y, Z, so no symmetry assumption is needed
  (relevant for ET, whose triangle is not perpendicular to the Earth's axis).
"""

from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.special as jss
import numpy as np
from jax.numpy import pi

from gwbird.jax import detectors
from gwbird.jax.detectors import LISA_noise_AET, get_NANOGrav_pulsars as nanograv_pulsars
from gwbird.jax.overlap import COMPONENTS_PTA, _A, _E, _T, _detector_params, _gamma, _trapezoid_weights
from gwbird.jax.pls import YEAR, _pls_from_omega_eff
from gwbird.jax.skymap import COMPONENTS, antenna_pattern, basis, detector_geometry, pulsar_pattern
from gwbird.utils import H0, h

DEFAULT_CHUNK = 32
DEFAULT_PTA_CHUNK = 1
_AET_COEFFS = {'A': _A, 'E': _E, 'T': _T}


def _ylm(ell, Theta, Phi):
    '''Spherical harmonics Y_lm(Theta, Phi) for m = -l..l, shape (2l+1, *Theta.shape).'''
    t, p = Theta.ravel(), Phi.ravel()
    n = jnp.full(t.shape, ell)
    return jnp.stack([jss.sph_harm_y(n, jnp.full(t.shape, m), t, p, n_max=ell).reshape(Theta.shape)
                      for m in range(-ell, ell + 1)])


# =============================================================================
# Detectors
# =============================================================================

@partial(jax.jit, static_argnames=('ell', 'pol', 'n_grid', 'chunk_size'))
def _rellm_kernel(c_dets, e1_dets, e2_dets, L_dets, weights, f, psi, ell, pol, n_grid, chunk_size):
    '''
    R_lm(f) for two channels, each a linear combination (rows of `weights`) of the
    detectors c_dets, e1_dets, e2_dets (D, 3), L_dets (D,). Shape (nf, 2l+1).
    '''
    theta = jnp.linspace(0, pi, n_grid)
    phi = jnp.linspace(0, 2 * pi, n_grid)
    Theta, Phi = jnp.meshgrid(theta, phi)
    m, n, omega = basis(Theta, Phi, psi)
    geoms = jax.vmap(lambda cd, a, b: detector_geometry(cd, a, b, m, n, omega, COMPONENTS[pol]))(
        c_dets, e1_dets, e2_dets)
    w = _trapezoid_weights(phi)[:, None] * _trapezoid_weights(theta)[None, :] * jnp.sin(Theta) * jnp.sqrt(4 * pi)
    wy = _ylm(ell, Theta, Phi) * w

    def per_frequency(fk):
        F = jax.vmap(lambda L, g: antenna_pattern(fk, L, g))(L_dets, geoms)
        F1, F2 = jnp.einsum('kd,d...->k...', weights, F)
        return jnp.einsum('mab,ab->m', wy, _gamma(F1, F2, pol))

    return jax.lax.map(per_frequency, f, batch_size=chunk_size)


def _aet_channel(det):
    if isinstance(det, str):
        for net in ('LISA', 'ET'):
            for ch in 'AET':
                if det == f'{net} {ch}':
                    return net, ch
    return None


def R_ellm(ell, det1, det2, f, pol, psi, shift_angle=False, n_grid=100, chunk_size=DEFAULT_CHUNK):
    '''
    Multipole coefficients R_lm(f) of the anisotropic response, m = -l..l,
    shape (nf, 2l+1). Same detectors and conventions as R_ell; for LISA/ET
    channels any pair of A, E, T of the same network is allowed.
    '''
    if pol not in COMPONENTS:
        raise ValueError('Unknown polarization')
    a1, a2 = _aet_channel(det1), _aet_channel(det2)
    if a1 and a2:
        if a1[0] != a2[0]:
            raise ValueError('Put a valid combination of channels')
        dets = [detectors.detector(f'{a1[0]} {arm}')[:4] for arm in 'XYZ']
        weights = np.array([_AET_COEFFS[a1[1]], _AET_COEFFS[a2[1]]])
    elif a1 or a2:
        raise ValueError('Put a valid combination of channels')
    else:
        dets = [_detector_params(det1, shift_angle), _detector_params(det2, shift_angle)]
        weights = np.eye(2)

    c_dets, e1_dets, e2_dets, L_dets = (jnp.stack([jnp.asarray(d[i], dtype=float) for d in dets]) for i in range(4))
    return _rellm_kernel(c_dets, e1_dets, e2_dets, L_dets, jnp.asarray(weights), jnp.asarray(f, dtype=float), psi,
                         ell=ell, pol=pol, n_grid=n_grid, chunk_size=chunk_size)


def R_ell(ell, det1, det2, f, pol, psi, shift_angle=False, n_grid=100, chunk_size=DEFAULT_CHUNK):
    '''
    Angular response R_l(f) = sqrt(sum_m |R_lm(f)|^2), as
    gwbird.anisotropy.AngularResponse.R_ell (same arguments). For LISA/ET channels
    (e.g. 'LISA A', 'LISA T') see the module docstring.
    '''
    rlm = R_ellm(ell, det1, det2, f, pol, psi, shift_angle, n_grid, chunk_size)
    return jnp.sqrt(jnp.sum(jnp.abs(rlm) ** 2, axis=1))


# =============================================================================
# Pulsar timing arrays
# =============================================================================

@partial(jax.jit, static_argnames=('ell', 'pol', 'n_grid', 'chunk_size'))
def _pta_rellm_matrix(f, p, D, psi, ell, pol, n_grid, chunk_size):
    '''
    R_lm^{ij}(f) for all pulsar pairs, shape (nf, 2l+1, N, N). For each frequency
    and m, a matrix product G diag(W Y_lm) G^H with G_i = F_i q_i (see
    gwbird.jax.overlap.pta_overlap_matrix); the pulsar terms are complex here, as
    in gwbird.anisotropy.AngularResponse.R_ell_pairwise.
    '''
    eps = 1e-8  # same grid as the numpy implementation
    theta = jnp.linspace(eps, pi - eps, n_grid)
    phi = jnp.linspace(eps, 2 * pi - eps, n_grid)
    Theta, Phi = jnp.meshgrid(theta, phi)
    m, n, omega = basis(Theta, Phi, psi)
    F, one_plus = jax.vmap(lambda pp: pulsar_pattern(pp, m, n, omega, COMPONENTS_PTA[pol]))(p)
    w = (_trapezoid_weights(phi)[:, None] * _trapezoid_weights(theta)[None, :] * jnp.sin(Theta)
         * jnp.sqrt(4 * pi) * 3 / (8 * pi))
    wy = _ylm(ell, Theta, Phi) * w
    n_pulsar = p.shape[0]
    D_scaled = D / 1e19

    def gram(A, B, weight):
        return (A * weight).reshape(n_pulsar, -1) @ jnp.conj(B).reshape(n_pulsar, -1).T

    def per_frequency(fk):
        fDc = (fk / 1e-9) * D_scaled / 3.0 * 1e2
        q = 1 - jnp.exp(-2j * pi * fDc[:, None, None] * one_plus)
        G = F * q[:, None]
        if pol == 'V':
            return jnp.stack([1j * (gram(G[:, 0], G[:, 1], wy[k]) - gram(G[:, 1], G[:, 0], wy[k]))
                              for k in range(2 * ell + 1)])
        return jnp.stack([gram(G, G, wy[k]) for k in range(2 * ell + 1)])

    return jax.lax.map(per_frequency, f, batch_size=chunk_size)


def pta_rell_matrix(ell, f, pol, psi, p=None, D=None, n_grid=200, chunk_size=DEFAULT_PTA_CHUNK):
    '''
    Angular responses R_l^{ij}(f) of all pulsar pairs, shape (nf, N, N), for the
    NANOGrav catalog (or the pulsars given by p (N, 3) and D (N,) in meters).
    '''
    if pol not in COMPONENTS_PTA:
        raise ValueError('Unknown polarization')
    if p is None or D is None:
        _, p, D = nanograv_pulsars()
    rlm = _pta_rellm_matrix(jnp.asarray(f, dtype=float), jnp.asarray(p, dtype=float), jnp.asarray(D, dtype=float),
                            psi, ell=ell, pol=pol, n_grid=n_grid, chunk_size=chunk_size)
    return jnp.sqrt(jnp.sum(jnp.abs(rlm) ** 2, axis=1))


def R_ell_pairwise(ell, f, pi_, pj, Di, Dj, pol, psi, n_grid=200):
    '''Angular response of a pair of pulsars, as gwbird.anisotropy.AngularResponse.R_ell_pairwise.'''
    return pta_rell_matrix(ell, f, pol, psi, p=np.stack([pi_, pj]), D=np.array([Di, Dj]), n_grid=n_grid)[:, 0, 1]


def R_ell_PTA(ell, f, pol, psi, n_grid=200, chunk_size=DEFAULT_PTA_CHUNK):
    '''Sum over pulsar pairs i < j of R_l^{ij}(f), as gwbird.anisotropy.AngularResponse.R_ell_PTA.'''
    R = pta_rell_matrix(ell, f, pol, psi, n_grid=n_grid, chunk_size=chunk_size)
    return 0.5 * (R.sum(axis=(1, 2)) - jnp.trace(R, axis1=1, axis2=2))


# =============================================================================
# Sensitivity
# =============================================================================

def APLS_ell(det1, det2, ell, f, pol, psi, fref, snr, Tobs, Cl, shift_angle=None, fI=None, PnI=None, fJ=None,
             PnJ=None, beta=None):
    '''
    Power-law sensitivity to the multipole l, as
    gwbird.anisotropy.Sensitivity_ell.APLS_ell (same arguments; det1='LISA' or
    'ET' with det2='Network' for the AET networks).
    '''
    beta = jnp.linspace(-40, 40, 1000) if beta is None else jnp.asarray(beta, dtype=float)
    f = jnp.asarray(f, dtype=float)

    def omega_eff(R, Pi, Pj):
        return 10 * pi**2 / (3 * (H0 / h)**2) * f**3 * jnp.sqrt(Pi * Pj) / R / jnp.sqrt(Cl)

    if det1 in ('LISA', 'ET'):
        channels = ('A', 'E', 'T')
        if det1 == 'LISA':
            psd = {ch: LISA_noise_AET(f, ch) for ch in channels}
        else:
            fx, px = detectors.detector_Pn('ET X')
            psd = {ch: jnp.interp(f, fx, px) for ch in channels}
        if ell == 0:
            pairs = [(ch, ch) for ch in channels]
        elif ell % 2 == 0:
            pairs = [(c1, c2) for c1 in channels for c2 in channels if c1 <= c2]
        else:
            pairs = [(c1, c2) for c1 in channels for c2 in channels if c1 < c2]
        pls = jnp.stack([
            _pls_from_omega_eff(f, omega_eff(R_ell(ell, f'{det1} {c1}', f'{det1} {c2}', f, pol, psi, shift_angle),
                                             psd[c1], psd[c2]), fref, snr, Tobs, beta)
            for c1, c2 in pairs])
        return jnp.sum(1 / pls**2, axis=0) ** (-0.5)

    if fI is not None and PnI is not None and fJ is not None and PnJ is not None:
        Pni, Pnj = jnp.interp(f, fI, PnI), jnp.interp(f, fJ, PnJ)
    else:
        fi, pi_ = detectors.detector_Pn(det1)
        fj, pj_ = detectors.detector_Pn(det2)
        Pni, Pnj = jnp.interp(f, fi, pi_), jnp.interp(f, fj, pj_)
    R = R_ell(ell, det1, det2, f, pol, psi, shift_angle)
    return _pls_from_omega_eff(f, omega_eff(R, Pni, Pnj), fref, snr, Tobs, beta)


def APLS_ell_PTA(ell, f, snr, Tobs, Cl, pol, psi, beta=None):
    '''
    Power-law sensitivity of the NANOGrav pulsars to the multipole l, as
    gwbird.anisotropy.Sensitivity_ell.APLS_ell_PTA.
    '''
    beta = jnp.linspace(-8, 8, 50) if beta is None else jnp.asarray(beta, dtype=float)
    f = jnp.asarray(f, dtype=float)
    Pn = 2 * (100e-9) ** 2 * YEAR / 20
    Sn = jnp.where(f >= 1 / (YEAR * Tobs), Pn * 12 * pi**2 * f**2, 1.0)
    R = pta_rell_matrix(ell, f, pol, psi)
    pairs_sq = 0.5 * (jnp.sum(R**2, axis=(1, 2)) - jnp.sum(jnp.diagonal(R, axis1=1, axis2=2) ** 2, axis=1))
    omega_eff = 2 * pi**2 * f**3 / jnp.sqrt(pairs_sq / (Sn * Sn)) / (3 * (H0 / h) ** 2)
    return _pls_from_omega_eff(f, omega_eff / jnp.sqrt(Cl), 1e-8, snr, Tobs, beta)
