"""Power-law sensitivity curves in JAX (same API and results as gwbird.pls)."""

import jax
import jax.numpy as jnp
from jax.numpy import pi

from gwbird.jax import detectors
from gwbird.jax.detectors import LISA_noise_AET
from gwbird.jax.overlap import overlap, pta_overlap_matrix
from gwbird.utils import H0, h

YEAR = 365 * 24 * 3600


@jax.jit
def _pls_from_omega_eff(f, omega_eff, fref, snr, Tobs, beta):
    '''
    Power-law sensitivity: for every slope beta, the amplitude reaching the SNR
    threshold, then the envelope over beta (as the beta loops in gwbird.pls).
    '''
    ratio = (f / fref)[None, :] ** beta[:, None]
    integral = jnp.trapezoid((ratio / omega_eff) ** 2, f, axis=1)
    omega_beta = snr / jnp.sqrt(2 * Tobs * YEAR) / jnp.sqrt(integral)
    return jnp.max(omega_beta[:, None] * ratio, axis=0)


def _omega_eff_from_S(f, S_eff):
    return 10 * pi**2 / (3 * H0**2 / h**2) * f**3 * S_eff


def _omega_eff(f, orf, Ni, Nj):
    return _omega_eff_from_S(f, jnp.sqrt(Ni * Nj) / jnp.abs(orf))


def _interp_psd(f, det, f_psd, psd):
    if f_psd is None and psd is None:
        f_psd, psd = detectors.detector_Pn(det)
    return jnp.interp(f, jnp.asarray(f_psd), jnp.asarray(psd))


def _network_pls(f, fref, snr, Tobs, beta, orfs, psds):
    pls = jnp.stack([
        _pls_from_omega_eff(f, _omega_eff(f, orf, psd, psd), fref, snr, Tobs, beta)
        for orf, psd in zip(orfs, psds)
    ])
    return jnp.sum(1 / pls**2, axis=0) ** (-0.5)


def PLS(det1, det2, f, fref, pol, snr, Tobs, psi, shift_angle=False, fI=None, PnI=None, fJ=None, PnJ=None,
        beta=None):
    '''
    Power-law sensitivity of a pair of detectors or of the 'LISA' / 'ET triangular'
    networks (det2='Network'), as gwbird.pls.PLS (same arguments and conventions).

    Extra parameter:
    - beta: array_like (power-law slopes; default 1000 values in [-40, 40] as gwbird.pls)
    '''
    beta = jnp.linspace(-40, 40, 1000) if beta is None else jnp.asarray(beta, dtype=float)
    f = jnp.asarray(f, dtype=float)

    if det1 == 'ET triangular' and det2 == 'Network':
        psd = _interp_psd(f, 'ET X', fI, PnI)
        orfs = [overlap(ch, ch, f, pol, psi) for ch in ('ET A', 'ET E', 'ET T')]
        return _network_pls(f, fref, snr, Tobs, beta, orfs, [psd] * 3)

    if det1 == 'LISA' and det2 == 'Network':
        psds = [LISA_noise_AET(f, ch) for ch in ('A', 'E', 'T')]
        orfs = [overlap(ch, ch, f, pol, psi) for ch in ('LISA A', 'LISA E', 'LISA T')]
        return _network_pls(f, fref, snr, Tobs, beta, orfs, psds)

    if isinstance(det1, (str, list)) and isinstance(det2, (str, list)):
        Ni = _interp_psd(f, det1, fI, PnI)
        Nj = _interp_psd(f, det2, fJ, PnJ)
        orf = overlap(det1, det2, f, pol, psi, shift_angle)
        return _pls_from_omega_eff(f, _omega_eff(f, orf, Ni, Nj), fref, snr, Tobs, beta)

    raise ValueError('Unknown detectors or networks')


def PLS_2pol(det1, det2, det3, f, fref, pol, snr, Tobs, psi, shift_angle=None, fI=None, PnI=None, fJ=None,
             PnJ=None, fK=None, PnK=None, beta=None):
    '''
    Power-law sensitivity of a network of three detectors to the vector or scalar
    contribution in the presence of a tensor one, as gwbird.pls.PLS_2pol (same
    arguments and conventions).
    '''
    beta = jnp.linspace(-40, 40, 1000) if beta is None else jnp.asarray(beta, dtype=float)
    f = jnp.asarray(f, dtype=float)
    Ni = _interp_psd(f, det1, fI, PnI)
    Nj = _interp_psd(f, det2, fJ, PnJ)
    Nk = _interp_psd(f, det3, fK, PnK)

    orf_12_t = overlap(det1, det2, f, 't', psi, shift_angle)
    orf_13_x = overlap(det1, det3, f, pol, psi, shift_angle)
    orf_13_t = overlap(det1, det3, f, 't', psi, shift_angle)
    orf_12_x = overlap(det1, det2, f, pol, psi, shift_angle)

    S_eff = ((orf_12_t * orf_13_x - orf_13_t * orf_12_x)**2
             / (orf_12_t**2 * Ni * Nk + orf_13_t**2 * Ni * Nj))**(-0.5)
    return _pls_from_omega_eff(f, _omega_eff_from_S(f, S_eff), fref, snr, Tobs, beta)


def PLS_3pol(det1, det2, det3, f, fref, pol, snr, Tobs, psi, shift_angle=None, fI=None, PnI=None, fJ=None,
             PnJ=None, fK=None, PnK=None, beta=None):
    '''
    Power-law sensitivity of a network of three detectors to the tensor, vector
    or scalar contribution when all three are present, as gwbird.pls.PLS_3pol
    (same arguments and conventions).
    '''
    if pol not in ('t', 'v', 's'):
        raise ValueError('Unknown polarization')
    beta = jnp.linspace(-40, 40, 1000) if beta is None else jnp.asarray(beta, dtype=float)
    f = jnp.asarray(f, dtype=float)
    Ni = _interp_psd(f, det1, fI, PnI)
    Nj = _interp_psd(f, det2, fJ, PnJ)
    Nk = _interp_psd(f, det3, fK, PnK)

    orf = {p: (overlap(det1, det2, f, p, psi, shift_angle),
               overlap(det2, det3, f, p, psi, shift_angle),
               overlap(det1, det3, f, p, psi, shift_angle)) for p in ('t', 'v', 's')}
    (t12, t23, t31), (v12, v23, v31), (s12, s23, s31) = orf['t'], orf['v'], orf['s']

    orfIJK = t12 * (s23 * v31 - s31 * v23) + t23 * (s31 * v12 - s12 * v31) + t31 * (s12 * v23 - s23 * v12)
    a = {
        't': (s23 * v31 - s31 * v23, s31 * v12 - s12 * v31, s12 * v23 - s23 * v12),
        'v': (s23 * t31 - s31 * t23, s31 * t12 - s12 * t31, s12 * t23 - s23 * t12),
        's': (t23 * v31 - t31 * v23, t31 * v12 - t12 * v31, t12 * v23 - t23 * v12),
    }
    a_1, a_2, a_3 = a[pol]

    den = a_1**2 * Ni * Nk + a_2**2 * Ni * Nj + a_3**2 * Nj * Nk
    S_eff = (orfIJK**2 / den)**(-0.5)
    return _pls_from_omega_eff(f, _omega_eff_from_S(f, S_eff), fref, snr, Tobs, beta)


def PLS_PTA(f, snr, Tobs, pol, psi, beta=None):
    '''
    Power-law sensitivity of the NANOGrav pulsar timing array, as gwbird.pls.PLS_PTA.

    Extra parameter:
    - beta: array_like (power-law slopes; default 50 values in [-8, 8] as gwbird.pls)
    '''
    beta = jnp.linspace(-8, 8, 50) if beta is None else jnp.asarray(beta, dtype=float)
    f = jnp.asarray(f, dtype=float)

    Pn = 2 * (100e-9) ** 2 * YEAR / 20
    Sn = jnp.where(f >= 1 / (YEAR * Tobs), Pn * 12 * pi**2 * f**2, 1.0)

    gamma = pta_overlap_matrix(f, pol, psi)
    pairs_sq = 0.5 * (jnp.sum(gamma**2, axis=(1, 2)) - jnp.sum(jnp.diagonal(gamma, axis1=1, axis2=2) ** 2, axis=1))
    omega_eff = 2 * pi**2 * f**3 / jnp.sqrt(pairs_sq / (Sn * Sn)) / (3 * (H0 / h) ** 2)
    return _pls_from_omega_eff(f, omega_eff, 1e-8, snr, Tobs, beta)
