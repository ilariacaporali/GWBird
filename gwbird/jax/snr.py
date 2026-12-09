"""Signal-to-noise ratio in JAX (same API and results as gwbird.snr)."""

import jax.numpy as jnp
from jax.numpy import pi

from gwbird.jax import detectors
from gwbird.jax.overlap import overlap, pta_overlap_matrix
from gwbird.utils import H0

YEAR = 365 * 24 * 3600


def SNR(Tobs, f, gw_params, detectors_list, pol, psi, shift_angle=None, gw_spectrum_func=None):
    '''
    Signal-to-noise ratio of a GW background for a list of detectors, the LISA
    network (['LISA']) or the NANOGrav pulsars (['pulsars']), as gwbird.snr.SNR
    (same arguments and conventions).

    - gw_params: [log10A_gw, n_gw, fref] for a power law, or None to use gw_spectrum_func
    - gw_spectrum_func: callable Omega_GW(f); it receives a JAX array, so writing it
      with jax.numpy keeps the SNR differentiable in its parameters
    '''
    f = jnp.asarray(f, dtype=float)

    if callable(gw_spectrum_func):
        omega_gw = jnp.asarray(gw_spectrum_func(f))
    else:
        logA_gw, n_gw, fref = gw_params
        omega_gw = 10**logA_gw * (f / fref) ** n_gw

    Tobs = Tobs * YEAR

    if len(detectors_list) == 1 and detectors_list[0].upper() == "LISA":
        total_integral = 0.0
        for channel in ('A', 'E', 'T'):
            orf = overlap(f'LISA {channel}', f'LISA {channel}', f, pol, psi)
            noise = detectors.LISA_noise_AET(f, channel)
            total_integral += jnp.trapezoid((omega_gw * orf) ** 2 / (f ** 6 * noise ** 2), f)
        return 3 * H0**2 / (10 * pi**2) * jnp.sqrt(2 * total_integral * Tobs)

    if len(detectors_list) == 1 and detectors_list[0].lower() == "pulsars":
        Pn = 2 * (100e-9) ** 2 * YEAR / 20
        Sn = jnp.where(f >= 8e-9, Pn * 12 * pi**2 * f**2, 1.0)
        gamma = pta_overlap_matrix(f, pol, psi)
        pairs_sq = 0.5 * (jnp.sum(gamma**2, axis=(1, 2))
                          - jnp.sum(jnp.diagonal(gamma, axis1=1, axis2=2) ** 2, axis=1))
        total_integral = jnp.trapezoid(pairs_sq * omega_gw**2 / (f ** 6 * Sn**2), f)
        return 3 * H0**2 / (2 * pi**2) * jnp.sqrt(2 * total_integral * Tobs)

    total_integral = 0.0
    for i in range(len(detectors_list)):
        for j in range(i + 1, len(detectors_list)):
            det1, det2 = detectors_list[i], detectors_list[j]
            sa = shift_angle if "ET L2" in (det1, det2) else None
            orf = overlap(det1, det2, f, pol, psi, sa)
            fI, PnI = detectors.detector_Pn(det1)
            fJ, PnJ = detectors.detector_Pn(det2)
            Ni = jnp.interp(f, fI, PnI)
            Nj = jnp.interp(f, fJ, PnJ)
            total_integral += jnp.trapezoid((orf * omega_gw) ** 2 / f ** 6 / (Ni * Nj), f)

    return jnp.real(3 * H0**2 / (10 * pi**2) * jnp.sqrt(2 * total_integral * Tobs))
