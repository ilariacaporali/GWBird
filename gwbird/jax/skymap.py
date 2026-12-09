"""Antenna pattern functions in JAX (same conventions as gwbird.skymap)."""

import jax.numpy as jnp
from jax.numpy import pi

from gwbird.utils import c

# Polarization components returned by gwbird.skymap.AngularPatternFunction.F:
# 0 plus, 1 cross, 2 x, 3 y, 4 breathing, 5 longitudinal
COMPONENTS = {'t': (0, 1), 'I': (0, 1), 'V': (0, 1), 'v': (2, 3), 's': (4,)}


def basis(theta, phi, psi):
    '''
    Orthonormal basis (m, n, Omega) for incoming direction (theta, phi) and
    polarization angle psi, as in gwbird.skymap.Basis.m_n_Omega_basis.

    Returns three arrays of shape (3, *theta.shape).
    '''
    ct, st = jnp.cos(theta), jnp.sin(theta)
    cp, sp = jnp.cos(phi), jnp.sin(phi)
    u = jnp.stack([cp * ct, sp * ct, -st])
    v = jnp.stack([-sp, cp, jnp.zeros_like(theta)])
    omega = jnp.stack([cp * st, sp * st, ct])
    m = jnp.cos(psi) * u + jnp.sin(psi) * v
    n = -jnp.sin(psi) * u + jnp.cos(psi) * v
    return m, n, omega


def arm_projections(e, m, n, omega, components):
    '''
    Contraction e_i e_j eps^{ij} of the arm unit vector e with the polarization
    tensors of gwbird.skymap.PolarizationTensors.e_pol, written in terms of the
    projections of e on the basis vectors (no 3x3 tensors on the sky grid).
    '''
    a = jnp.tensordot(e, m, axes=1)
    b = jnp.tensordot(e, n, axes=1)
    w = jnp.tensordot(e, omega, axes=1)
    all_components = (
        lambda: a * a - b * b,
        lambda: 2 * a * b,
        lambda: 2 * a * w,
        lambda: 2 * b * w,
        lambda: a * a + b * b,
        lambda: w * w,
    )
    return jnp.stack([all_components[k]() for k in components])


def transfer_function(f, L, omega_dot_e):
    '''
    Single-arm transfer function, as gwbird.skymap.TransferFunction.transfer_function,
    for a scalar frequency f.
    '''
    x = f * L / c
    return 0.5 * (
        jnp.sinc(x * (1 - omega_dot_e)) * jnp.exp(-1j * pi * x * (3 + omega_dot_e))
        + jnp.sinc(x * (1 + omega_dot_e)) * jnp.exp(-1j * pi * x * (1 + omega_dot_e))
    )


def detector_geometry(c_det, e1, e2, m, n, omega, components):
    '''Frequency-independent ingredients of the antenna pattern of one detector.'''
    return dict(
        proj1=arm_projections(e1, m, n, omega, components),
        proj2=arm_projections(e2, m, n, omega, components),
        omega_e1=jnp.tensordot(e1, omega, axes=1),
        omega_e2=jnp.tensordot(e2, omega, axes=1),
        omega_c=jnp.tensordot(c_det, omega, axes=1),
    )


def pulsar_pattern(p, m, n, omega, components):
    '''
    Antenna pattern of a pulsar in direction p (real, frequency independent), as
    gwbird.skymap.AngularPatternFunction.F_pulsar. Returns the selected
    components, shape (n_components, *grid), and 1 + Omega.p, shape grid.
    '''
    one_plus = 1 + jnp.tensordot(p, omega, axes=1)
    return 0.5 * arm_projections(p, m, n, omega, components) / one_plus, one_plus


def antenna_pattern(f, L, geom):
    '''
    Antenna pattern F of one detector at a scalar frequency f, for the selected
    polarization components. Shape (n_components, *grid).
    '''
    tr1 = transfer_function(f, L, geom['omega_e1'])
    tr2 = transfer_function(f, L, geom['omega_e2'])
    exp_c = jnp.exp(-2j * pi * f / c * geom['omega_c'])
    return 0.5 * exp_c * (tr1 * geom['proj1'] - tr2 * geom['proj2'])
