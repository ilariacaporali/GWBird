"""Detector geometry and noise curves in JAX (same conventions as gwbird.detectors).

Geometry and the analytic LISA noise are written in jax.numpy, so they can be
differentiated (e.g. the overlap with respect to the ET L2 orientation). The
tabulated PSDs (text files) and the NANOGrav catalog (PINT parsing) are file
input, read through gwbird.detectors and returned as JAX arrays.
"""

from functools import lru_cache

import jax.numpy as jnp
from jax.numpy import pi, sin, cos, sqrt

from gwbird import detectors as _np_detectors
from gwbird.utils import REarth


# =============================================================================
# Rotations
# =============================================================================

def rot_axis(vector, angle, axis):
    '''Rotate a vector around an axis by an angle (radians), as gwbird.detectors.Rotations.rot_axis.'''
    axis = axis / jnp.linalg.norm(axis)
    return cos(angle) * vector + sin(angle) * jnp.cross(axis, vector) \
        + (1 - cos(angle)) * jnp.dot(axis, vector) * axis


def rot_angle(vec1, vec2):
    '''Angle between two vectors, as gwbird.detectors.Rotations.rot_angle.'''
    return jnp.arccos(jnp.clip(jnp.dot(vec1, vec2) / (jnp.linalg.norm(vec1) * jnp.linalg.norm(vec2)), -1.0, 1.0))


def find_perp(vec1, vec2):
    '''Vector perpendicular to two vectors, as gwbird.detectors.Rotations.find_perp.'''
    return jnp.cross(vec1, vec2)


# =============================================================================
# Observatories: each returns (c, xA, xB, l, name) as gwbird.detectors.Observatories
# =============================================================================

def LIGO_hanford():  # Mentasti et al. 2023 https://arxiv.org/pdf/2304.06640 Appendix D, figure 8
    c = jnp.array([-0.33827472, -0.60015338, 0.72483525]) * REarth
    xA = jnp.array([-0.22389266154, 0.79983062746, 0.55690487831])
    xB = jnp.array([-0.91397818574, 0.02609403989, -0.40492342125])
    return c, xA, xB, 4e3, "LIGO Hanford"


def LIGO_livingston():
    c = jnp.array([-0.01163537, -0.8609929, 0.50848387]) * REarth
    xA = jnp.array([-0.95457412153, -0.14158077340, -0.26218911324])
    xB = jnp.array([0.29774156894, -0.48791033647, -0.82054461286])
    return c, xA, xB, 4e3, "LIGO Livingston"


def Virgo():
    c = jnp.array([0.71166465, 0.13195706, 0.69001505]) * REarth
    xA = jnp.array([-0.701, 0.201, 0.684])
    xB = jnp.array([-0.0485, -0.971, 0.236])
    return c, xA, xB, 3e3, "Virgo"


def KAGRA():
    c = jnp.array([-0.59149285, 0.54570304, 0.59358605]) * REarth
    xA = jnp.array([-0.390, -0.838, 0.382])
    xB = jnp.array([0.706, -0.00580, 0.709])
    return c, xA, xB, 3e3, "KAGRA"


def CE():  # Cosmic Explorer at the LIGO Hanford site
    c, xA, xB, _, _ = LIGO_hanford()
    return c, xA, xB, 4e4, "Cosmic Explorer"


def ET_arms():
    l = 1e4
    c = jnp.array([0.751, 0.125, 0.649]) * REarth
    d1 = jnp.array([-0.640, -0.106, 0.761])
    d2 = jnp.array([0.178, 0.908, -0.381])
    d3 = jnp.array([0.462, -0.801, -0.381])
    d = l / 2 / cos(pi / 6)
    v1, v2, v3 = c + d1 * d, c + d2 * d, c + d3 * d
    arm1, arm2, arm3 = v2 - v1, v3 - v2, v1 - v3
    arm1, arm2, arm3 = (a / jnp.linalg.norm(a) for a in (arm1, arm2, arm3))
    return v1, v2, v3, arm1, arm2, arm3, l


def ET_X():
    v1, v2, v3, arm1, arm2, arm3, l = ET_arms()
    return v1, arm1, -arm3, l, "ET X"


def ET_Y():
    v1, v2, v3, arm1, arm2, arm3, l = ET_arms()
    return v2, arm2, -arm1, l, "ET Y"


def ET_Z():
    v1, v2, v3, arm1, arm2, arm3, l = ET_arms()
    return v3, arm3, -arm2, l, "ET Z"


def ET_L_sardinia():  # Branchesi et al 2023 https://arxiv.org/pdf/2303.15923
    c = jnp.array([0.7499728, 0.12438134, 0.64966921]) * REarth
    xA = jnp.array([-0.639881, -0.106494, 0.761506])
    xB = rot_axis(xA, pi / 2, c)
    return c, xA, xB, 1.5e4, "ET L-shaped Sardinia"


def ET_L_netherlands(shift_angle=None):
    '''
    ET L-shaped detector in the Netherlands, with its arms rotated by shift_angle
    (radians) relative to the Sardinia detector. None/False means no rotation;
    the rotation is always applied (by 0 in that case) so that the result is
    differentiable with respect to shift_angle.
    '''
    c1, xA1, xB1, l, _ = ET_L_sardinia()
    c2 = jnp.array([0.62969256, 0.06530073, 0.77409502]) * REarth
    angle = 0.0 if shift_angle is None or shift_angle is False else shift_angle
    xA2_int = rot_axis(xA1, angle, c1)
    xB2_int = rot_axis(xB1, angle, c1)
    beta = rot_angle(c1, c2)
    rot_ax = find_perp(c1, c2)
    return c2, rot_axis(xA2_int, beta, rot_ax), rot_axis(xB2_int, beta, rot_ax), l, "ET L-shaped Netherlands"


def LISA_arms():
    l = 2.5e9
    xA = jnp.array([0., 0., 0.])
    xB = jnp.array([1 / 2., sqrt(3) / 2, 0.])
    xC = jnp.array([-1 / 2, sqrt(3) / 2, 0.])
    return xA, xB, xC, xB - xA, xC - xA, xB - xC, l


def LISA_X():
    xA, xB, xC, lBA, lCA, lBC, l = LISA_arms()
    return xA * l, lBA, lCA, l, "LISA X"


def LISA_Y():
    xA, xB, xC, lBA, lCA, lBC, l = LISA_arms()
    return xB * l, -lBC, -lBA, l, "LISA Y"


def LISA_Z():
    xA, xB, xC, lBA, lCA, lBC, l = LISA_arms()
    return xC * l, -lCA, lBC, l, "LISA Z"


_OBSERVATORIES = {
    "LIGO H": LIGO_hanford,
    "LIGO L": LIGO_livingston,
    "Virgo": Virgo,
    "KAGRA": KAGRA,
    "CE": CE,
    "ET X": ET_X,
    "ET Y": ET_Y,
    "ET Z": ET_Z,
    "ET L1": ET_L_sardinia,
    "LISA X": LISA_X,
    "LISA Y": LISA_Y,
    "LISA Z": LISA_Z,
}


def detector(det_name, shift_angle=None, c=None, xA=None, xB=None, l=None, name=None):
    '''
    Coordinates (c, xA, xB, l, name) of a detector, as gwbird.detectors.detector.
    Custom detectors are given through c, xA, xB, l, name.
    '''
    if det_name == "ET L2":
        return ET_L_netherlands(shift_angle)
    if det_name in _OBSERVATORIES:
        return _OBSERVATORIES[det_name]()
    if c is not None and xA is not None and xB is not None and l is not None and name is not None:
        return jnp.asarray(c), jnp.asarray(xA), jnp.asarray(xB), l, name
    raise ValueError(f"Detector '{det_name}' not found")


def available_detectors():
    '''List of available detectors, as gwbird.detectors.available_detectors.'''
    return _np_detectors.available_detectors()


# =============================================================================
# Noise curves
# =============================================================================

def detector_Pn(det_name):
    '''Tabulated PSD of a detector (read from the gwbird.psd files): f, PSD as JAX arrays.'''
    f, Pn = _np_detectors.detector_Pn(det_name)
    return jnp.asarray(f), jnp.asarray(Pn)


def LISA_noise_AET(f, channel):
    '''
    LISA noise in the A, E, T channels, as gwbird.detectors.LISA_noise_AET
    (Bartolo et al. 2022, https://arxiv.org/abs/2201.08782, eqs. B.14-B.15).
    '''
    L = 2.5 * 1e9
    c = 3 * 1e8
    P = 15
    A = 3
    pm = 1e-12
    fm = 1e-15
    f_star = c / (2 * pi * L)
    x = f / f_star

    if channel in ('A', 'E'):
        return 0.5 * (2 + cos(x)) * P**2 / L**2 * pm**2 * (1 + (0.002 / f)**4) + \
            2 * (1 + cos(x) + cos(x)**2) * A**2 / L**2 * fm**2 * (1 + (0.0004 / f)**2) \
            * (1 + (f / (8 * 1e-3))**4) * ((1 / (2 * pi * f))**4)
    if channel == 'T':
        return (1 - cos(x)) * P**2 / L**2 * pm**2 * (1 + (0.002 / f)**4) + \
            2 * (1 - cos(x))**2 * A**2 / L**2 * fm**2 * (1 + (0.0004 / f)**2) \
            * (1 + (f / 0.008)**4) * ((1 / (2 * pi * f))**4)
    raise ValueError('Unknown channel')


# =============================================================================
# Pulsar timing arrays
# =============================================================================

@lru_cache(maxsize=1)
def get_NANOGrav_pulsars():
    '''
    NANOGrav catalog from gwbird.detectors.get_NANOGrav_pulsars, parsed once per
    session (the PINT parsing of the .par files takes seconds to tens of
    seconds; the distance sampling uses a fixed seed, so the result is
    deterministic).

    Return: N_pulsar, pulsar_xyz (N, 3), distances (N,) in meters
    '''
    return _np_detectors.get_NANOGrav_pulsars()
