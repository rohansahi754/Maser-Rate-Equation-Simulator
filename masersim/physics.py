"""
Closed-form physics used to check the numerical model.

Everything here is analytic, so it gives an independent cross-check of the
ODE solver (the same idea as validating a Lindblad solver against the
analytic Bloch equations).
"""
from __future__ import annotations

import numpy as np
from scipy.constants import hbar, h, k as k_B, mu_0, physical_constants
from scipy.linalg import expm
from scipy.optimize import brentq

from .parameters import MaserParams, DEFAULT

GAMMA_E = physical_constants["electron gyromag. ratio"][0]  # rad s^-1 T^-1


# ---------------------------------------------------------------- cavity
def thermal_photons(f: float, T: float) -> float:
    """Bose-Einstein occupation of a mode at frequency f and temperature T.
    At 1.45 GHz and room temperature this is ~4300, which matches the
    q0 = 4282 initial photon number used in [Sal2017]."""
    return 1.0 / np.expm1(h * f / (k_B * T))


def vacuum_field(omega: float, V: float) -> float:
    """RMS vacuum (zero-point) magnetic field of a mode of volume V (T)."""
    return np.sqrt(mu_0 * hbar * omega / (2 * V))


def single_spin_coupling(omega: float, V: float, matrix_element: float = 1.0) -> float:
    """Single-spin coupling g_s (rad/s). For the zero-field triplet states,
    |<X|S_y|Z>| = 1, so the X<->Z transition couples with matrix element 1."""
    return GAMMA_E * vacuum_field(omega, V) * matrix_element


def einstein_B(g_s: float, spin_linewidth_fwhm_hz: float) -> float:
    """Stimulated emission rate per spin per photon for a Lorentzian spin line
    much wider than g_s: B = 4 g_s^2 / Gamma, Gamma = 2*pi*FWHM (rad/s)."""
    return 4 * g_s**2 / (2 * np.pi * spin_linewidth_fwhm_hz)


def implied_spin_linewidth(B: float, g_s: float) -> float:
    """Invert einstein_B: the spin linewidth (Hz, FWHM) implied by a measured B."""
    return 4 * g_s**2 / (2 * np.pi * B)


# ---------------------------------------------------------------- triplet
def lowpower_populations(t: np.ndarray, N_T0: float, p: MaserParams = DEFAULT) -> np.ndarray:
    """Exact solution of the cavity-free rate equations (dN/dt = M N) after an
    instantaneous flash creating N_T0 triplets. Returns array (len(t), 3)."""
    M = p.triplet.relaxation_matrix()
    N0 = N_T0 * p.triplet.populating
    return np.array([expm(M * ti) @ N0 for ti in np.atleast_1d(t)])


def effective_inversion_decay(p: MaserParams = DEFAULT, t_max: float = 200e-6) -> float:
    """1/e decay rate of the X-Z inversion predicted from the [Wu2019] rates
    alone. Compared with the gamma = 7e4 s^-1 that [Sal2017] fitted
    phenomenologically to maser pulses."""
    t = np.linspace(0, t_max, 4001)
    N = lowpower_populations(t, 1.0, p)
    dN = N[:, 0] - N[:, 2]
    t_e = t[np.argmax(dN < dN[0] / np.e)]
    return 1.0 / t_e


# ---------------------------------------------------------------- threshold
def cw_threshold_inversion(p: MaserParams = DEFAULT) -> float:
    """Steady-state threshold: gain B*dN equals cavity loss kappa,
    so dN_th = kappa / B. (Equivalent to cooperativity C = 1.)"""
    return p.cavity.kappa / p.gain.B


def cooperativity(dN: float, p: MaserParams = DEFAULT) -> float:
    return p.gain.B * dN / p.cavity.kappa


def pulsed_gain_exponent(dN0: float, p: MaserParams = DEFAULT, gamma: float | None = None) -> float:
    """Maximum number of e-folds the cavity field can grow by after a flash,
    if the inversion decays as dN0 exp(-gamma t) and is not yet depleted:

        G = integral (B dN(t) - kappa) dt  over the window where it is > 0
          = (kappa/gamma) * (x - 1 - ln x),   x = B dN0 / kappa.
    """
    gamma = p.gain.gamma_eff if gamma is None else gamma
    x = cooperativity(dN0, p)
    if x <= 1:
        return 0.0
    return p.cavity.kappa / gamma * (x - 1 - np.log(x))


def pulsed_threshold_inversion(p: MaserParams = DEFAULT, gamma: float | None = None,
                               fraction: float = 0.01) -> float:
    """Inversion needed for a flash-pumped maser pulse to appear: the field
    must grow from thermal noise (n_th photons) until it holds a given
    fraction of the stored energy (fraction * dN0/2 photons) before the
    gain window closes:

        G(dN0) = ln( fraction * dN0 / (2 n_th) ).
    """
    n_th = thermal_photons(p.cavity.f0, p.cavity.temperature)
    f = lambda dN: pulsed_gain_exponent(dN, p, gamma) - np.log(fraction * dN / (2 * n_th))
    lo = cw_threshold_inversion(p) * 1.0001
    return brentq(f, lo, lo * 1e3)
