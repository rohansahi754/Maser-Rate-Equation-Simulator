"""
Pulse metrics, threshold searches, parameter sweeps and fitting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.signal import find_peaks

from .parameters import MaserParams, DEFAULT
from .model import simulate, simulate_reduced, flash_for_inversion, MaserResult
from .physics import pulsed_threshold_inversion


# ============================================================== pulse metrics
@dataclass
class PulseMetrics:
    peak_power: float      # W (output port)
    delay: float           # s, flash -> peak
    rise_10_90: float      # s
    fwhm: float            # s
    n_spikes: int          # relaxation-oscillation spikes above 5 % of peak
    energy: float          # J, output-port pulse energy
    masing: bool


def pulse_metrics(r: MaserResult, masing_factor: float = 100.0) -> PulseMetrics:
    """Characterise a maser output pulse. 'masing' means the photon number
    rose to more than masing_factor times its thermal starting value."""
    P = r.P_out
    t = r.t
    i = int(np.argmax(P))
    Pk = P[i]
    masing = r.q[i] > masing_factor * r.q[0]
    if not masing:
        return PulseMetrics(Pk, np.nan, np.nan, np.nan, 0, np.trapezoid(P, t), False)

    def crossing(level, before=True):
        idx = np.arange(i + 1) if before else np.arange(i, len(P))
        seg = P[idx] - level
        if before:
            j = np.where(seg < 0)[0]
            if len(j) == 0:
                return t[0]
            j = idx[j[-1]]
        else:
            j = np.where(seg < 0)[0]
            if len(j) == 0:
                return t[-1]
            j = idx[j[0]] - 1
        # linear interpolation between j and j+1
        return t[j] + (level - P[j]) * (t[j + 1] - t[j]) / (P[j + 1] - P[j])

    rise = crossing(0.9 * Pk) - crossing(0.1 * Pk)
    fwhm = crossing(0.5 * Pk, before=False) - crossing(0.5 * Pk)
    peaks, _ = find_peaks(P, height=0.05 * Pk, prominence=0.02 * Pk)
    return PulseMetrics(Pk, t[i], rise, fwhm, len(peaks), np.trapezoid(P, t), True)


# ============================================================== threshold
def numerical_threshold(p: MaserParams = DEFAULT, model: str = "full",
                        fraction: float = 0.01, t_end: float = 100e-6) -> float:
    """Smallest initial inversion dN0 for which the flash-pumped maser fires,
    defined (as in physics.pulsed_threshold_inversion) as the peak photon
    number reaching `fraction` of the photons the inversion could release
    (dN0/2). Found by root-finding on the full ODE solution."""
    def f(dN0):
        r = (simulate(flash_for_inversion(dN0, p), p, t_end=t_end, n_points=1500)
             if model == "full" else simulate_reduced(dN0, p, t_end=t_end, n_points=1500))
        return np.log(r.q.max() / (fraction * dN0 / 2))
    guess = pulsed_threshold_inversion(p, fraction=fraction)
    lo, hi = 0.3 * guess, 4.0 * guess
    return brentq(f, lo, hi, xtol=1e-4 * lo)


def extrapolated_threshold(x: np.ndarray, peak: np.ndarray, frac: float = 0.25):
    """Experimentalist's threshold: fit a straight line to the top part of a
    peak-power vs pump curve and extrapolate to zero output.
    Returns (threshold, slope)."""
    m = peak > frac * peak.max()
    slope, icpt = np.polyfit(x[m], peak[m], 1)
    return -icpt / slope, slope


# ============================================================== laser energy
@dataclass(frozen=True)
class EnergyCalibration:
    """Maps laser pulse energy (mJ) to initial X-Z inversion, allowing for
    saturation (ground-state bleaching) of pentacene absorption:
        dN0(E) = N_sat * (1 - exp(-E / E_sat))."""
    N_sat: float
    E_sat: float

    def __call__(self, E_mJ):
        return self.N_sat * (1 - np.exp(-np.asarray(E_mJ) / self.E_sat))

    @classmethod
    def from_anchors(cls, E1, N1, E2, N2):
        """Solve for (N_sat, E_sat) from two (energy, inversion) anchor points."""
        ratio = N2 / N1
        if np.isclose(ratio, E2 / E1):
            raise ValueError("anchors are linear; saturation not identifiable")
        g = lambda Es: (1 - np.exp(-E2 / Es)) / (1 - np.exp(-E1 / Es)) - ratio
        Es = brentq(g, 1e-3, 1e4)
        return cls(N1 / (1 - np.exp(-E1 / Es)), Es)


# ============================================================== fitting
@dataclass
class FitResult:
    B: float
    gamma: float
    dN0: np.ndarray        # one initial inversion per trace
    residual_rms: float
    stderr_B: float
    stderr_gamma: float
    stderr_dN0: np.ndarray


def fit_pulses(traces, p: MaserParams = DEFAULT, guess_B: float = 11e-8,
               guess_gamma: float = 7e4, guess_dN0=None) -> FitResult:
    """Global least-squares fit of the reduced model to one or more measured
    output-power traces [(t, P), ...] taken at different pump energies.

    B and gamma are shared by every trace; each trace has its own dN0.
    Sharing parameters across pump energies is what makes gamma well
    determined: one trace alone constrains B*dN0 and kappa well but gamma
    only weakly. Parameters are fitted in log space (they span decades).
    Times must be measured from the laser flash."""
    traces = [(np.asarray(t, float), np.asarray(P, float)) for t, P in traces]
    n = len(traces)
    if guess_dN0 is None:
        guess_dN0 = [5e13] * n
    x0 = np.log(np.r_[guess_B, guess_gamma, guess_dN0])
    scale = max(P.max() for _, P in traces)

    def resid(x):
        B, g = np.exp(x[0]), np.exp(x[1])
        pp = p.with_(B=B)
        out = []
        for (t, P), ln_dN0 in zip(traces, x[2:]):
            r = simulate_reduced(np.exp(ln_dN0), pp, t_end=t.max(), n_points=2000, gamma=g)
            out.append((np.interp(t, r.t, r.P_out) - P) / scale)
        return np.concatenate(out)

    sol = least_squares(resid, x0, x_scale=0.1, diff_step=1e-4)
    dof = max(sol.fun.size - x0.size, 1)
    s2 = (sol.fun**2).sum() / dof
    try:
        se = np.sqrt(np.diag(np.linalg.inv(sol.jac.T @ sol.jac) * s2))
    except np.linalg.LinAlgError:
        se = np.full(x0.size, np.nan)
    v = np.exp(sol.x)
    return FitResult(v[0], v[1], v[2:], float(np.sqrt(np.mean(sol.fun**2))),
                     v[0] * se[0], v[1] * se[1], v[2:] * se[2:])


def fit_pulse(t, P, p: MaserParams = DEFAULT, **kw) -> FitResult:
    """Single-trace convenience wrapper around fit_pulses."""
    return fit_pulses([(t, P)], p, **kw)
