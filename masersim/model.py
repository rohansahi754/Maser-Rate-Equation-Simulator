"""
Rate-equation models of the pentacene:p-terphenyl maser.

Full model (four populations + one cavity mode)
------------------------------------------------
Triplet sublevels X, Y, Z (zero field, X-Z at 1.45 GHz) and photon number q:

  dN_X/dt = P_X G(t) - k_X N_X - w_XY (N_X - N_Y) - w_XZ (N_X - N_Z) - S
  dN_Y/dt = P_Y G(t) - k_Y N_Y - w_XY (N_Y - N_X) - w_YZ (N_Y - N_Z)
  dN_Z/dt = P_Z G(t) - k_Z N_Z - w_XZ (N_Z - N_X) - w_YZ (N_Z - N_Y) + S
  dq/dt   = S - kappa (q - n_th)

  S = B [ (q + 1) N_X - q N_Z ]     net stimulated + spontaneous emission

G(t) is the rate at which triplets are created by the optical pump
(intersystem crossing from S1, which is fast and adiabatically eliminated).
Spin-lattice relaxation is symmetric (w_ij = w_ji) because h f << k_B T.
The cavity relaxes towards its thermal photon number n_th (~4300 at 295 K),
which is what seeds the maser pulse.

Numerics: q spans ~4e3 to ~1e13, so the solver integrates ln(q) and
populations scaled by the threshold inversion kappa/B. A stiff, adaptive
solver (LSODA) with tight tolerances is used.

Reduced model (two equations, Lotka-Volterra-like, as in [Sal2017])
-------------------------------------------------------------------
  d(dN)/dt = -gamma dN - 2 B q dN
  dq/dt    =  B q dN - kappa (q - n_th)
dN = N_X - N_Z is the 'prey', q the 'predator'. The factor 2 is because each
emitted photon moves one spin from X to Z, changing dN by 2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.constants import hbar
from scipy.integrate import solve_ivp

from .parameters import MaserParams, DEFAULT
from .physics import thermal_photons, cw_threshold_inversion


# ======================================================================= pumps
@dataclass(frozen=True)
class Flash:
    """Nanosecond laser flash: instantaneous creation of N_T0 triplets,
    distributed P_X : P_Y : P_Z among the sublevels (as in [Sal2017])."""
    N_T0: float

    def initial(self, p: MaserParams) -> np.ndarray:
        return self.N_T0 * p.triplet.populating

    def rate(self, t: float, N: np.ndarray, p: MaserParams) -> float:
        return 0.0

    t_off: float = 0.0


@dataclass(frozen=True)
class LongPulse:
    """Quasi-continuous optical pump of duration t_on (e.g. ~350 us in [Oxb2012]).
    Each ground-state molecule is excited at rate R (s^-1); a fraction isc_yield
    crosses to the triplet. Molecules return to S0 at rates k_i.
    N_mol = number of pentacene molecules in the pumped, mode-coupled volume."""
    N_mol: float
    R: float
    t_on: float = 350e-6
    rise: float = 5e-6

    def initial(self, p: MaserParams) -> np.ndarray:
        return np.zeros(3)

    def envelope(self, t: float) -> float:
        # smooth (differentiable) top-hat so the adaptive solver is happy
        s = self.rise
        return 0.25 * (1 + np.tanh(t / s)) * (1 + np.tanh((self.t_on - t) / s))

    def rate(self, t: float, N: np.ndarray, p: MaserParams) -> float:
        N_S0 = max(self.N_mol - N.sum(), 0.0)
        return p.triplet.isc_yield * self.R * self.envelope(t) * N_S0

    @property
    def t_off(self) -> float:
        return self.t_on


# ===================================================================== results
@dataclass
class MaserResult:
    t: np.ndarray
    N: np.ndarray          # shape (3, len(t)): N_X, N_Y, N_Z
    q: np.ndarray
    params: MaserParams
    model: str

    @property
    def inversion(self) -> np.ndarray:
        return self.N[0] - self.N[2]

    @property
    def P_out(self) -> np.ndarray:
        """Microwave power leaving the output port (W)."""
        c = self.params.cavity
        return hbar * c.omega * c.kappa_ext * self.q

    @property
    def P_cavity(self) -> np.ndarray:
        """Total power leaving the cavity mode, all loss channels (W)."""
        c = self.params.cavity
        return hbar * c.omega * c.kappa * self.q


# ================================================================ full model
def simulate(pump, p: MaserParams = DEFAULT, t_end: float = 60e-6,
             n_points: int = 4000, rtol: float = 1e-8,
             include_spontaneous: bool = True) -> MaserResult:
    """Integrate the full four-population + cavity rate equations."""
    tr, cav, B = p.triplet, p.cavity, p.gain.B
    kappa = cav.kappa
    n_th = thermal_photons(cav.f0, cav.temperature)
    Ns = cw_threshold_inversion(p)          # population scale
    M = tr.relaxation_matrix()
    Pvec = tr.populating
    spont = 1.0 if include_spontaneous else 0.0

    def rhs(t, y):
        N = y[:3] * Ns
        q = np.exp(y[3])
        G = pump.rate(t, N, p)
        S = B * ((q + spont) * N[0] - q * N[2])
        dN = M @ N + Pvec * G
        dN[0] -= S
        dN[2] += S
        dlnq = S / q - kappa * (1.0 - n_th / q)
        return np.concatenate([dN / Ns, [dlnq]])

    y0 = np.concatenate([pump.initial(p) / Ns, [np.log(n_th)]])
    t_eval = np.linspace(0, t_end, n_points)
    # make sure the solver steps carefully through pump on/off edges
    max_step = t_end / 2000
    sol = solve_ivp(rhs, (0, t_end), y0, method="LSODA", t_eval=t_eval,
                    rtol=rtol, atol=1e-10, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    return MaserResult(sol.t, sol.y[:3] * Ns, np.exp(sol.y[3]), p, "full")


# ============================================================= reduced model
def simulate_reduced(dN0: float, p: MaserParams = DEFAULT, t_end: float = 60e-6,
                     n_points: int = 4000, depletion: float = 2.0,
                     gamma: float | None = None) -> MaserResult:
    """Two-equation predator-prey model after a flash creating inversion dN0."""
    cav, B = p.cavity, p.gain.B
    gamma = p.gain.gamma_eff if gamma is None else gamma
    kappa = cav.kappa
    n_th = thermal_photons(cav.f0, cav.temperature)
    Ns = cw_threshold_inversion(p)

    def rhs(t, y):
        dN = y[0] * Ns
        q = np.exp(y[1])
        ddN = -gamma * dN - depletion * B * q * dN
        dlnq = B * dN - kappa * (1 - n_th / q)
        return [ddN / Ns, dlnq]

    t_eval = np.linspace(0, t_end, n_points)
    sol = solve_ivp(rhs, (0, t_end), [dN0 / Ns, np.log(n_th)], method="LSODA",
                    t_eval=t_eval, rtol=1e-9, atol=1e-12, max_step=t_end / 2000)
    if not sol.success:
        raise RuntimeError(sol.message)
    dN = sol.y[0] * Ns
    # represent as N_X = dN, N_Y = N_Z = 0 so MaserResult.inversion works
    N = np.vstack([dN, np.zeros_like(dN), np.zeros_like(dN)])
    return MaserResult(sol.t, N, np.exp(sol.y[1]), p, "reduced")


def flash_for_inversion(dN0: float, p: MaserParams = DEFAULT) -> Flash:
    """Flash that produces an initial X-Z inversion dN0 (N_T0 = dN0/(P_X-P_Z))."""
    tr = p.triplet
    return Flash(dN0 / (tr.P_X - tr.P_Z))
