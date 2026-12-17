"""
Physical parameters for a pentacene:p-terphenyl (Pc:PTP) zero-field maser.

Every number here is taken from a published source, cited inline, so that a
reader can check it. Rates are in s^-1, frequencies in Hz.

Main sources
------------
[Wu2019]  H. Wu, W. Ng, S. Mirkhanov, A. Amirzhan, S. Nitnara, M. Oxborrow,
          "Unraveling the room-temperature spin dynamics of photoexcited
          pentacene in its lowest triplet state at zero field",
          J. Phys. Chem. C 123 (2019).
          -> triplet depopulation rates k_i and spin-lattice rates w_ij
             (zero-field trEPR, 0.1 % Pc:PTP, room temperature).
[Sal2017] E. Salvadori, J. D. Breeze, K.-J. Tan, ..., M. Oxborrow,
          N. McN. Alford, C. W. M. Kay, "Nanosecond time-resolved
          characterization of a pentacene-based room-temperature MASER",
          Sci. Rep. 7, 41836 (2017).
          -> cavity (loaded Q = 4900, f = 1.4493 GHz, coupling k = 0.3),
             fitted Einstein coefficient B, effective inversion decay gamma,
             initial inversion range N0, threshold ~3.2 mJ, peak ~50 uW.
[Oxb2012] M. Oxborrow, J. D. Breeze, N. M. Alford, "Room-temperature
          solid-state maser", Nature 488, 353 (2012).
          -> the original device: ~350 us optical pump pulse.
Populating ratios P_X:P_Y:P_Z = 0.76:0.16:0.08 and ISC yield 0.625 are the
standard values quoted in both [Wu2019] and [Sal2017].
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np


@dataclass(frozen=True)
class TripletParams:
    """Spin dynamics of the pentacene lowest triplet state T1 at zero field."""

    # Zero-field sublevel frequencies relative to Z (Hz) [Wu2019]
    f_XZ: float = 1.450e9
    f_YZ: float = 1.344e9

    # Intersystem-crossing populating probabilities [Wu2019, Sal2017]
    P_X: float = 0.76
    P_Y: float = 0.16
    P_Z: float = 0.08
    isc_yield: float = 0.625

    # Depopulation rates back to S0 (s^-1) [Wu2019, Table 1]
    k_X: float = 2.8e4
    k_Y: float = 0.6e4
    k_Z: float = 0.2e4

    # Spin-lattice relaxation rates (s^-1), w_ij = w_ji at room temp [Wu2019]
    w_XY: float = 0.4e4
    w_XZ: float = 1.1e4
    w_YZ: float = 2.2e4

    def __post_init__(self):
        s = self.P_X + self.P_Y + self.P_Z
        if not np.isclose(s, 1.0):
            raise ValueError(f"populating probabilities must sum to 1 (got {s})")

    @property
    def populating(self) -> np.ndarray:
        return np.array([self.P_X, self.P_Y, self.P_Z])

    @property
    def k(self) -> np.ndarray:
        return np.array([self.k_X, self.k_Y, self.k_Z])

    def relaxation_matrix(self) -> np.ndarray:
        """Linear matrix M such that dN/dt = M @ N for (N_X, N_Y, N_Z)
        with no pumping and no cavity (the 'low-power limit' of [Wu2019])."""
        kX, kY, kZ = self.k
        wXY, wXZ, wYZ = self.w_XY, self.w_XZ, self.w_YZ
        return np.array([
            [-kX - wXY - wXZ, wXY, wXZ],
            [wXY, -kY - wXY - wYZ, wYZ],
            [wXZ, wYZ, -kZ - wXZ - wYZ],
        ])


@dataclass(frozen=True)
class CavityParams:
    """Single-mode microwave resonator (strontium titanate ring in [Sal2017])."""

    f0: float = 1.4493e9        # resonance, tuned to X<->Z transition [Sal2017]
    Q_loaded: float = 4900.0    # loaded quality factor [Sal2017]
    coupling: float = 0.3       # external coupling coefficient k (-5.2 dB) [Sal2017]
    mode_volume: float = 0.25e-6  # magnetic mode volume, m^3 (0.25 cm^3) [Sal2017]
    temperature: float = 295.0  # K

    @property
    def omega(self) -> float:
        return 2 * np.pi * self.f0

    @property
    def kappa(self) -> float:
        """Total photon (energy) decay rate kappa = omega / Q (s^-1).
        For Q = 4900 this gives 1.86e6 s^-1, as quoted in [Sal2017]."""
        return self.omega / self.Q_loaded

    @property
    def kappa_ext(self) -> float:
        """Rate at which photons leave through the output port.
        For coupling coefficient k: kappa_ext = kappa * k / (1 + k)."""
        return self.kappa * self.coupling / (1.0 + self.coupling)


@dataclass(frozen=True)
class GainParams:
    """Spin-photon coupling of the gain medium."""

    # Einstein coefficient of stimulated emission per spin per photon (s^-1).
    # Fitted value 11 +/- 1 x 10^-8 s^-1 in [Sal2017]; their theory gives 11.3e-8.
    B: float = 11e-8
    # Effective decay rate of the X-Z polarisation used in the reduced
    # (two-equation) model of [Sal2017]: 7 +/- 1 x 10^4 s^-1.
    gamma_eff: float = 7e4


@dataclass(frozen=True)
class MaserParams:
    triplet: TripletParams = field(default_factory=TripletParams)
    cavity: CavityParams = field(default_factory=CavityParams)
    gain: GainParams = field(default_factory=GainParams)

    def with_(self, **kw) -> "MaserParams":
        """Return a copy with individual fields changed, e.g.
        p.with_(Q_loaded=2e4, B=5e-8, w_XZ=0)."""
        groups = {"triplet": {}, "cavity": {}, "gain": {}}
        for key, val in kw.items():
            for g in groups:
                if key in getattr(self, g).__dataclass_fields__:
                    groups[g][key] = val
                    break
            else:
                raise KeyError(f"unknown parameter '{key}'")
        return MaserParams(
            triplet=replace(self.triplet, **groups["triplet"]),
            cavity=replace(self.cavity, **groups["cavity"]),
            gain=replace(self.gain, **groups["gain"]),
        )


# Published observations from [Sal2017], used as reproduction targets.
SALVADORI_2017 = {
    "laser_pulse_ns": 5,
    "laser_energy_range_mJ": (0.0, 8.0),
    "threshold_mJ": 3.2,
    "peak_power_max_W": 50e-6,
    "slope_W_per_mJ": 8e-6,
    "N0_range": (4.2e13, 6.6e13),
    "thermal_photons_q0": 4282,
}

DEFAULT = MaserParams()
