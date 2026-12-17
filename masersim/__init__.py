"""masersim: rate-equation simulator for the pentacene:p-terphenyl room-temperature maser."""
from .parameters import MaserParams, TripletParams, CavityParams, GainParams, DEFAULT, SALVADORI_2017
from .model import Flash, LongPulse, simulate, simulate_reduced, flash_for_inversion, MaserResult
from .physics import (thermal_photons, cw_threshold_inversion, pulsed_threshold_inversion,
                      effective_inversion_decay, lowpower_populations, cooperativity)
from .analysis import (pulse_metrics, numerical_threshold, extrapolated_threshold,
                       EnergyCalibration, fit_pulse, fit_pulses)

__version__ = "1.0.0"
