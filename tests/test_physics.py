"""Validation tests: the numerical model must agree with every limit that can
be solved exactly, and with the published numbers it was built from.

Run with:  python -m pytest -q
"""
import numpy as np
import pytest

from masersim import (DEFAULT, simulate, simulate_reduced, flash_for_inversion, Flash,
                      LongPulse, thermal_photons, cw_threshold_inversion,
                      pulsed_threshold_inversion, lowpower_populations,
                      effective_inversion_decay, numerical_threshold, pulse_metrics,
                      EnergyCalibration, fit_pulses)
from masersim.physics import pulsed_gain_exponent

p = DEFAULT


def test_kappa_matches_published_linewidth():
    # [Sal2017]: delta-omega = omega / Q = 1.86 MHz for Q = 4900
    assert p.cavity.kappa == pytest.approx(1.86e6, rel=5e-3)


def test_thermal_photons_match_published_q0():
    # [Sal2017] start from q0 = 4282 thermal photons at 1.4493 GHz
    assert thermal_photons(p.cavity.f0, 298) == pytest.approx(4282, rel=0.01)


def test_no_cavity_limit_matches_matrix_exponential():
    """With the spin-photon coupling switched off the equations are linear and
    the exact solution is exp(Mt) N0. The ODE solver must reproduce it."""
    t_end = 120e-6
    r = simulate(Flash(1e14), p.with_(B=1e-30), t_end=t_end, n_points=200)
    exact = lowpower_populations(r.t, 1e14, p)
    assert np.max(np.abs(r.N.T - exact)) / 1e14 < 1e-5


def test_total_triplets_conserved_without_decay():
    """With k_i = 0 spin-lattice relaxation and stimulated emission only move
    spins between sublevels, so N_X + N_Y + N_Z is conserved exactly."""
    pp = p.with_(k_X=0.0, k_Y=0.0, k_Z=0.0)
    r = simulate(Flash(1.2e14), pp, t_end=30e-6)
    total = r.N.sum(axis=0)
    assert np.max(np.abs(total / total[0] - 1)) < 1e-6


def test_energy_bookkeeping_photons_vs_inversion():
    """Lossless cavity, no spin decay: every photon created removes one X spin
    and adds one Z spin, so q - q0 = (dN0 - dN)/2 (spontaneous term aside)."""
    pp = p.with_(k_X=0.0, k_Y=0.0, k_Z=0.0, w_XY=0.0, w_XZ=0.0, w_YZ=0.0, Q_loaded=1e12)
    r = simulate(Flash(1e14), pp, t_end=5e-6, include_spontaneous=False)
    lhs = r.q - r.q[0]
    rhs = (r.inversion[0] - r.inversion) / 2
    assert np.allclose(lhs, rhs, rtol=1e-4, atol=1e-3 * rhs.max())


def test_below_threshold_only_amplifies_thermal_noise():
    """Below threshold (cooperativity C < 1) there is no maser pulse, but the
    cavity is a regenerative amplifier of its own thermal noise: the photon
    number can never exceed the steady state n_th / (1 - C)."""
    C = 0.8
    r = simulate(flash_for_inversion(C * cw_threshold_inversion(p), p), p, t_end=30e-6)
    n_th = r.q[0]
    assert r.q.max() <= n_th / (1 - C) * 1.01
    assert r.q.max() > 1.5 * n_th          # some gain does happen
    assert not pulse_metrics(r).masing


def test_numerical_threshold_matches_analytic_reduced():
    """Closed-form pulsed threshold vs root-finding on the reduced ODE."""
    a = pulsed_threshold_inversion(p)
    n = numerical_threshold(p, model="reduced")
    assert n == pytest.approx(a, rel=0.02)


def test_threshold_falls_with_Q():
    th = [cw_threshold_inversion(p.with_(Q_loaded=Q)) for Q in (1e3, 1e4, 1e5)]
    assert th[0] > th[1] > th[2]
    assert th[0] / th[1] == pytest.approx(10, rel=1e-9)


def test_gain_exponent_properties():
    assert pulsed_gain_exponent(0.5 * cw_threshold_inversion(p), p) == 0.0
    g = [pulsed_gain_exponent(x * cw_threshold_inversion(p), p) for x in (1.5, 2, 4)]
    assert g[0] < g[1] < g[2]


def test_wu_rates_consistent_with_salvadori_gamma():
    """Independent check between two papers: the inversion decay implied by the
    [Wu2019] sublevel rates should be close to the gamma = (7 +/- 1)e4 s^-1
    that [Sal2017] fitted to maser pulses."""
    assert 5e4 < effective_inversion_decay(p) < 8e4


def test_higher_pump_gives_earlier_bigger_pulse():
    """Published trend [Sal2017]: more laser energy -> shorter delay, larger peak."""
    m = [pulse_metrics(simulate(flash_for_inversion(d, p), p, t_end=40e-6)) for d in (5e13, 6.6e13)]
    assert m[1].delay < m[0].delay
    assert m[1].peak_power > m[0].peak_power


def test_full_and_reduced_models_agree_roughly():
    d = 6e13
    a = pulse_metrics(simulate(flash_for_inversion(d, p), p, t_end=40e-6))
    b = pulse_metrics(simulate_reduced(d, p, t_end=40e-6))
    assert a.delay == pytest.approx(b.delay, rel=0.15)
    assert a.peak_power == pytest.approx(b.peak_power, rel=0.4)


def test_long_pulse_respects_molecule_number():
    lp = LongPulse(N_mol=1e15, R=5e3, t_on=200e-6)
    r = simulate(lp, p, t_end=250e-6, n_points=1000)
    assert r.N.sum(axis=0).max() <= 1e15 * 1.0001
    assert (r.N > -1e6).all()


def test_energy_calibration_hits_anchors():
    cal = EnergyCalibration.from_anchors(3.2, 4.2e13, 8.0, 6.6e13)
    assert cal(3.2) == pytest.approx(4.2e13, rel=1e-9)
    assert cal(8.0) == pytest.approx(6.6e13, rel=1e-9)


def test_fit_recovers_known_parameters():
    truth_B, truth_g = 9e-8, 5e4
    pp = p.with_(B=truth_B)
    traces = []
    rng = np.random.default_rng(0)
    for d in (5.5e13, 7e13):
        r = simulate_reduced(d, pp, t_end=25e-6, n_points=300, gamma=truth_g)
        traces.append((r.t, r.P_out + rng.normal(0, 0.01 * r.P_out.max(), r.t.size)))
    fit = fit_pulses(traces, p, guess_B=12e-8, guess_gamma=8e4, guess_dN0=[5e13, 5e13])
    assert fit.B == pytest.approx(truth_B, rel=0.03)
    assert fit.gamma == pytest.approx(truth_g, rel=0.1)
    assert fit.dN0 == pytest.approx([5.5e13, 7e13], rel=0.03)
