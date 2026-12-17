"""
Reproduce every figure and the results table in the README.

    python scripts/make_figures.py          # ~1 minute on a laptop

Figures are written to figures/, numbers to figures/results.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from masersim import (DEFAULT, SALVADORI_2017, simulate, simulate_reduced, flash_for_inversion,
                      LongPulse, lowpower_populations, effective_inversion_decay,
                      cw_threshold_inversion, pulsed_threshold_inversion, thermal_photons,
                      pulse_metrics, numerical_threshold, extrapolated_threshold,
                      EnergyCalibration, fit_pulses)
from masersim.physics import single_spin_coupling, implied_spin_linewidth
from masersim import style

style.apply()
S = style.SERIES
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
p = DEFAULT
us = 1e6
results: dict = {}


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  wrote", name)


# ------------------------------------------------------------------ headline numbers
n_th = thermal_photons(p.cavity.f0, p.cavity.temperature)
dN_cw = cw_threshold_inversion(p)
dN_pulsed = pulsed_threshold_inversion(p)
dN_num = numerical_threshold(p)
gamma_wu = effective_inversion_decay(p)
g_s = single_spin_coupling(p.cavity.omega, p.cavity.mode_volume)
results.update(
    thermal_photons=n_th, kappa=p.cavity.kappa, cw_threshold_inversion=dN_cw,
    pulsed_threshold_analytic=dN_pulsed, pulsed_threshold_numerical=dN_num,
    gamma_eff_from_Wu2019=gamma_wu, gamma_eff_Salvadori2017=p.gain.gamma_eff,
    single_spin_coupling_rad_s=g_s,
    implied_spin_linewidth_Hz=implied_spin_linewidth(p.gain.B, g_s),
)
print(json.dumps({k: f"{v:.4g}" for k, v in results.items()}, indent=1))

# ------------------------------------------------------------------ Fig 1: spin dynamics, no cavity
print("Fig 1")
t = np.linspace(0, 150e-6, 600)
N_exact = lowpower_populations(t, 1.0, p)
r_ode = simulate(flash_for_inversion(1.0, p), p.with_(B=1e-30), t_end=150e-6, n_points=600)
N_ode = r_ode.N / r_ode.N[:, 0].sum()
results["fig1_max_abs_error_ode_vs_expm"] = float(np.abs(N_ode.T - N_exact).max())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for i, (lab, c) in enumerate(zip(["$T_X$", "$T_Y$", "$T_Z$"], S)):
    ax[0].plot(t * us, N_exact[:, i], color=c, label=lab)
    ax[0].plot(t[::30] * us, N_ode[i, ::30], "o", ms=4, mfc="white", mec=c, mew=1.5)
ax[0].set(xlabel="time after flash (µs)", ylabel="sublevel population (per triplet created)",
          title="Triplet sublevels, no cavity")
ax[0].plot([], [], "o", mfc="white", mec=style.MUTED, label="ODE solver")
ax[0].plot([], [], "-", color=style.MUTED, label="exact (matrix exponential)")
ax[0].legend()
dN = N_exact[:, 0] - N_exact[:, 2]
ax[1].plot(t * us, dN / dN[0], color=S[0], label="X–Z inversion, Wu et al. 2019 rates")
ax[1].plot(t * us, np.exp(-p.gain.gamma_eff * t), "--", color=S[1],
           label=f"exp(-γt), γ = {p.gain.gamma_eff:.0e} s⁻¹ (Salvadori 2017 fit)")
ax[1].set(xlabel="time after flash (µs)", ylabel="inversion / initial inversion",
          title=f"Inversion decay: 1/e rate {gamma_wu:.2g} s⁻¹ vs fitted 7e4 s⁻¹")
ax[1].legend()
save(fig, "fig1_triplet_dynamics.png")

# ------------------------------------------------------------------ energy calibration
cal = EnergyCalibration.from_anchors(SALVADORI_2017["threshold_mJ"], dN_num,
                                     8.0, SALVADORI_2017["N0_range"][1])
results["energy_calibration"] = {"N_sat": cal.N_sat, "E_sat_mJ": cal.E_sat}

# ------------------------------------------------------------------ Fig 2: maser pulses vs energy
print("Fig 2")
energies = [4.0, 5.0, 6.0, 7.0, 8.0]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
pulse_table = []
for E, c in zip(energies, S):
    r = simulate(flash_for_inversion(cal(E), p), p, t_end=40e-6)
    m = pulse_metrics(r)
    pulse_table.append(dict(E_mJ=E, dN0=float(cal(E)), peak_uW=m.peak_power * 1e6,
                            delay_us=m.delay * us, fwhm_us=m.fwhm * us, spikes=m.n_spikes))
    ax[0].plot(r.t * us, r.P_out * 1e6, color=c, label=f"{E:.0f} mJ")
ax[0].set(xlabel="time after laser flash (µs)", ylabel="output power (µW)",
          title="Simulated maser pulses after a 5 ns flash")
ax[0].legend(title="laser energy")
Es = np.linspace(3.6, 8, 23)
dl, pk = [], []
for E in Es:
    m = pulse_metrics(simulate(flash_for_inversion(cal(E), p), p, t_end=60e-6, n_points=2500))
    dl.append(m.delay * us)
    pk.append(m.peak_power * 1e6)
ax[1].plot(Es, dl, color=S[0], marker="o", ms=4)
ax[1].set(xlabel="laser energy (mJ)", ylabel="delay to peak (µs)",
          title="Higher energy → shorter delay")
save(fig, "fig2_maser_pulses.png")
results["pulses"] = pulse_table

# ------------------------------------------------------------------ Fig 3: threshold curve
print("Fig 3")
Eg = np.linspace(0.5, 8, 31)
peak_full, peak_red = [], []
for E in Eg:
    peak_full.append(pulse_metrics(simulate(flash_for_inversion(cal(E), p), p, t_end=80e-6,
                                            n_points=2500)).peak_power)
    peak_red.append(pulse_metrics(simulate_reduced(cal(E), p, t_end=80e-6,
                                                   n_points=2500)).peak_power)
peak_full, peak_red = np.array(peak_full), np.array(peak_red)
E_th, slope = extrapolated_threshold(Eg, peak_full)
results.update(extrapolated_threshold_mJ=E_th, slope_uW_per_mJ=slope * 1e6,
               peak_power_8mJ_uW=float(peak_full[-1] * 1e6),
               peak_cavity_power_8mJ_uW=float(peak_full[-1] * 1e6 * (1 + p.cavity.coupling)
                                              / p.cavity.coupling))

fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(Eg, peak_full * 1e6, color=S[0], marker="o", ms=4, label="full model (X, Y, Z + cavity)")
ax.plot(Eg, peak_red * 1e6, "--", color=S[1], label="reduced 2-equation model")
xx = np.linspace(E_th, 8, 10)
ax.plot(xx, slope * (xx - E_th) * 1e6, ":", color=style.MUTED, lw=1.5,
        label=f"linear extrapolation → {E_th:.2f} mJ")
ax.axvline(SALVADORI_2017["threshold_mJ"], color=S[2], lw=1.5)
ax.text(3.3, ax.get_ylim()[1] * 0.97, "measured threshold\n3.2 mJ (Salvadori 2017)",
        fontsize=8, color=style.TEXT, va="top")
ax.set(xlabel="laser pulse energy (mJ)", ylabel="peak output power (µW)",
       title="Masing threshold")
ax.legend(loc="lower right", fontsize=8)
save(fig, "fig3_threshold_curve.png")

# ------------------------------------------------------------------ Fig 4: threshold vs Q
print("Fig 4")
Qs = np.logspace(3, 5, 26)
dNs = np.logspace(12, 14.3, 26)
grid = np.zeros((len(dNs), len(Qs)))
for j, Q in enumerate(Qs):
    pq = p.with_(Q_loaded=Q)
    for i, d in enumerate(dNs):
        grid[i, j] = simulate_reduced(d, pq, t_end=150e-6, n_points=1500).P_out.max()
Q_pts = np.logspace(3, 5, 9)
th_num = [numerical_threshold(p.with_(Q_loaded=Q), model="reduced", t_end=150e-6) for Q in Q_pts]
th_cw = [cw_threshold_inversion(p.with_(Q_loaded=Q)) for Q in Qs]
th_pu = [pulsed_threshold_inversion(p.with_(Q_loaded=Q)) for Q in Qs]
results["threshold_vs_Q"] = {f"{Q:.0f}": float(v) for Q, v in zip(Q_pts, th_num)}

fig, ax = plt.subplots(figsize=(6.8, 4.4))
lev = np.log10(np.clip(grid, 1e-15, None))
cs = ax.pcolormesh(Qs, dNs, lev, cmap=style.SEQ_CMAP, vmin=-9, vmax=lev.max(), shading="auto")
cb = fig.colorbar(cs, ax=ax)
cb.set_label("log₁₀ peak output power (W)")
ax.plot(Qs, th_cw, color=S[1], label="CW threshold κ/B (C = 1)")
ax.plot(Qs, th_pu, "--", color=S[1], label="pulsed threshold (analytic)")
ax.plot(Q_pts, th_num, "o", mfc="white", mec=style.TEXT, mew=1.5, label="pulsed threshold (numerical)")
ax.axvline(p.cavity.Q_loaded, color=style.MUTED, lw=1, ls=":")
ax.text(p.cavity.Q_loaded * 1.08, dNs[1], "Q = 4900\n(STO resonator)", fontsize=8, color=style.MUTED)
ax.set(xscale="log", yscale="log", xlabel="loaded quality factor Q",
       ylabel="initial X–Z inversion ΔN₀", title="How much inversion does each cavity need?")
ax.set_xlim(Qs[0], Qs[-1]); ax.set_ylim(dNs[0], dNs[-1])
ax.legend(loc="upper right", fontsize=8)
ax.grid(False)
save(fig, "fig4_threshold_vs_Q.png")

# ------------------------------------------------------------------ Fig 5: spin-lattice relaxation
print("Fig 5")
mult = np.linspace(0, 3, 7)
fig, ax = plt.subplots(figsize=(6.4, 4))
sl_res = {}
for Q, c in zip([4900, 2e4, 1e5], S):
    th = [numerical_threshold(p.with_(Q_loaded=Q, w_XZ=m * 1.1e4, w_XY=m * 0.4e4, w_YZ=m * 2.2e4))
          for m in mult]
    sl_res[f"{Q:.0f}"] = th
    ax.plot(mult, th, marker="o", ms=4, color=c, label=f"Q = {Q:,.0f}")
ax.set(yscale="log")
ax.axvline(1, color=style.MUTED, lw=1, ls=":")
ax.text(1.04, ax.get_ylim()[1], "Wu et al. 2019\nrates", fontsize=8, color=style.MUTED, va="top")
ax.set( xlabel="spin-lattice rates ÷ room-temperature values (w_ij / w_ij,RT)",
       ylabel="threshold inversion ΔN₀", title="Slower spin-lattice relaxation lowers threshold")
ax.legend()
save(fig, "fig5_spin_lattice.png")
results["threshold_vs_spin_lattice"] = {"multiplier": mult.tolist(), **sl_res}

# ------------------------------------------------------------------ Fig 6: long optical pulse
print("Fig 6")
lp = LongPulse(N_mol=2e15, R=2.0e3, t_on=350e-6)
r = simulate(lp, p, t_end=500e-6, n_points=6000)
fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
env = np.array([lp.envelope(ti) for ti in r.t])
ax[0].fill_between(r.t * us, 0, env * r.N.max() * 1.15, color=S[3], alpha=0.15, lw=0,
                   label="optical pump on")
for i, (lab, c) in enumerate(zip(["$N_X$", "$N_Y$", "$N_Z$"], S)):
    ax[0].plot(r.t * us, r.N[i], color=c, label=lab)
ax[0].plot(r.t * us, r.inversion, color=S[4], lw=1.5, label="$N_X-N_Z$")
ax[0].set(ylabel="population", title="350 µs optical pump (Oxborrow 2012 style, illustrative pump strength)")
ax[0].legend(ncol=5, fontsize=8, loc="upper right")
ax[1].plot(r.t * us, r.P_out * 1e6, color=S[0])
ax[1].set(xlabel="time (µs)", ylabel="output power (µW)")
save(fig, "fig6_long_pulse.png")
m6 = pulse_metrics(r)
results["long_pulse"] = dict(peak_uW=m6.peak_power * 1e6, first_peak_us=m6.delay * us,
                             spikes=m6.n_spikes)

# ------------------------------------------------------------------ Fig 7: fit recovery
print("Fig 7")
rng = np.random.default_rng(1)
fit_E = [4.5, 6.0, 8.0]
traces, truths = [], []
for E in fit_E:
    tr = simulate(flash_for_inversion(cal(E), p), p, t_end=25e-6, n_points=400)
    noisy = tr.P_out + rng.normal(0, 0.03 * tr.P_out.max(), tr.P_out.size)
    traces.append((tr.t, noisy))
    truths.append(tr)
single = fit_pulses(traces[1:2], p, guess_B=8e-8, guess_gamma=4e4, guess_dN0=[5e13])
glob = fit_pulses(traces, p, guess_B=8e-8, guess_gamma=4e4, guess_dN0=[5e13] * 3)
results["fit"] = dict(
    single_trace=dict(B=single.B, B_err=single.stderr_B, gamma=single.gamma,
                      gamma_err=single.stderr_gamma),
    global_3_traces=dict(B=glob.B, B_err=glob.stderr_B, gamma=glob.gamma,
                         gamma_err=glob.stderr_gamma, dN0=glob.dN0.tolist(),
                         dN0_true=[float(cal(E)) for E in fit_E], rms=glob.residual_rms),
    true_B=p.gain.B, gamma_from_Wu2019=gamma_wu)
fig, ax = plt.subplots(figsize=(6.8, 4.2))
pg = p.with_(B=glob.B)
for (t_, P_), E, c, d in zip(traces, fit_E, S, glob.dN0):
    ax.plot(t_ * us, P_ * 1e6, ".", ms=3, color=c, alpha=0.45)
    best = simulate_reduced(d, pg, t_end=25e-6, n_points=800, gamma=glob.gamma)
    ax.plot(best.t * us, best.P_out * 1e6, color=c, label=f"{E:.1f} mJ")
ax.text(0.98, 0.55,
        f"global fit, shared parameters\n"
        f"B = {glob.B*1e8:.1f} ± {glob.stderr_B*1e8:.1f} ×10⁻⁸ s⁻¹ (true 11.0)\n"
        f"γ = {glob.gamma/1e4:.1f} ± {glob.stderr_gamma/1e4:.1f} ×10⁴ s⁻¹\n"
        f"single-trace γ: {single.gamma/1e4:.1f} ± {single.stderr_gamma/1e4:.1f} ×10⁴ s⁻¹",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=style.TEXT)
ax.set(xlabel="time after flash (µs)", ylabel="output power (µW)",
       title="Recovering B and γ from noisy pulses (dots: data, lines: fit)")
ax.legend(title="laser energy", fontsize=8)
save(fig, "fig7_fit_recovery.png")

(FIG / "results.json").write_text(json.dumps(results, indent=2, default=float))
print("done")
