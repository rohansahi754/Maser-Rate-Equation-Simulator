"""
Fit the model to a digitised, published maser pulse.

1. Open the paper's pulse figure (e.g. Salvadori et al., Sci. Rep. 7, 41836,
   2017, open access) in WebPlotDigitizer (https://automeris.io).
2. Export each trace as a CSV with two columns: time_us, power_uW
   (time measured from the laser flash). Save them in data/.
3. Run:
     python scripts/fit_published_pulse.py data/pulse_6mJ.csv data/pulse_8mJ.csv
   Add --shape-only if the paper's power axis is in arbitrary units.

The script fits the Einstein coefficient B and polarisation decay gamma
(shared across traces) plus one initial inversion per trace, prints them
with standard errors, and saves data/fit_result.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from masersim import DEFAULT, fit_pulses, simulate_reduced  # noqa: E402
from masersim import style  # noqa: E402


def load(path):
    d = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    if not np.isfinite(d[0]).all():
        d = d[1:]
    order = np.argsort(d[:, 0])
    return d[order, 0] * 1e-6, d[order, 1] * 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--shape-only", action="store_true",
                    help="normalise each trace to its own peak (arbitrary-unit y axes)")
    a = ap.parse_args()
    traces = [load(f) for f in a.csv]
    p = DEFAULT
    if a.shape_only:
        # put data on the model's scale using a trial run, then fit shape and timing
        ref = simulate_reduced(6e13, p, t_end=40e-6).P_out.max()
        traces = [(t, P / P.max() * ref) for t, P in traces]
    fit = fit_pulses(traces, p, guess_dN0=[6e13] * len(traces))
    print(f"B     = {fit.B:.3e} +/- {fit.stderr_B:.1e} s^-1   (Salvadori 2017: 1.1e-7)")
    print(f"gamma = {fit.gamma:.3e} +/- {fit.stderr_gamma:.1e} s^-1 (Salvadori 2017: 7e4)")
    for f, d, e in zip(a.csv, fit.dN0, fit.stderr_dN0):
        print(f"dN0[{Path(f).name}] = {d:.3e} +/- {e:.1e}")
    print(f"rms residual (fraction of peak) = {fit.residual_rms:.3f}")
    if a.shape_only:
        print("note: shape-only fit -> absolute B and dN0 are not meaningful, only their product")

    style.apply()
    fig, ax = plt.subplots(figsize=(6.4, 4))
    pp = p.with_(B=fit.B)
    for (t, P), d, c, f in zip(traces, fit.dN0, style.SERIES, a.csv):
        ax.plot(t * 1e6, P * 1e6, "o", ms=3, color=c, alpha=0.5)
        r = simulate_reduced(d, pp, t_end=t.max(), gamma=fit.gamma)
        ax.plot(r.t * 1e6, r.P_out * 1e6, color=c, label=Path(f).stem)
    ax.set(xlabel="time after flash (µs)", ylabel="output power (µW)", title="Fit to published pulse")
    ax.legend()
    out = ROOT / "data" / "fit_result.png"
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
