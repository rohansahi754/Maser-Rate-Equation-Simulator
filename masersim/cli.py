"""Command-line interface.

Examples
--------
  python -m masersim flash --inversion 6e13
  python -m masersim flash --inversion 6e13 --Q 20000 --plot
  python -m masersim threshold --Q 4900
  python -m masersim threshold --Q 20000 --w-scale 0.5
"""
from __future__ import annotations

import argparse

from .parameters import DEFAULT
from .model import simulate, flash_for_inversion
from .analysis import pulse_metrics, numerical_threshold
from .physics import cw_threshold_inversion, pulsed_threshold_inversion, thermal_photons


def _params(a):
    s = a.w_scale
    return DEFAULT.with_(Q_loaded=a.Q, B=a.B, w_XY=0.4e4 * s, w_XZ=1.1e4 * s, w_YZ=2.2e4 * s)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="masersim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("flash", "threshold"):
        s = sub.add_parser(name)
        s.add_argument("--Q", type=float, default=DEFAULT.cavity.Q_loaded, help="loaded Q")
        s.add_argument("--B", type=float, default=DEFAULT.gain.B, help="Einstein B (s^-1)")
        s.add_argument("--w-scale", type=float, default=1.0,
                       help="multiply all spin-lattice rates by this factor")
        if name == "flash":
            s.add_argument("--inversion", type=float, default=6e13, help="initial N_X - N_Z")
            s.add_argument("--t-end", type=float, default=40e-6)
            s.add_argument("--plot", action="store_true")
    a = ap.parse_args(argv)
    p = _params(a)

    if a.cmd == "threshold":
        print(f"Q = {p.cavity.Q_loaded:.0f}, kappa = {p.cavity.kappa:.3g} s^-1, "
              f"thermal photons = {thermal_photons(p.cavity.f0, p.cavity.temperature):.0f}")
        print(f"CW threshold inversion (C = 1):        {cw_threshold_inversion(p):.3e}")
        print(f"pulsed threshold, analytic (reduced):  {pulsed_threshold_inversion(p):.3e}")
        print(f"pulsed threshold, numerical (full):    {numerical_threshold(p):.3e}")
        return

    r = simulate(flash_for_inversion(a.inversion, p), p, t_end=a.t_end)
    m = pulse_metrics(r)
    if not m.masing:
        print("Below threshold: no maser pulse.")
    else:
        print(f"peak output power : {m.peak_power*1e6:.3f} uW")
        print(f"delay to peak     : {m.delay*1e6:.2f} us")
        print(f"rise time 10-90 % : {m.rise_10_90*1e6:.2f} us")
        print(f"FWHM              : {m.fwhm*1e6:.2f} us")
        print(f"pulse energy      : {m.energy*1e12:.2f} pJ")
    if a.plot:
        import matplotlib.pyplot as plt
        from . import style
        style.apply()
        plt.plot(r.t * 1e6, r.P_out * 1e6)
        plt.xlabel("time after flash (µs)")
        plt.ylabel("output power (µW)")
        plt.show()


if __name__ == "__main__":
    main()
