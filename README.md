# Maser Rate-Equation Simulator

Rate-equation model of the pentacene:p-terphenyl room-temperature maser. It tracks the populations of the three zero-field triplet sublevels (X, Y, Z) and the cavity photon number under optical pumping, with spin-lattice relaxation and a finite cavity Q. It finds the masing threshold analytically and numerically and reproduces the published nanosecond-pumped maser pulse of Salvadori et al. (Sci. Rep. 2017). Every input parameter comes from the literature: nothing in the physics is tuned by hand.

This is a direct follow-on from my [Qubit Decoherence Simulator](https://github.com/rohansahi754/Qubit-Decoherence-Simulator). That project modelled how T1 (spin-lattice / energy relaxation) and T2 (dephasing) destroy a single qubit's state. Here the same relaxation processes act on an ensemble of about 10¹³ molecular spins, and the question changes: can the spin polarisation be turned into coherent microwave emission before relaxation destroys it?

![Simulated maser pulses](figures/fig2_maser_pulses.png)

## Why this system matters

Masers are the microwave equivalent of lasers and are the lowest-noise amplifiers known. They are used in deep-space communication and radio astronomy, and are being looked at for reading out superconducting qubits. For decades they needed cryogenics and strong magnets. In 2012 Oxborrow, Breeze and Alford (Imperial / NPL) showed the first maser to work at room temperature, using pentacene molecules doped into a p-terphenyl crystal. When it absorbs yellow light, pentacene crosses into a triplet state whose three sublevels are populated very unequally (76 : 16 : 8). That gives a population inversion on the 1.45 GHz X to Z transition with no magnet and no cooling.

Whether such a device can mase, and how strongly, comes down to a materials question: do the spin sublevels relax back to equilibrium (spin-lattice relaxation, T1) faster than the cavity can extract their energy? That is what this simulator answers quantitatively.

## The model

**Full model: three sublevels plus one cavity mode**

```
dN_X/dt = P_X G(t) − k_X N_X − w_XY (N_X − N_Y) − w_XZ (N_X − N_Z) − S
dN_Y/dt = P_Y G(t) − k_Y N_Y − w_XY (N_Y − N_X) − w_YZ (N_Y − N_Z)
dN_Z/dt = P_Z G(t) − k_Z N_Z − w_XZ (N_Z − N_X) − w_YZ (N_Z − N_Y) + S
dq/dt   = S − κ (q − n_th)

S = B [ (q + 1) N_X − q N_Z ]      stimulated + spontaneous emission into the mode
κ = ω / Q                          cavity photon decay rate
```

**G(t)** is the triplet creation rate from the laser: either an instantaneous 5 ns flash or a long (about 350 µs) pump pulse that depletes the ground state. **k_i** are the rates at which each sublevel decays back to the singlet ground state. **w_ij** are spin-lattice relaxation rates, which are symmetric because hf ≪ k_BT. **n_th ≈ 4240** is the thermal photon number of a 1.45 GHz mode at room temperature. These thermal photons are the noise the maser pulse grows out of.

**Reduced model.** This is the two-equation predator-prey (Lotka–Volterra) model used by Salvadori et al.: the inversion ΔN = N_X − N_Z is the "prey" and the photon number q is the "predator", with ΔN decaying phenomenologically at a rate γ.

**Numerics.** The photon number spans nine orders of magnitude (about 4×10³ to 10¹³), so the solver integrates ln q, with populations scaled by the threshold inversion, using an adaptive stiff solver (LSODA, rtol 10⁻⁸).

**Parameters**, all cited in `masersim/parameters.py`:

- **Triplet rates (Wu et al., J. Phys. Chem. C 2019, zero-field trEPR):** k_X = 2.8×10⁴, k_Y = 0.6×10⁴, k_Z = 0.2×10⁴ s⁻¹; w_XY = 0.4×10⁴, w_XZ = 1.1×10⁴, w_YZ = 2.2×10⁴ s⁻¹
- **Populating ratios and ISC yield:** 0.76 : 0.16 : 0.08, Φ_ISC = 0.625
- **Cavity (Salvadori et al., Sci. Rep. 2017):** f = 1.4493 GHz, loaded Q = 4900, coupling coefficient 0.3, mode volume 0.25 cm³
- **Einstein coefficient:** B = 1.1×10⁻⁷ s⁻¹ per spin per photon (Salvadori fit; their theory gives 1.13×10⁻⁷)

## Results

**1. Two independent papers agree inside the model.** The triplet rates measured by Wu et al. predict that the X–Z inversion decays at 6.4×10⁴ s⁻¹. Salvadori et al. fitted (7 ± 1)×10⁴ s⁻¹ to maser pulses, a completely different experiment. The model also shows the inversion changes sign after about 42 µs: Z lives about 14 times longer than X, so molecules pile up in the lower maser level. This "Z bottleneck" is why pentacene:p-terphenyl masers only work in pulsed mode.

![Triplet dynamics](figures/fig1_triplet_dynamics.png)

**2. Threshold.** The steady-state threshold is ΔN = κ/B = 1.69×10¹³ (cooperativity C = 1). For a flash-pumped maser this is not enough, because the inversion decays while the field is still growing out of the thermal noise. I derived a closed-form pulsed threshold. Integrating the net gain B·ΔN(t) − κ over the window where it is positive gives a maximum of (κ/γ)(x − 1 − ln x) e-folds of growth, with x = BΔN₀/κ. Requiring that growth to lift the field from n_th to a macroscopic photon number gives a threshold of 4.46×10¹³. Root-finding on the full ODE gives 4.48×10¹³ for the reduced model (0.5 % agreement) and 4.25×10¹³ for the full model. This sits at the bottom of the inversion range Salvadori et al. report for their working maser (4.2–6.6×10¹³).

![Threshold curve](figures/fig3_threshold_curve.png)

**3. Reproducing the published pulse.** After a flash, the model produces a single pulse 1.4–2.8 µs wide that appears 5–11 µs after the laser. Higher pump energy gives an earlier, larger pulse. Salvadori et al. report exactly this behaviour: pulses "several microseconds after the laser flash", with delay shortening and amplitude growing as laser energy increases. Laser energy is converted to inversion with a saturable-absorption curve, ΔN₀(E) = N_sat(1 − e^(−E/E_sat)). It is anchored on two published points: masing threshold at 3.2 mJ and ΔN₀ = 6.6×10¹³ at 8 mJ.

**4. Cavity design map.** Figure 4 shows the peak output over Q and initial inversion. The pulsed threshold falls more slowly than the steady-state one (1/Q) and starts to flatten at high Q. Above about 10⁵, a better cavity stops helping, because the limit becomes how fast the inversion decays rather than cavity loss.

![Threshold vs Q](figures/fig4_threshold_vs_Q.png)

**5. Spin-lattice relaxation is the materials lever.** If spin-lattice relaxation could be switched off entirely (for example by cooling, or a host crystal with fewer phonons at the right frequencies), the threshold would drop by 21 % in the current resonator and by 43 % with Q = 10⁵. A better resonator makes the gain medium's T1 matter more, not less.

![Spin-lattice](figures/fig5_spin_lattice.png)

**6. Long-pulse pumping.** With a 350 µs pump like the original 2012 device, the model fires one burst about 50 µs into the pump and then stays silent, even though the pump is still on. Z fills up until N_X ≈ N_Z, so the inversion collapses. This matches Wu et al.'s conclusion that continuous-wave masing is probably not possible in 0.1 % pentacene:p-terphenyl. (The pump strength in this figure is illustrative.)

![Long pulse](figures/fig6_long_pulse.png)

**7. Extracting physics from data.** `fit_pulses` does a global least-squares fit of B and γ (shared between traces) plus one inversion per trace, to output-power traces taken at several pump energies. On noisy synthetic data generated by the full model it recovers B = (1.108 ± 0.007)×10⁻⁷ (true value 1.10×10⁻⁷), the initial inversions to within 0.4 %, and an effective γ = 6.2×10⁴ s⁻¹. That γ is close to the 6.4×10⁴ s⁻¹ implied by the Wu rates. This is the same analysis Salvadori et al. carried out on real data.

![Fit](figures/fig7_fit_recovery.png)

## Honest limitations

**Absolute power.** The model's peak output at 8 mJ is 3 µW at the output port (13 µW total leaving the cavity), compared with the published 50 µW. The shape, timing, threshold and energy trends are reproduced, but the absolute power is low by a factor of about 4 to 17. The likely causes are a factor-of-2 convention in how B and the inversion are defined in the predator-prey equations, and which loss channel the published power refers to. The paper text does not state these, so I have not tuned the model to close the gap.

**Calibrated versus predicted.** The laser-energy-to-inversion mapping is calibrated on two published points. Everything else (pulse delays, widths, shapes, the γ consistency check, the threshold in inversion units and the Q and T1 dependence) is predicted from literature inputs. Defining the threshold the way experimentalists usually do, by extrapolating the linear part of the output-vs-pump curve to zero, gives 2.5 mJ instead of 3.2 mJ. How you define threshold changes the number by about 20 %.

**Rate equations, not Maxwell–Bloch.** Rate equations drop the coherence between spins and field. They cannot show the Rabi-like ringing seen in strongly coupled pentacene masers, and they treat the inhomogeneously broadened spin line through a single effective B. The B fitted by Salvadori et al. implies a spin linewidth of about 430 kHz for a 0.25 cm³ mode (`physics.implied_spin_linewidth`).

**No published trace digitised yet.** `scripts/fit_published_pulse.py` is ready to fit a trace digitised from the paper with WebPlotDigitizer (instructions in the script).

## Validation

`python -m pytest -q` runs 15 tests, and they all pass. They check the code against every limit that can be solved exactly:

- With the cavity coupling off, the ODE solver matches the exact matrix-exponential solution to 3×10⁻⁷
- Total triplet number is conserved when the decay rates are zero
- In a lossless cavity, each photon created corresponds to exactly one X → Z spin flip (energy bookkeeping)
- Below threshold, the photon number never exceeds the regenerative-amplifier limit n_th/(1 − C)
- The analytic pulsed threshold matches numerical root-finding to within 2 %
- κ = 1.86 MHz and n_th ≈ 4282 match the values published by Salvadori et al.
- The fitting routine recovers known parameters from noisy data

## Usage

```bash
pip install -r requirements.txt
python scripts/make_figures.py                     # all figures + figures/results.json (~1 min)
python -m masersim threshold --Q 20000             # thresholds for a different cavity
python -m masersim flash --inversion 6e13 --plot   # simulate one pulse
python -m masersim threshold --w-scale 0.5         # halve all spin-lattice rates
python -m pytest -q
```

```python
from masersim import DEFAULT, simulate, flash_for_inversion, pulse_metrics

p = DEFAULT.with_(Q_loaded=2e4, w_XZ=0.5e4)        # change any parameter by name
r = simulate(flash_for_inversion(5e13, p), p, t_end=40e-6)
print(pulse_metrics(r))
```

## Repository layout

`masersim/parameters.py` literature parameters, with a citation on every number
`masersim/physics.py` closed-form results: thermal photons, single-spin coupling, thresholds, exact cavity-free solution
`masersim/model.py` full and reduced rate equations, flash and long-pulse pumps
`masersim/analysis.py` pulse metrics, threshold root-finding, energy calibration, global fitting
`masersim/cli.py` command-line interface
`scripts/make_figures.py` reproduces every figure and number in this README
`scripts/fit_published_pulse.py` fits the model to digitised experimental traces
`tests/test_physics.py` validation suite

## Possible extensions

- Maxwell–Bloch (semiclassical) version, to capture Rabi oscillations under strong spin-photon coupling
- Spectral hole burning, by splitting the inhomogeneous line into spectral bins
- Other gain media: diazapentacene, NV⁻ centres in diamond, which are the continuous-wave room-temperature maser materials
- Amplifier mode: gain and noise temperature for a weak input signal

## References

1. M. Oxborrow, J. D. Breeze, N. M. Alford, Room-temperature solid-state maser, *Nature* **488**, 353 (2012).
2. E. Salvadori et al., Nanosecond time-resolved characterization of a pentacene-based room-temperature MASER, *Sci. Rep.* **7**, 41836 (2017).
3. H. Wu, W. Ng, S. Mirkhanov, A. Amirzhan, S. Nitnara, M. Oxborrow, Unraveling the room-temperature spin dynamics of photoexcited pentacene in its lowest triplet state at zero field, *J. Phys. Chem. C* **123** (2019).
