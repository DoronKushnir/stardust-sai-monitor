"""mass_density_conversion.py -- paper round 123: the conversion between an assumed aerosol mass and the local
particle number density at 20 km (Table 1, Sect. 2; quoted in the abstract and Sect. 1).

The paper quotes sensitivities as a mass in Tg per 0.5-km shell.  The mass is the resident burden of the
reference layer (global, constant mass mixing ratio from 16 km to 30 hPa); the shell is the vertical resolution
element of a sounding, not the volume that holds the burden.  What a sounding constrains is the local particle
number density at the tangent.  For reference silica (r_med = 268 nm, sigma = 1.31, 2200 kg m^-3) this script
tabulates the conversion for four spatial distributions:

  A  the reference layer of the paper;
  B  the same vertical profile confined to 20S-20N;
  C  a globally uniform 0.5-km shell centred at 20 km;
  D  a uniform 1-km layer centred at 20 km, 20S-20N.

For each: number density and mass concentration for 0.1 Tg, the 525-nm extinction and the optical depth of the
chord through a 0.5-km tangent shell for 0.1 Tg, and the mass at the density of the adopted single-sounding
sensitivity (outputs/adopted_robustness.json, as reproduce/density_geometry_revisit.py) and at 1 cm^-3.

Run from the repo root:  python reproduce/mass_density_conversion.py
Writes outputs/mass_density_conversion.json and tables/mass_density_conversion.tex.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))

from saimon.sai import create_silica_sai_layer                                    # noqa: E402
from saimon.sai_2d import R_EARTH_M                                               # noqa: E402
from archived_baselines import adopted                                            # noqa: E402

RMED_NM, SIGMA, RHO = 268.0, 1.31, 2200.0
Z_REF_M, DZ_SHELL_M, LAT_BAND_DEG, WL_M = 20_000.0, 500.0, 20.0, 525e-9
OUT = ROOT / "outputs" / "mass_density_conversion.json"
TEX = ROOT / "tables" / "mass_density_conversion.tex"


def shell_volume_m3(z_mid_m, dz_m, lat_deg=90.0):
    r1, r2 = R_EARTH_M + z_mid_m - dz_m / 2, R_EARTH_M + z_mid_m + dz_m / 2
    return 4.0 * np.pi / 3.0 * (r2**3 - r1**3) * np.sin(np.radians(lat_deg))


def fmt(x):
    return f"{x:.2f}" if x >= 0.095 else (f"{x:.3f}" if x >= 0.0095 else f"{x:.4f}")


def main():
    m_sens = adopted("band")
    alt = np.arange(0.0, 60_000.0 + 1.0, 2.0)                                     # 2-m grid, as density_geometry_revisit.py
    col = create_silica_sai_layer(alt, 1.0, rmed_nm=RMED_NM, sigma=SIGMA)
    k = int(np.argmin(np.abs(alt - Z_REF_M)))
    n_ref = float(col.number_density_m3()[k])                                     # m^-3 per Tg
    m_p = RHO * 4.0 / 3.0 * np.pi * (RMED_NM * 1e-9) ** 3 * np.exp(4.5 * np.log(SIGMA) ** 2)   # kg, Eq. (B3)
    sig_ext = float(col.extinction_profile_m1([WL_M])[k, 0]) / n_ref              # m^2
    chord_m = 2.0 * np.sqrt(2.0 * (R_EARTH_M + Z_REF_M) * DZ_SHELL_M)
    band = np.sin(np.radians(LAT_BAND_DEG))
    n_thr = m_sens * n_ref
    cases = [("A", r"Reference layer: global, $16$--$24$~km, constant mixing ratio", n_ref),
             ("B", r"Same vertical profile, $20^\circ$S--$20^\circ$N", n_ref / band),
             ("C", r"Global, uniform $0.5$-km shell at $20$~km", 1e9 / m_p / shell_volume_m3(Z_REF_M, 500.0)),
             ("D", r"$20^\circ$S--$20^\circ$N, uniform $1$-km layer at $20$~km",
              1e9 / m_p / shell_volume_m3(Z_REF_M, 1000.0, LAT_BAND_DEG))]
    res = dict(script="reproduce/mass_density_conversion.py", round=123, mean_particle_mass_pg=m_p * 1e15,
               sigma_ext_525_um2=sig_ext * 1e12, chord_km=chord_m / 1e3, sensitivity_tg=m_sens,
               sensitivity_density_cm3=n_thr * 1e-6, sensitivity_mass_density_ng_m3=n_thr * m_p * 1e12, cases={})
    print(f"mean particle mass {m_p*1e15:.4f} pg; <sigma_ext>(525 nm) {sig_ext*1e12:.4f} um^2; chord {chord_m/1e3:.1f} km; "
          f"sensitivity {m_sens:.4f} Tg = {n_thr*1e-6:.4f} cm^-3 = {n_thr*m_p*1e12:.2f} ng m^-3")
    rows = []
    for key, label, n_per_tg in cases:
        n01 = 0.1 * n_per_tg
        ext_km, tau = n01 * sig_ext * 1e3, n01 * sig_ext * chord_m
        m_thr, m_one = n_thr / n_per_tg, 1e6 / n_per_tg
        res["cases"][key] = dict(label=label, n_cm3_for_0p1Tg=n01 * 1e-6, mass_conc_ng_m3_for_0p1Tg=n01 * m_p * 1e12,
                                 ext525_km1_for_0p1Tg=ext_km, chord_tau525_for_0p1Tg=tau,
                                 chord_transmission525_for_0p1Tg=float(np.exp(-tau)),
                                 mass_tg_at_sensitivity_density=m_thr, mass_tg_at_1_cm3=m_one,
                                 density_ratio_to_reference=n_per_tg / n_ref)
        print(f"  {key}: n(0.1 Tg) {n01*1e-6:.4g} cm^-3, {n01*m_p*1e12:.4g} ng m^-3, ext525 {ext_km:.3g} km^-1, "
              f"tau_chord {tau:.3g} (T {np.exp(-tau):.3f}); M(sensitivity density) {m_thr:.3g} Tg, M(1 cm^-3) {m_one:.3g} Tg")
        mant, expo = f"{ext_km:.1e}".split("e")
        rows.append(f"{label} & {fmt(n01*1e-6)} & {n01*m_p*1e12:.0f} & ${mant}\\times10^{{{int(expo)}}}$ & "
                    f"{fmt(tau)} & {fmt(m_thr)} & {fmt(m_one)} \\\\")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    TEX.write_text(
        "\\begin{table*}[t]\n"
        "\\caption{Conversion between an assumed aerosol mass and the local particle number density at $20$~km, "
        "for reference silica (median radius $268$~nm, mean particle mass $\\approx%.2f$~pg, mean extinction cross "
        "section $\\approx%.2f~\\mu$m$^2$ at $525$~nm). The first four data columns are for a mass of $0.1$~Tg: number "
        "density $n_\\mathrm{p}$, mass concentration, extinction at $525$~nm, and the optical depth at $525$~nm of the "
        "$\\approx160$-km chord through a $0.5$-km tangent shell. The last two columns give the mass that corresponds to "
        "the single-sounding sensitivity, $n_\\mathrm{p}\\approx%.2f$~cm$^{-3}$, and to $1$~cm$^{-3}$. The first row is "
        "the convention of this paper; the others show how the same mass maps to a higher local density when it "
        "occupies a smaller volume.}\n"
        "\\label{tab:mass_density}\n\\centering\n\\small\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        " & \\multicolumn{4}{c}{For $0.1$~Tg} & \\multicolumn{2}{c}{Mass [Tg] for} \\\\\n"
        "Assumed distribution & $n_\\mathrm{p}$ [cm$^{-3}$] & [ng\\,m$^{-3}$] & $\\alpha_{525}$ [km$^{-1}$] & "
        "$\\tau_{525}$, chord & $%.2f$~cm$^{-3}$ & $1$~cm$^{-3}$ \\\\\n\\midrule\n"
        % (m_p * 1e15, sig_ext * 1e12, n_thr * 1e-6, n_thr * 1e-6)
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    print("archived ->", OUT, "\ntable ->", TEX)


if __name__ == "__main__":
    main()
