"""plot_ace_atlas_figure.py -- Fig. 3 of paper 1 (figures/scisat_ace_atlas_874.png) in the
element-observable convention of round 70 with the layout of the round-69 figure restored (Doron,
round 72): the ACE-FTS atlas at its native 0.02-cm^-1 sampling, the individual trace gases of the
model with their labels, the STIX fonts and sizes, the logarithmic axis, the 8.0-9.5-um / 5e-4-10
ranges, the short legend at lower left and the band annotations.

Every curve is the boxcar element observable y = -ln<T> on 0.02-um boxcars (solar-weighted,
dlambda/dnu weight), the convention of Appendix D of the paper: the atlas transmittance (0.02 cm^-1,
oversampled at 0.0025 cm^-1) and the line-resolved model are formed the same way.  The O3 amplitude
(0.75 of the climatology, fitted on the 9.2-um element) and the fifteen 0.1-um element values are read
from outputs/element_observable_closure.json; the archived 0.02-um curves of that
run are reproduced here (checked at run time) and extended from 9.30 to 9.5 um.  Beyond the
line-resolved cache (1067-1294 cm^-1, 7.73-9.37 um) the O3, N2O and H2O curves come from the
0.01-cm^-1 budget grids at the same altitude nodes; CO2 (9.4-um laser band, absent from the
window model) is added from the cached 18-km single-layer grid for the figure only; CH4 has no
budget grid at the nodes and is negligible there (its band is at 7.7 um).

Run from the repo root:  ~/.venvs/radiomon-x86/bin/python reproduce/plot_ace_atlas_figure.py
Writes figures/scisat_ace_atlas_874.png and outputs/atlas_figure.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))

from saimon.atmosphere import us_standard_atmosphere                      # noqa: E402
from saimon.geometry import tangent_to_slant_paths                         # noqa: E402
from saimon import trace_gases as tg                                        # noqa: E402
from saimon.o3_removal import DEFAULT_NODES_KM                              # noqa: E402
from saimon.sai import create_silica_sai_layer                              # noqa: E402
from saimon.materials import SilicaRefractiveIndex                          # noqa: E402
from calibrated_background_thresholds import (                             # noqa: E402
    ALT as ALT_CAL, CAL_QUIET, member_ri, glossac_2025N_quiet_profile, TwoComponentBackground)

ARCH70 = ROOT / "outputs/element_observable_closure.json"
OUT_PNG = ROOT / "figures/scisat_ace_atlas_874.png"
OUT_JSON = ROOT / "outputs/atlas_figure.json"
ATLAS = ROOT / "data/ace_atlas/Tropics_016-020km.txt.gz"
NSPEC = 3967
H_TAN_M = 18_000.0
WL_LO, WL_HI = 8.0, 9.5
ELEM_UM = 0.02
NU_LO, NU_HI = 1050.0, 1292.0                 # 7.74-9.52 um
STEP = 0.0025
FINE = (1067.0, 1294.0, 0.0025)               # the round-70 line-resolved cache
COARSE = (575.3, 1782.1, 0.01)                # the budget grids
ATM_PER_PA = 1.0 / 101_325.0
T_SUN = 5772.0
HC_K = 1.438776877e-2
BAND_LO_UM, BAND_HI_UM = 8.75, 8.85
O3FIT_LO_UM, O3FIT_HI_UM = 9.15, 9.25
SILICA_UM = 8.80

plt.rcParams.update({   # the round-44/53 styling of the earlier figure
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "axes.labelsize": 17,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 10,
})
GAS_LABEL = {"o3": r"O$_3$", "n2o": r"N$_2$O", "cfc12": "CFC-12", "co2": r"CO$_2$",
             "h2o": r"H$_2$O", "ch4": r"CH$_4$"}
GAS_COLOR = {"o3": "tab:orange", "n2o": "tab:purple", "cfc12": "tab:brown",
             "h2o": "tab:cyan", "co2": "tab:olive", "ch4": "tab:gray"}

# ---------------------------------------------------------------- geometry and grid
alt = np.arange(14_000.0, 80_001.0, 500.0)
atm = us_standard_atmosphere(alt)
chord = tangent_to_slant_paths(np.array([H_TAN_M]), alt)[0]
dens = tg.number_density_profiles(alt, atm.number_density_m3)
nodes_m = np.asarray(DEFAULT_NODES_KM, float) * 1e3
node_atm = us_standard_atmosphere(nodes_m)
nu = np.arange(NU_LO, NU_HI + STEP / 2, STEP)
lam_um = 1e4 / nu
dlam_dnu = 1e4 / nu**2
S_sun = 1.0 / ((lam_um * 1e-6)**5 * np.expm1(HC_K / (lam_um * 1e-6 * T_SUN)))
wS = dlam_dnu * S_sun
in_fine = (nu >= FINE[0]) & (nu <= FINE[1])


def cached(gas, T, P_atm, spec):
    lo, hi, st = spec
    g = tg.HITRAN_GASES[gas]
    key = f"{g.name}_{int(round(lo))}_{int(round(hi))}_T{T:.1f}_P{P_atm:.6f}_s{st:g}"
    path = os.path.join(tg.XSEC_CACHE, key + ".npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return np.interp(nu, d["nu"], d["coef"], left=0.0, right=0.0) * 1e-4      # m^2


def gas_tau(gas):
    """slant optical depth of one gas at the 18-km tangent on the figure grid: the line-resolved cache
    inside 1067-1294 cm^-1, the 0.01-cm^-1 budget grids outside (None if neither exists)."""
    sig_fine, sig_coarse = [], []
    for T, P in zip(node_atm.temperature_k, node_atm.pressure_pa):
        sig_fine.append(cached(gas, float(T), float(P) * ATM_PER_PA, FINE))
        sig_coarse.append(cached(gas, float(T), float(P) * ATM_PER_PA, COARSE))
    have_fine = all(s is not None for s in sig_fine); have_coarse = all(s is not None for s in sig_coarse)
    if not (have_fine or have_coarse):
        return None, "none"
    idx = np.clip(np.searchsorted(nodes_m, alt, side="right") - 1, 0, len(nodes_m) - 2)
    f = np.clip((alt - nodes_m[idx]) / (nodes_m[idx + 1] - nodes_m[idx]), 0.0, 1.0)
    weight = chord * dens[gas]

    def tau_of(sig_nodes):
        sig_nodes = np.array(sig_nodes)
        sig_z = (1 - f)[:, None] * sig_nodes[idx] + f[:, None] * sig_nodes[idx + 1]
        return weight @ sig_z
    tau = np.zeros_like(nu); src = []
    if have_coarse:
        tau[:] = tau_of(sig_coarse); src.append("coarse outside the window")
    if have_fine:
        tf = tau_of(sig_fine); tau[in_fine] = tf[in_fine]; src.append("fine inside 1067-1294")
        if not have_coarse:
            src.append("zero outside (no budget grid at the nodes)")
    return tau, "; ".join(src)


def boxcar_obs(tau, centres, half=ELEM_UM / 2):
    yy = np.full(len(centres), np.nan)
    for k, c in enumerate(centres):
        m = (lam_um >= c - half) & (lam_um < c + half)
        if m.any():
            yy[k] = -np.log(np.average(np.exp(-np.maximum(tau[m], -60.0)), weights=wS[m]))
    return yy


def main():
    arch = json.load(open(ARCH70))
    at = arch["atlas_test"]; fb = at["fine_boxcar"]; ws = at["with_sulfate"]
    s_fit = float(ws["s_o3_element_observable"])
    el_c = np.array(arch["setup"]["elements_um"]); y_meas_el = np.array(ws["y_meas"]); y_mod_el = np.array(ws["y_model"])

    # atlas: native sampling and the boxcar observable
    dat = np.loadtxt(ATLAS, skiprows=9)
    anu, atr = dat[:, 0], dat[:, 1]
    m = (anu >= NU_LO - 1) & (anu <= NU_HI + 1); anu, atr = anu[m], atr[m]
    wl_nat = 1e4 / anu; tau_nat = -np.log(np.clip(atr, 1e-6, None))
    tau_atlas = -np.log(np.clip(np.interp(nu, anu, atr), 1e-6, None))

    # gases
    taus, sources = {}, {}
    for g in ("o3", "n2o", "h2o", "ch4"):
        t, src = gas_tau(g)
        if t is not None:
            taus[g] = t; sources[g] = src
    taus["o3"] = s_fit * taus["o3"]
    xnu, xs = tg._parse_xsc(tg._find_cfc_xsc("cfc12"))
    taus["cfc12"] = np.interp(nu, xnu, xs, left=0.0, right=0.0) * 1e-4 * float((chord * dens["cfc12"]).sum())
    sources["cfc12"] = "HITRAN .xsc, column at the 18-km chord"
    # CO2 (figure only): the cached single-layer grid at the 18-km T, P, times the chord column
    T18 = float(np.interp(H_TAN_M, alt, atm.temperature_k)); P18 = float(np.interp(H_TAN_M, alt, atm.pressure_pa)) * ATM_PER_PA
    co2 = cached("co2", T18, P18, (644.0, 1644.0, 0.01))
    if co2 is not None and "co2" in dens:
        taus["co2"] = co2 * float((chord * dens["co2"]).sum()); sources["co2"] = f"single-layer grid at T={T18:.1f} K, P={P18:.6f} atm (figure only)"
    tau_gas = sum(taus.values())

    # aerosols: 1-Tg silica and the calibrated two-component sulfate background at the 18-km chord
    wl_a = np.arange(7.70, 9.60, 0.005)
    chord_cal = tangent_to_slant_paths(np.array([H_TAN_M]), ALT_CAL)[0]
    sil = create_silica_sai_layer(ALT_CAL, target_mass_tg=1.0, rmed_nm=268.0, sigma=1.31,
                                  refractive_index=SilicaRefractiveIndex("data/optics/SiO2_KitamuraPopova.yml"))
    ri, wt, T = member_ri("LM65T223")
    bg = TwoComponentBackground(glossac_2025N_quiet_profile(), CAL_QUIET, ri, wt, T)
    t_sil_a = chord_cal @ sil.extinction_profile_m1(wl_a * 1e-6)
    t_sulf_a = chord_cal @ bg.column(0).extinction_profile_m1(wl_a * 1e-6) + chord_cal @ bg.column(1).extinction_profile_m1(wl_a * 1e-6)
    tau_sil = np.interp(lam_um, wl_a, t_sil_a); tau_sulf = np.interp(lam_um, wl_a, t_sulf_a)

    centres = np.round(np.arange(7.80, WL_HI + ELEM_UM / 2, ELEM_UM), 3)      # the round-70 centres, extended
    y_atlas = boxcar_obs(tau_atlas, centres)
    y_model = boxcar_obs(tau_gas + tau_sulf, centres)
    y_sil = boxcar_obs(tau_sil, centres); y_sulf = boxcar_obs(tau_sulf, centres)
    y_gas = {g: boxcar_obs(t, centres) for g, t in taus.items()}
    y_model_window = boxcar_obs(tau_gas - taus.get("co2", 0.0) + tau_sulf, centres)   # the round-70 model (no CO2)

    # check against the archived round-70 curves on the common centres (both are the same observable)
    c70 = np.array(fb["centres_um"]); chk = {}
    for name, mine, theirs in (("atlas", y_atlas, fb["y_atlas"]), ("model_with_co2", y_model, fb["y_model"]),
                               ("model_window_gases", y_model_window, fb["y_model"]),
                               ("silica", y_sil, fb["y_silica_1tg"]), ("sulfate", y_sulf, fb["y_sulfate"])):
        mm = (c70 >= WL_LO) & (c70 <= 9.29)
        mine_i = np.interp(c70[mm], centres, mine); th = np.array(theirs)[mm]
        dev = np.abs(mine_i / th - 1); chk[name] = float(np.nanmax(dev)); chk[name + "_at_um"] = float(c70[mm][int(np.nanargmax(dev))])
    print("max |this/round-70 - 1| on the common 0.02-um boxcars:", {k: f"{v:.2e}" for k, v in chk.items()}, flush=True)

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(figsize=(11, 6.0))
    mnat = (wl_nat >= WL_LO) & (wl_nat <= WL_HI)
    ax.plot(wl_nat[mnat], tau_nat[mnat], lw=0.25, color="0.72", zorder=1,
            label=r"ACE-FTS atlas, native 0.02 cm$^{-1}$ sampling")
    ax.axvspan(BAND_LO_UM, BAND_HI_UM, color="magenta", alpha=0.13, zorder=0)
    ax.axvspan(O3FIT_LO_UM, O3FIT_HI_UM, color="green", alpha=0.09, zorder=0)
    for g in ("o3", "n2o", "cfc12", "co2"):          # the gases drawn and labelled in the earlier figure
        if g not in y_gas or np.nanmax(y_gas[g]) < 3e-3:
            continue
        ge = y_gas[g]
        ax.plot(centres, ge, lw=2.0, ls=":", color=GAS_COLOR[g], alpha=0.9, zorder=2)
        lab = GAS_LABEL[g]
        if g == "o3":
            ax.text(9.06, 0.19, lab, ha="center", va="bottom", fontsize=14, fontweight="bold", color=GAS_COLOR[g], zorder=6)
        elif g == "n2o":
            ax.text(8.50, 0.135, lab, ha="center", va="bottom", fontsize=14, fontweight="bold", color=GAS_COLOR[g], zorder=6)
        elif g == "cfc12":
            k = int(np.nanargmin(np.abs(centres - 9.0)))
            ax.annotate(lab, (centres[k], ge[k]), textcoords="offset points", xytext=(0, -18), ha="center", va="top",
                        fontsize=14, fontweight="bold", color=GAS_COLOR[g], zorder=6)
        elif g == "co2":
            ax.text(9.45, 0.011, lab, ha="center", va="top", fontsize=14, fontweight="bold", color=GAS_COLOR[g], zorder=6)
        else:
            k = int(np.nanargmax(np.where(centres < 9.05, ge, np.nan)))
            ax.annotate(lab, (centres[k], ge[k]), textcoords="offset points", xytext=(0, 4), ha="center", va="bottom",
                        fontsize=14, fontweight="bold", color=GAS_COLOR[g], zorder=6)
    ax.plot(centres, y_model, lw=2.2, color="tab:red", zorder=3,
            label=rf"model, trace gases (O$_3$ scaled at 9.2 $\mu$m, $a_{{\mathrm{{O}}_3}}={s_fit:.2f}$) + sulfate")
    ax.plot(centres, y_atlas, lw=2.3, color="black", zorder=4,
            label=f"ACE-FTS atlas, measured ({NSPEC} co-added spectra)")
    ax.plot(centres, y_sil, lw=2.6, color="tab:blue", zorder=5, label="silica, 1 Tg")
    ax.plot(centres, y_sulf, lw=2.2, color="tab:green", ls=(0, (5, 2)), zorder=5, label="sulfate, calibrated background")
    ax.plot(el_c, y_meas_el, marker="o", ms=8, color="black", mfc="none", mew=1.6, ls="none", zorder=7,
            label=r"0.1-$\mu$m element $-\ln\langle\mathcal{T}\rangle$, measured")
    ax.plot(el_c, y_mod_el, marker="s", ms=7, color="tab:red", mfc="none", mew=1.6, ls="none", zorder=7,
            label=r"0.1-$\mu$m element $-\ln\langle\mathcal{T}\rangle$, model")
    ax.set_yscale("log")
    ax.set_xlim(WL_LO, WL_HI)
    ax.set_ylim(5e-4, 10)
    ax.set_xlabel(r"Wavelength [$\mu$m]")
    ax.set_ylabel(r"Slant optical depth $-\ln\langle\mathcal{T}\rangle$ at a 18 km tangent")
    ax.legend(loc="lower left", framealpha=0.95)
    ax.text(np.mean([BAND_LO_UM, BAND_HI_UM]), 4.0, rf"{SILICA_UM:.2f} $\mu$m" "\n" "silica", ha="center", va="top", fontsize=14, color="magenta")
    ax.text(np.mean([O3FIT_LO_UM, O3FIT_HI_UM]), 4.0, r"9.2 $\mu$m" "\n" r"O$_3$ scaling", ha="center", va="top", fontsize=14, color="green")
    ax.grid(True, which="both", alpha=0.3)
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    print("wrote", OUT_PNG, flush=True)

    json.dump(dict(source_archive=str(ARCH70.relative_to(ROOT)), s_o3=s_fit, tangent_km=H_TAN_M / 1e3, boxcar_um=ELEM_UM,
                   convention="-ln<T> on 0.02-um boxcars, solar-weighted (5772-K Planck per unit wavelength, dlambda/dnu)",
                   gas_sources=sources, check_vs_round70_max_rel=chk, centres_um=centres.tolist(),
                   y_atlas=y_atlas.tolist(), y_model=y_model.tolist(), y_silica_1tg=y_sil.tolist(), y_sulfate=y_sulf.tolist(),
                   # round 118: the 0.1-um elements at 8.80 um quoted in Appendix I (mean of the five 0.02-um boxcars)
                   y_silica_1tg_element_880=float(np.mean(np.asarray(y_sil)[np.abs(centres - 8.80) < 0.0501])),
                   y_sulfate_element_880=float(np.mean(np.asarray(y_sulf)[np.abs(centres - 8.80) < 0.0501])),
                   y_gas={g: v.tolist() for g, v in y_gas.items()},
                   element_centres_um=el_c.tolist(), y_meas_elements=y_meas_el.tolist(), y_model_elements=y_mod_el.tolist()),
              open(OUT_JSON, "w"), indent=1)
    print("archived ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
