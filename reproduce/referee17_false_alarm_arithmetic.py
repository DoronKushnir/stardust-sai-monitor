"""Referee report 17, comment 6: the false-alarm arithmetic behind the statement that a program "is detected"
at the 3-sigma sensitivity, recomputed from the shipped archives only (no retrieval is rerun).

  1. decision rule: searches per year (30 events/day x 365 days x 33 tangent bins, the count quoted in the
     sensitivity appendix; and the 30.2 x 365.25 x 33 of false_alarm_trials.py), the one-sided Gaussian cutoff for
     one expected false alarm per year, the mass at that cutoff for the adopted band sigma
     (closure_final.json estimator/posterior_3sig_band_tg / 3), the single-trial crossing probability at 0.100 Tg
     and at exactly 3 sigma, and the mass of 90 % completeness;
  2. closure table: the number of the 100 retained draws above 3 sigma and above the cutoff at each injected
     mass, recounted from the per-draw masses and posterior sigmas of closure_final.json and compared with the
     archived p_detect fields;
  3. ACE-FTS null series (slant-fit convention, nulltest_diagnostics_perocc.csv, column M_full): median, OLS
     drift, its standard error from 10,000 whole-season resamples (and from the plain regression), the lag-one
     autocorrelation of the time-ordered series and of the season-demeaned series;
  4. campaign gain (Eq. matched_filter of the spatial appendix): the gain is a ratio of two information sums
     over the same events, so repeating the event pattern k times leaves it unchanged while the absolute
     campaign sigma falls as k^-1/2; checked on the archived event latitudes of latitude_declared_level.json
     with the archived exact-20-km gains as reference;
  5. the multi-tangent 20-km shell values for a point, 0.5-km and 1-km field of view (multitangent_retrieval.json).

Run from the repo root (seconds):  python reproduce/referee17_false_alarm_arithmetic.py
Writes outputs/referee17_false_alarm_arithmetic.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, linregress

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/referee17_false_alarm_arithmetic.json"
RNG = np.random.default_rng(17)
B = 10000
BINS = 33

res = dict(script="reproduce/referee17_false_alarm_arithmetic.py", bootstrap_draws=B, seed=17)

# ---- 1. decision rule ---------------------------------------------------------------------------------------
clo = json.load(open(ROOT / "outputs/closure_final.json"))
m3 = clo["estimator"]["posterior_3sig_band_tg"]
sig = m3 / 3.0
rule = {}
for label, n in (("30x365x33", 30.0 * 365.0 * BINS), ("30.2x365.25x33", 30.2 * 365.25 * BINS)):
    zc = float(norm.isf(1.0 / n))
    rule[label] = dict(searches_per_year=n, z_cut=zc, mass_at_cut_tg=zc * sig,
                       p_cross_at_0p100_tg=float(norm.sf(zc - 0.100 / sig)),
                       p_cross_at_3sigma=float(norm.sf(zc - 3.0)),
                       mass_50pct_tg=zc * sig, mass_90pct_tg=float((zc + norm.isf(0.1)) * sig),
                       p_cross_at_0p200_tg=float(norm.sf(zc - 0.200 / sig)))
res["decision_rule"] = dict(sigma_band_tg=sig, three_sigma_band_tg=m3, source="closure_final.json estimator/posterior_3sig_band_tg",
                            cases=rule)
zc_paper = rule["30x365x33"]["z_cut"]

# ---- 2. closure table recount -------------------------------------------------------------------------------
rec = {}
for name in ("final_band", "final_window"):
    rec[name] = {}
    for mass, t in clo["tests"][name].items():
        m, s = np.array(t["masses_tg"]), np.array(t["posterior_sigmas_tg"])
        z = m / s
        rec[name][mass] = dict(n=int(len(m)), n_above_3sigma=int((z > 3).sum()), n_above_4p54=int((z > 4.54).sum()),
                               n_above_exact_cut=int((z > zc_paper).sum()),
                               archived_p_detect_3sig=t["p_detect_3sig"], archived_p_detect_4p54sig=t["p_detect_4p54sig"],
                               gaussian_p_at_cut=float(norm.sf(zc_paper - float(mass) / sig)))
res["closure_recount"] = rec

# ---- 3. ACE-FTS null series ---------------------------------------------------------------------------------
df = pd.read_csv(ROOT / "outputs/ace_v52/nulltest_diagnostics_perocc.csv")
df["t"] = pd.to_datetime(df["date"]).map(lambda d: d.year + (d.dayofyear - 0.5) / 365.25)
df = df.sort_values("date", kind="stable").reset_index(drop=True)   # full time stamp, as ace_nulltest_diagnostics.py
M, t, yr = df["M_full"].to_numpy(), df["t"].to_numpy(), df["year"].to_numpy()
years = np.unique(yr)


def lag1(x):
    x = x - x.mean()
    return float((x[:-1] * x[1:]).sum() / (x * x).sum())


lr = linregress(t, M)
groups = [np.flatnonzero(yr == y) for y in years]
slopes = np.empty(B)
for b in range(B):
    idx = np.concatenate([groups[g] for g in RNG.integers(0, len(groups), len(groups))])
    slopes[b] = np.polyfit(t[idx], M[idx], 1)[0]
ymed = {int(y): float(np.median(M[yr == y])) for y in years}
Md = M - np.array([ymed[int(y)] for y in yr])
res["ace_null_series"] = dict(
    source="outputs/ace_v52/nulltest_diagnostics_perocc.csv column M_full (slant-fit convention, Tg slant)",
    n=int(len(M)), n_seasons=int(len(years)), median_tg_slant=float(np.median(M)),
    drift_tg_per_decade=float(lr.slope * 10), drift_se_ols_tg_per_decade=float(lr.stderr * 10),
    drift_se_whole_season_bootstrap_tg_per_decade=float(slopes.std(ddof=1) * 10),
    drift_ci95_bootstrap_tg_per_decade=[float(np.percentile(slopes, 2.5) * 10), float(np.percentile(slopes, 97.5) * 10)],
    lag1_time_ordered=lag1(M), lag1_season_demeaned=lag1(Md),
    max_z_formal_about_zero=float(np.max(M / df["sM_full"].to_numpy())),
    tail_note="101 cases bound the exceedance probability of a 3-sigma cut, not the tail probability 1/N of the cutoff",
    tail_probability_at_cut=float(norm.sf(zc_paper)), expected_exceedances_in_101=float(101 * norm.sf(zc_paper)))

# ---- 4. campaign gain under repetition of the event pattern ---------------------------------------------------
lat = json.load(open(ROOT / "outputs/latitude_declared_level.json"))
camp = lat["campaign"]
rep = {}
for orbit, d in camp["exact20_reference_floor"].items():
    r0 = d["rho_0.000"]
    n_ev = camp["events"][orbit]["n_per_year"]
    s_f, s_1 = r0["sigma_camp_Tg"], r0["sigma_camp_1D_Tg"]
    # independent events: information sums add, so k identical patterns multiply S_ff and S_11 by k
    rep[orbit] = dict(events_per_year=n_ev, gain_one_pattern=r0["gain"],
                      **{f"k{k}": dict(sigma_camp_tg=s_f / np.sqrt(k), sigma_camp_1D_tg=s_1 / np.sqrt(k),
                                       gain=float((s_1 / np.sqrt(k)) / (s_f / np.sqrt(k)))) for k in (1, 2, 4)})
    # shared error (archived Eq.-6-weights entries): the common component does not average down
    rep[orbit]["shared_error_archived"] = {k: dict(sigma_camp_tg=v["eq6_weights_true_cov"]["sigma_camp_Tg"], sigma_c_tg=v["sigma_c_Tg"],
                                                   gain_eq6_weights=v["eq6_weights_true_cov"]["gain"])
                                           for k, v in d.items() if k.startswith("rho_") and k != "rho_0.000"}
# direct numerical check on a synthetic latitude pattern with the archived event latitudes (f, sigma arbitrary but fixed)
phi = np.array(camp["events"]["ISS-like"]["lat_deg"])
f_e = 0.3 + 3.5 * np.exp(-0.5 * ((np.abs(phi) - 41.0) / 6.0) ** 2)
s_e = 0.035 * (1 + 0.2 * np.cos(np.deg2rad(phi)))
g = lambda f, s: float(np.sqrt(np.sum(f ** 2 / s ** 2) / np.sum(1 / s ** 2)))
rep["direct_check_synthetic_pattern"] = dict(gain_one=g(f_e, s_e), gain_two=g(np.tile(f_e, 2), np.tile(s_e, 2)),
                                             sigma_ratio_two_over_one=float(np.sqrt(np.sum(f_e ** 2 / s_e ** 2) / np.sum(np.tile(f_e, 2) ** 2 / np.tile(s_e, 2) ** 2))))
res["campaign_repetition"] = rep

# ---- 5. multi-tangent shell values ----------------------------------------------------------------------------
mt = json.load(open(ROOT / "outputs/multitangent_retrieval.json"))["scenarios"]
res["multitangent_20km_shell_3sigma_tg"] = dict(
    point=mt["sulfate_per_shell_base"]["mmin_3sig_20km_tg"],
    fov_0p5km_5subrays=mt["sulfate_per_shell_fov_0.5km_5subrays"]["mmin_3sig_20km_tg"],
    fov_0p5km_3subrays=mt["sulfate_per_shell_fov_0.5km"]["mmin_3sig_20km_tg"],
    fov_1km_9subrays=mt["sulfate_per_shell_fov_1km_9subrays"]["mmin_3sig_20km_tg"],
    fov_1km_5subrays=mt["sulfate_per_shell_fov_1km"]["mmin_3sig_20km_tg"],
    fov_1km_1km_shells=mt["sulfate_per_shell_fov_1km_1km_shells"]["mmin_3sig_20km_tg"])

OUT.write_text(json.dumps(res, indent=1))
r = rule["30x365x33"]
print(f"searches/yr {r['searches_per_year']:.0f}: z_c {r['z_cut']:.3f}, mass at cut {r['mass_at_cut_tg']:.4f} Tg, "
      f"P(0.100 Tg) {r['p_cross_at_0p100_tg']:.3f}, P(3 sigma) {r['p_cross_at_3sigma']:.3f}, 90 % at {r['mass_90pct_tg']:.4f} Tg")
for mass, v in rec["final_band"].items():
    print(f"closure band {mass} Tg: >3 sigma {v['n_above_3sigma']}/100, >4.54 {v['n_above_4p54']}/100, Gaussian P at cut {v['gaussian_p_at_cut']:.3f}")
a = res["ace_null_series"]
print(f"null: median {a['median_tg_slant']:+.4f} Tg slant, drift {a['drift_tg_per_decade']:+.4f} +- {a['drift_se_whole_season_bootstrap_tg_per_decade']:.4f} "
      f"(OLS {a['drift_se_ols_tg_per_decade']:.4f}) Tg/decade, lag-1 {a['lag1_time_ordered']:.3f} (season-demeaned {a['lag1_season_demeaned']:+.3f})")
for o in ("ISS-like", "dedicated 70"):
    print(f"campaign {o}: gain {rep[o]['k1']['gain']:.3f} / {rep[o]['k2']['gain']:.3f} / {rep[o]['k4']['gain']:.3f} for 1 / 2 / 4 patterns; "
          f"sigma_camp {rep[o]['k1']['sigma_camp_tg']:.2e} -> {rep[o]['k2']['sigma_camp_tg']:.2e} Tg")
print("multi-tangent:", {k: round(v, 4) for k, v in res["multitangent_20km_shell_3sigma_tg"].items()})
