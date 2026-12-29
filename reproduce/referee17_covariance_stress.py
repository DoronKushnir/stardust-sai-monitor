"""referee17_covariance_stress.py -- referee report 17 (paper 1), comment 2: the adopted discrepancy
correlation against the covariance of the released held-year prediction errors, at FIXED gain.

The adopted model (Table 2, reproduce/uncertainty_model.py, reproduce/adopted_model_engine.py) takes the
marginal discrepancy errors from the held-year prediction errors of the ACE-FTS residual product on the
design grid (data/ace_floor/w0p1_c880/19_22_<element>um_scores.csv, one error per occultation and element)
and their inter-element correlation from another estimator, the post-fit residuals of the null fits
(outputs/ace_v52/nulltest_resolution.json), through a Gaussian of length 0.19 um.

What is computed here (20-km tangent, band of 47 elements with the triplet, flat aerosol prior):

 1. The 47 held-year error files joined on occultation; the complete rows, their standard deviations
    against the design inputs, the sample correlation matrix and its medians by separation, next to the
    post-fit null values and the adopted Gaussian.
 2. The fixed-gain stress test: the published silica gain row is held, the discrepancy correlation matrix
    is replaced by the held-year sample correlations with the adopted marginal errors, every other term is
    kept.  Component by component (shell-equivalent Tg, 1 sigma) and the 3-sigma total.
 3. Whole-year resampling of the fixed-gain scores (descriptive central 95 % range of the 3-sigma total).
 4. Gain reoptimized on the same sample covariance (in-sample, overfits), and the Gaussian of length 0.142 um.
 5. A regularized estimate tested out of sample (reply only): for every held year the correlation matrix is
    estimated from the other years, shrunk towards the adopted Gaussian, the gain recomputed, and the gain
    applied to the error vectors of the held year.  The error vectors of the training years are themselves
    predictions from models whose training years overlap the held year, so the folds are not fully independent.

Run from the repo root (about 20 s):  python reproduce/referee17_covariance_stress.py
Writes outputs/referee17_covariance_stress.json
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))

import adopted_model_engine as E                                  # noqa: E402

C = E.C
REF, RHO = E.REF, E.REF.rho
OUT = ROOT / "outputs/referee17_covariance_stress.json"
FLOOR = ROOT / "data/ace_floor/w0p1_c880"
log = E.log
t0 = time.time()
n_mir, band_el = E.n_mir, E.band_el

# ---------------------------------------------------------------- 1. held-year prediction errors, joined on occultation
cols, years = {}, {}
for c in band_el:
    with open(FLOOR / f"19_22_{c:g}um_scores.csv") as f:
        rows = list(csv.DictReader(f))
    cols[float(c)] = {r["occultation"]: float(r["error_od"]) for r in rows}
    years.update({r["occultation"]: int(float(r["decimal_year"])) for r in rows})
occ = sorted(set.intersection(*[set(v) for v in cols.values()]))
Eerr = np.array([[cols[float(c)][o] for c in band_el] for o in occ])                  # (n_occ, 47) OD
yr = np.array([years[o] for o in occ])
n_occ = len(occ)
sd_held = Eerr.std(axis=0, ddof=1)
R_emp = np.corrcoef(Eerr, rowvar=False)
D_EL = E.D_EL


def lag_median(R, lag):
    i, j = np.where(np.isclose(D_EL, lag) & (np.arange(n_mir)[:, None] < np.arange(n_mir)[None, :]))
    return float(np.median(R[i, j])), int(len(i))


UM = E.UM
post_fit = {k: float(v) for k, v in UM["correlation"]["measured"].items()}
lags = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
lag_tab = {}
for L in lags:
    m, n = lag_median(R_emp, L)
    lag_tab[f"{L:.2f}"] = dict(held_year_median=m, n_pairs=n, post_fit_null_median=post_fit.get(f"{L:.2f}"),
                               adopted_gaussian=float(np.exp(-(L / E.ELL) ** 2)))
ix = {round(float(c), 2): k for k, c in enumerate(band_el)}
near = dict(r_870_880=float(R_emp[ix[8.7], ix[8.8]]), r_880_890=float(R_emp[ix[8.8], ix[8.9]]),
            adopted_gaussian_0p1=float(np.exp(-(0.1 / E.ELL) ** 2)))
log(f"[1] {n_occ} complete rows over {len(set(yr))} years; max |SD(held-year) - design input| = {np.abs(sd_held - E.s_meas_od).max():.2e} OD")
log("    median correlation at 0.1/0.2/0.3 um: held-year " + "/".join(f"{lag_tab[f'{L:.2f}']['held_year_median']:.3f}" for L in (0.1, 0.2, 0.3))
    + "; post-fit null " + "/".join(f"{post_fit[f'{L:.2f}']:.3f}" for L in (0.1, 0.2, 0.3)) + f"; post-fit at 0.8 um {post_fit['0.80']:.3f}")
log(f"    8.7/8.8 {near['r_870_880']:.3f}, 8.8/8.9 {near['r_880_890']:.3f} (adopted Gaussian {near['adopted_gaussian_0p1']:.3f})")

# ---------------------------------------------------------------- 2. the fixed-gain stress test
s_meas = E.s_meas_od
S_rad = np.diag((np.exp(REF.y_mir / 2.0) / E.S_CAP) ** 2)
S_line = np.zeros((n_mir, n_mir)); S_line[np.ix_(E.win, E.win)] = REF.C_line_win
S_a = np.linalg.inv(E.S_A_INV)


def disc(R):
    return np.outer(s_meas, s_meas) * R


def solve(S_disc):
    """gain row of the silica amplitude and the joint posterior for the band with the triplet."""
    s, S_hat, G, K, S = E.joint_sigma(REF, S_mir=S_rad + S_line + S_disc, return_all=True)
    return s, G, K


def components(G, K, S_disc):
    """1-sigma contributions (shell-equivalent Tg) of every term to the silica error of the linear estimator with gain G."""
    g = G[E.I_SIL]; gm, gt = g[:n_mir], g[n_mir:]
    a = (np.eye(K.shape[1]) - G @ K)[E.I_SIL]
    v = dict(radiometric=gm @ S_rad @ gm, line=gm @ S_line @ gm, discrepancy=gm @ S_disc @ gm, triplet=gt @ REF.S_tri @ gt,
             prior=a @ S_a @ a)
    out = {k: float(np.sqrt(max(x, 0.0)) * RHO) for k, x in v.items()}
    out["combined"] = float(np.sqrt(sum(v.values())) * RHO)
    out["three_sigma"] = 3 * out["combined"]
    return out


s_ad, G_ad, K_ad = solve(disc(E.R_GAUSS))
adopted = components(G_ad, K_ad, disc(E.R_GAUSS))
assert abs(adopted["combined"] - s_ad * RHO) < 1e-9 * adopted["combined"] + 1e-6, (adopted["combined"], s_ad * RHO)
stress = components(G_ad, K_ad, disc(R_emp))
g_mir = G_ad[E.I_SIL][:n_mir]
other_var = (adopted["combined"] ** 2 - adopted["discrepancy"] ** 2)
log(f"[2] adopted gain: " + ", ".join(f"{k} {v:.6f}" for k, v in adopted.items()))
log(f"    fixed gain, held-year correlations: discrepancy {stress['discrepancy']:.5f} Tg (adopted {adopted['discrepancy']:.5f}), 3 sigma {stress['three_sigma']:.5f} Tg")

# ---------------------------------------------------------------- 3. whole-year resampling of the fixed-gain scores
# scores scaled to the adopted marginal errors (they agree with the held-year standard deviations to the tolerance of step 1)
score = (Eerr / sd_held * s_meas) @ g_mir * RHO
uy = np.array(sorted(set(yr)))
rng = np.random.default_rng(17)
boot = []
for _ in range(3000):
    pick = rng.choice(uy, size=len(uy), replace=True)
    s = np.concatenate([score[yr == y] for y in pick])
    boot.append(3 * np.sqrt(np.var(s, ddof=1) + other_var))
boot = np.array(boot)
resamp = dict(n_years=int(len(uy)), rows_per_year={int(y): int(np.sum(yr == y)) for y in uy}, n_resamples=3000, seed=17,
              sd_scores_tg=float(np.std(score, ddof=1)), three_sigma_p2p5=float(np.percentile(boot, 2.5)),
              three_sigma_p97p5=float(np.percentile(boot, 97.5)), three_sigma_median=float(np.median(boot)))
log(f"[3] whole-year resampling ({len(uy)} years, 3000 draws): 3 sigma {resamp['three_sigma_p2p5']:.4f}-{resamp['three_sigma_p97p5']:.4f} Tg (score SD {resamp['sd_scores_tg']:.5f})")

# ---------------------------------------------------------------- 4. reoptimized gain (in-sample) and the 0.142-um Gaussian
s_re, G_re, K_re = solve(disc(R_emp))
ELL_RC16 = float(UM["correlation"]["gaussian_l_rc16_um"])
R_142 = np.exp(-(D_EL / ELL_RC16) ** 2)
s_142, G_142, K_142 = solve(disc(R_142))
alt = dict(reoptimized_in_sample_three_sigma=3 * s_re * RHO, gaussian_0p142_three_sigma=3 * s_142 * RHO, gaussian_0p142_length_um=ELL_RC16,
           gaussian_0p142_gain_on_held_year_correlations=components(G_142, K_142, disc(R_emp))["three_sigma"],
           independent_gain_on_held_year_correlations=components(*solve(disc(np.eye(n_mir)))[1:], disc(R_emp))["three_sigma"])
log(f"[4] gain reoptimized on the sample covariance: {alt['reoptimized_in_sample_three_sigma']:.5f} Tg; Gaussian {ELL_RC16:.4f} um: {alt['gaussian_0p142_three_sigma']:.5f} Tg")
log(f"    gain of the 0.142-um Gaussian on the held-year correlations {alt['gaussian_0p142_gain_on_held_year_correlations']:.5f}; independent-floor gain {alt['independent_gain_on_held_year_correlations']:.5f}")

# ---------------------------------------------------------------- 5. regularized gain tested on held years (reply only)
Z = Eerr / sd_held * s_meas                                           # error vectors at the adopted marginals
cv = {}
for w in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):                            # weight of the adopted Gaussian in the shrunk correlation
    sc, other = np.empty(n_occ), []
    for y in uy:
        tr, te = yr != y, yr == y
        R_tr = np.corrcoef(Z[tr], rowvar=False)
        R_sh = (1 - w) * R_tr + w * E.R_GAUSS
        _, G, K = solve(disc(R_sh))
        sc[te] = Z[te] @ G[E.I_SIL][:n_mir] * RHO
        cmp_ = components(G, K, disc(R_sh))
        other.append((cmp_["combined"] ** 2 - cmp_["discrepancy"] ** 2, int(te.sum())))
    ov = float(np.average([o for o, _ in other], weights=[n for _, n in other]))
    # out-of-sample discrepancy variance: the mean over held years is not removed fold by fold; one overall mean is
    sd_oos = float(np.std(sc, ddof=1)); rms_oos = float(np.sqrt(np.mean(sc ** 2)))
    cv[f"{w:.2f}"] = dict(gaussian_weight=w, discrepancy_sd_out_of_sample_tg=sd_oos, discrepancy_rms_out_of_sample_tg=rms_oos,
                          other_terms_sd_tg=float(np.sqrt(ov)), three_sigma_out_of_sample_tg=float(3 * np.sqrt(sd_oos ** 2 + ov)),
                          three_sigma_out_of_sample_rms_tg=float(3 * np.sqrt(rms_oos ** 2 + ov)))
    log(f"[5] Gaussian weight {w:.2f}: held-year discrepancy SD {sd_oos:.5f} Tg, 3 sigma {cv[f'{w:.2f}']['three_sigma_out_of_sample_tg']:.5f} Tg")

arch = dict(script="reproduce/referee17_covariance_stress.py", referee_report=17, comment=2, rho=RHO,
            elements_um=[float(c) for c in band_el], n_complete_rows=n_occ, occultations=occ, years=yr.tolist(),
            max_abs_sd_difference_od=float(np.abs(sd_held - s_meas).max()),
            correlation_by_separation=lag_tab, near_feature=near, held_year_correlation_matrix=R_emp.tolist(),
            adopted_components_1sigma_tg=adopted, fixed_gain_stress_components_1sigma_tg=stress,
            fixed_gain_scores_tg=score.tolist(), whole_year_resampling=resamp, alternatives=alt,
            regularized_gain_held_year_test=dict(
                note="correlation from the training years shrunk towards the adopted Gaussian (weight = Gaussian share), gain recomputed, applied to the held year; the error vectors of the training years are predictions of models whose training years overlap the held year, so the folds are not independent; weight 1.00 is the adopted gain",
                by_weight=cv),
            note="the held-year errors are per-element prediction errors with their own exclusion masks and overlapping training years; their covariance mixes atmospheric variability, preprocessing and fit errors and is not an instrument covariance",
            runtime_s=time.time() - t0)
with open(OUT, "w") as f:
    json.dump(arch, f, indent=1)
log("archived ->", OUT, f"({arch['runtime_s']:.0f} s)")
