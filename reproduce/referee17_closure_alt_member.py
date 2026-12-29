"""referee17_closure_alt_member.py -- referee report 17 (paper 1), comment 3: the Biermann-member row of the
model-mismatch closure tests with the alternate member in EVERY row of the truth.

reproduce/closure_final.py builds the truth of that row with the Biermann 70 wt%, 215 K member on the 15
elements of 7.8-9.3 um and on the triplet; the 32 elements beyond the ozone core keep the nominal member
(truth_rows returns REF.K_mir[outer] @ x).  Here the two 33-draw cases (0 and 0.1 Tg per shell) are replayed
from the archived random stream (seed 76; the draws of the preceding tests are consumed without fitting),
first as archived, which must reproduce outputs/closure_final.json, and then with the sulfate and gray
columns of the 32 elements taken from the alternate member too (the cached profiles of
reproduce/adopted_robustness.py, outputs/adopted_robustness_profiles.npz, entry biermann_bg).  The random
stream, the masks and the estimator are the same in both.

Run from the repo root (about 4 min):  python reproduce/referee17_closure_alt_member.py
Writes outputs/referee17_closure_alt_member.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))

import closure_final as CF                                         # noqa: E402

E, C, cbt = CF.E, CF.C, CF.cbt
REF, outer = CF.REF, CF.outer
OUT = ROOT / "outputs/referee17_closure_alt_member.json"
ARCH = json.load(open(ROOT / "outputs/closure_final.json"))
log = CF.log
t0 = time.time()


class Skip:
    """consumes the random stream of a test without fitting."""

    def __init__(self, rows):
        self.rows = rows

    def fit(self, y_obs):
        return np.zeros(C.N_STATE), np.eye(C.N_STATE), dict(converged=True, n_iter=0)


_log = CF.log
CF.log = lambda *a, **k: None                                       # the skipped tests print nothing
rng = np.random.default_rng(ARCH["seed"])
masses = (0.0, 0.05, 0.1, 0.2)
CF.run(Skip("band"), rng, ARCH["ndraw"], masses, CF.L_draw_band, "skip")
CF.run(Skip("window"), rng, ARCH["ndraw"], masses, CF.L_draw_win, "skip")
CF.run(Skip("window"), rng, ARCH["ndraw"], masses, CF.L_draw_spec, "skip")
CF.run(Skip("band"), rng, ARCH["nvar"], (0.0, 0.1), CF.L_draw_band, "skip", prior_scale=2.0, T_sig=4.0, cfc_sig=0.06)
CF.log = _log
state = rng.bit_generator.state
log(f"random stream advanced to the Biermann-member test ({time.time()-t0:.0f} s)")

# ---------------------------------------------------------------- alternate member on the 32 elements beyond the ozone core
alt = CF.alt_member_profiles("B70T215")                               # (6, nz, n_coarse), (6, nz, 3): what closure_final.py uses
cache = np.load(ROOT / "outputs/adopted_robustness_profiles.npz", allow_pickle=True)["biermann_bg"].item()
# the cached entry is the same background on the three wavelength sets; its coarse and triplet parts must equal the truth of the archive
assert np.allclose(cache["c"], alt[0][1:], rtol=1e-10, atol=0.0) and np.allclose(cache["t"], alt[1][1:], rtol=1e-10, atol=0.0)
tm_alt = E.TangentModel(20e3, bg_profiles=(np.vstack([C.prof_c[:1], cache["c"]]), np.vstack([C.prof_o[:1], cache["o"]]),
                                            np.vstack([C.prof_t[:1], cache["t"]])), with_lines=False)
K_out_alt = tm_alt.K_mir[outer]
assert np.array_equal(K_out_alt[:, C.I_SIL], REF.K_mir[outer][:, C.I_SIL])        # the silica column is unchanged
rel = np.abs(K_out_alt[:, C.I_AER][:, 1] / REF.K_mir[outer][:, C.I_AER][:, 1] - 1.0)
log(f"sulfate amplitude column beyond the ozone core, alternate / nominal member - 1: median {np.median(rel):.3f}, max {rel.max():.3f}")

_truth_rows = CF.truth_rows


def truth_rows_complete(xt, dtau, tau_aer=None, Kt_true=None, dtau_shape=None):
    y_win, _, y_tri = _truth_rows(xt, dtau, tau_aer, Kt_true, dtau_shape)
    return y_win, K_out_alt @ xt, y_tri


def replay(label):
    r = np.random.default_rng(ARCH["seed"]); r.bit_generator.state = state
    return CF.run(CF.FINAL, r, ARCH["nvar"], (0.0, 0.1), CF.L_draw_band, label, alt=alt)


as_archived = replay("Biermann member, 7.8-9.3 um and triplet (as archived)")
ref = ARCH["tests"]["misspecification_final_band"]["alt_sulfate_member_B70T215"]
max_diff = max(float(np.abs(np.array(as_archived[m]["masses_tg"]) - np.array(ref[m]["masses_tg"])).max()) for m in ("0.0", "0.1"))
log(f"replay against outputs/closure_final.json: max |mass difference| = {max_diff:.1e} Tg")
assert max_diff < 1e-9, max_diff
CF.truth_rows = truth_rows_complete
complete = replay("Biermann member in every row of the truth")
CF.truth_rows = _truth_rows

keys = ("bias_median", "bias_mean", "sd", "robust_sd", "posterior_sigma_median", "coverage_1sig", "coverage_1sig_ci95", "coverage_2sig",
        "coverage_2sig_ci95", "p_detect_3sig", "p_detect_3sig_ci95", "p_detect_4p54sig", "p_detect_4p54sig_ci95", "n_converged", "n")
arch = dict(script="reproduce/referee17_closure_alt_member.py", referee_report=17, comment=3, seed=ARCH["seed"], nvar=ARCH["nvar"],
            replay_max_abs_mass_difference_tg=max_diff,
            sulfate_column_outer_alt_over_nominal_minus_1=dict(median=float(np.median(rel)), max=float(rel.max())),
            as_archived={m: {k: as_archived[m][k] for k in keys} for m in as_archived},
            complete_perturbation={m: {k: complete[m][k] for k in keys} for m in complete},
            complete_perturbation_draws={m: dict(masses_tg=complete[m]["masses_tg"], posterior_sigmas_tg=complete[m]["posterior_sigmas_tg"],
                                                 convergence_flags=complete[m]["convergence_flags"]) for m in complete},
            note="as_archived: alternate member on the 15 elements of 7.8-9.3 um and on the triplet (closure_final.py); complete_perturbation: also on the 32 elements beyond the ozone core; same random stream, masks and estimator; all draws retained",
            runtime_s=time.time() - t0)
with open(OUT, "w") as f:
    json.dump(arch, f, indent=1)
for m in ("0.0", "0.1"):
    log(f"M = {m}: median bias {as_archived[m]['bias_median']:+.5f} -> {complete[m]['bias_median']:+.5f}; mean {as_archived[m]['bias_mean']:+.5f} -> {complete[m]['bias_mean']:+.5f}; "
        f"SD {as_archived[m]['sd']:.4f} -> {complete[m]['sd']:.4f}")
log("archived ->", OUT, f"({arch['runtime_s']:.0f} s)")
