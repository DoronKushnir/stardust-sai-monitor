"""
referee17_ash_enlarged_rows.py -- per-spectrum rows of the ash positive control for the nominal and the enlarged
background families, and occultation-clustered intervals (referee report 17, comment 1).

The producer reproduce/ace_ash_positive_control.py archives per-spectrum rows for the nominal background only and
summaries for the enlarged families.  This script refits the same spectra with the producer's own functions
(imported, not copied) and writes every row:

  family   background columns                                   parameters, ash-only / joint (silica + ash)
  nominal  sulfate amplitude, radius, width + constant           5 / 6
  250_1.2  nominal + second sulfate mode (amplitude, r, sigma)   8 / 9
  150_1.4  the same with the other second mode                   8 / 9
  1500_1.8 the micron-sized mode of the former calibration       8 / 9   (recorded, not used in the paper)

Which fit defines which count (as in the producer):
  ash above 3 sigma        z = N_ash / sN_ash of the ash-only fit (background + ash, no silica)
  ash shape preferred      dchi2 of the ash-only fit > dchi2 of the silica-only fit, both against the background fit
  silica with ash          M_sil_b of the joint fit (background + silica + ash)
  scaled significance      z / sqrt(chi2red of the ash-only fit); 'floor1' bounds the scale below by one

Clustered interval: the 41 ash occultations (56 spectra) are resampled with replacement as clusters, the 101 null
occultations (one spectrum each, the same family) independently, N_BOOT draws, seed SEED.  Reported: percentile 95 %
intervals of the ash median, the null median and their difference (the offset relative to the matched null).  The
null is matched in the fitted family only: its spectra are the quiet tropical ~20.5-km occultations, not plume air.

Outputs
  outputs/ace_v52/referee17_ash_enlarged_rows.csv    per spectrum and family (ash and null samples)
  outputs/ace_v52/referee17_ash_enlarged_rows.json   counts, medians, clustered intervals, check against the archive
Run from the repo root (needs the local ACE extract data/ace/v52_subset; ~3 min):
  python reproduce/referee17_ash_enlarged_rows.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for p in (_ROOT, _HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ace_ash_positive_control as P  # noqa: E402
import ace_fullspectrum_retrieval as F  # noqa: E402

OUT = _ROOT / "outputs" / "ace_v52"
N_BOOT, SEED = 5000, 17
FAMILIES = (("nominal", None), ("250_1.2", (250.0, 1.2)), ("150_1.4", (150.0, 1.4)), ("1500_1.8", (1500.0, 1.8)))


def robust(x):
    x = np.asarray(x, float)
    med = np.median(x)
    return float(med), float(1.4826 * np.median(np.abs(x - med)))


def main():
    nu = F.reference_grid()
    bases = F.build_bases(nu)
    nb = len(P.NAMES_BG)
    Jshape = F.basis_columns(P.H_SHAPE, P.H_REF_SHAPE, bases, nu, P.NAMES_BG + ("sil",))
    cols_bg, col_sil = [Jshape[:, i] for i in range(nb)], Jshape[:, nb]
    col_ash = P.ash_cross_section_cm2(nu, P.load_ri(P.ASH_RI["calbuco"]), P.RM_ASH_UM, P.S_ASH)

    lec = {}
    for fn in ("data_pcc.txt", "data_calbuco.txt"):
        with open(P.ZEN / fn) as f:
            hdr = f.readline().split()
            for line in f:
                v = line.split()
                if v:
                    d = dict(zip(hdr, v))
                    lec[(d["occ"], round(float(d["alt"]), 1))] = float(d["Nl_ash"])
    flagged = []
    with open(P.ZEN / "ash-sulfate_missionwide.txt") as f:
        f.readline()
        for line in f:
            v = line.split()
            if len(v) >= 3 and (F.DATA / "residual" / v[0]).is_dir():
                flagged.append((v[0], round(float(v[1]), 1), v[2]))
    keep = set(str(o) for o in np.load(F.SIDE / "matrix_19_22.npz", allow_pickle=True)["occs"])

    ash_data = [(occ, alt, tag, P.self_calibrated(occ, alt, nu)) for occ, alt, tag in flagged]
    ash_data = [a for a in ash_data if a[3] is not None]
    null_data = []
    for d in sorted((F.DATA / "residual").iterdir()):
        if d.name in keep:
            got = F.occultation_data(d.name, nu)
            if got is not None:
                null_data.append((d.name,) + tuple(got))

    rows = []
    for fam, mode in FAMILIES:
        b2 = P.second_mode_bases(nu, *mode) if mode else None
        extra = []
        if mode:
            J2 = F.basis_columns(P.H_SHAPE, P.H_REF_SHAPE, b2, nu, ("c", "jrc", "jsc"))
            extra = [J2[:, i] for i in range(3)]
        n_bg = nb + len(extra) + 1
        for occ, alt, tag, (tau, h_ref) in ash_data:
            r = P.fit_family(tau, nu, cols_bg + extra, col_sil, col_ash)
            if r is None:
                continue
            row = dict(family=fam, sample="ash", occ=occ, alt=alt, tag=tag, h_ref=h_ref, n_par_ash_only=n_bg + 1,
                       n_par_joint=n_bg + 2)
            row.update({k: v for k, v in r.items() if not k.startswith("_")})
            row["lec_Nl_ash"] = lec.get((occ, alt), np.nan)
            rows.append(row)
        for occ, h, tau, h_ref in null_data:
            Jh = F.basis_columns(h, h_ref, bases, nu, P.NAMES_BG + ("sil",))
            ex = []
            if mode:
                Jh2 = F.basis_columns(h, h_ref, b2, nu, ("c", "jrc", "jsc"))
                ex = [Jh2[:, i] for i in range(3)]
            r = P.fit_family(tau, nu, [Jh[:, i] for i in range(nb)] + ex, Jh[:, nb], col_ash)
            if r is None:
                continue
            row = dict(family=fam, sample="null", occ=occ, alt=h, tag="null", h_ref=h_ref, n_par_ash_only=n_bg + 1,
                       n_par_joint=n_bg + 2)
            row.update({k: v for k, v in r.items() if not k.startswith("_")})
            row["lec_Nl_ash"] = np.nan
            rows.append(row)

    keys = list(rows[0])
    with open(OUT / "referee17_ash_enlarged_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---- summaries ------------------------------------------------------------------------------------------
    def arr(rs, k):
        return np.array([r[k] for r in rs], float)

    rng = np.random.default_rng(SEED)
    summ = dict(script="reproduce/referee17_ash_enlarged_rows.py", n_boot=N_BOOT, seed=SEED,
                definitions=dict(ash_gt3="N_ash/sN_ash > 3 in the ash-only fit (background + ash)",
                                 prefer_ash="dchi2_ash > dchi2_sil, ash-only and silica-only fits against the background fit",
                                 silica_with_ash="M_sil_b of the joint fit (background + silica + ash), Tg-equivalent, null-test slant convention",
                                 scaled="z / sqrt(chi2red_ash); floor1: z / sqrt(max(chi2red_ash, 1))",
                                 clustered="occultations resampled with replacement as clusters; ash and null independently; percentile 95 %"),
                families={})
    for fam, _ in FAMILIES:
        e = {}
        samples = {}
        for lab in ("ash", "null"):
            rs = [r for r in rows if r["family"] == fam and r["sample"] == lab]
            samples[lab] = rs
            z = arr(rs, "N_ash") / arr(rs, "sN_ash")
            c2 = arr(rs, "chi2red_ash")
            zs, zf = z / np.sqrt(c2), z / np.sqrt(np.maximum(c2, 1.0))
            zsil_b = arr(rs, "M_sil_b") / arr(rs, "sM_sil_b")
            d = dict(n=len(rs), n_occ=len(set(r["occ"] for r in rs)), n_par_ash_only=rs[0]["n_par_ash_only"],
                     n_par_joint=rs[0]["n_par_joint"],
                     n_ash_gt3=int(np.sum(z > 3)), n_ash_gt3_scaled=int(np.sum(zs > 3)),
                     n_ash_gt3_scaled_floor1=int(np.sum(zf > 3)),
                     z_ash_median=float(np.median(z)), z_ash_median_scaled=float(np.median(zs)),
                     z_ash_median_scaled_floor1=float(np.median(zf)),
                     n_prefer_ash=int(np.sum(arr(rs, "dchi2_ash") > arr(rs, "dchi2_sil"))),
                     chi2red_S_median=float(np.median(arr(rs, "chi2red_S"))),
                     chi2red_ash_median=float(np.median(c2)),
                     chi2red_both_median=float(np.median(arr(rs, "chi2red_both"))),
                     n_sil_only_negative=int(np.sum(arr(rs, "M_sil") < 0)),
                     n_sil_only_gt3=int(np.sum(arr(rs, "M_sil") / arr(rs, "sM_sil") > 3)),
                     n_sil_both_negative=int(np.sum(arr(rs, "M_sil_b") < 0)),
                     n_sil_both_abs_gt3=int(np.sum(np.abs(zsil_b) > 3)),
                     sM_sil_both_median=float(np.median(arr(rs, "sM_sil_b"))))
            d["M_sil_median"], d["M_sil_robust_sd"] = robust(arr(rs, "M_sil"))
            d["M_sil_both_median"], d["M_sil_both_robust_sd"] = robust(arr(rs, "M_sil_b"))
            e[lab] = d
        # clustered resampling
        A, N = samples["ash"], samples["null"]
        occs = sorted(set(r["occ"] for r in A))
        by = {o: np.array([r["M_sil_b"] for r in A if r["occ"] == o]) for o in occs}
        mn = arr(N, "M_sil_b")
        ba, bn = np.empty(N_BOOT), np.empty(N_BOOT)
        for i in range(N_BOOT):
            pick = rng.integers(0, len(occs), len(occs))
            ba[i] = np.median(np.concatenate([by[occs[j]] for j in pick]))
            bn[i] = np.median(mn[rng.integers(0, len(mn), len(mn))])
        pc = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
        e["clustered"] = dict(ash_median=e["ash"]["M_sil_both_median"], ash_ci95=pc(ba), ash_boot_sd=float(ba.std(ddof=1)),
                              null_median=e["null"]["M_sil_both_median"], null_ci95=pc(bn), null_boot_sd=float(bn.std(ddof=1)),
                              offset=e["ash"]["M_sil_both_median"] - e["null"]["M_sil_both_median"],
                              offset_ci95=pc(ba - bn), offset_boot_sd=float((ba - bn).std(ddof=1)))
        m = np.isfinite(arr(A, "lec_Nl_ash"))
        e["lecours_compare"] = dict(n=int(m.sum()), ratio_median=float(np.median(arr(A, "N_ash")[m] / arr(A, "lec_Nl_ash")[m])),
                                    n_ours_larger=int(np.sum(arr(A, "N_ash")[m] > arr(A, "lec_Nl_ash")[m])),
                                    n_ours_positive=int(np.sum(arr(A, "N_ash")[m] > 0)))
        summ["families"][fam] = e
        c = e["clustered"]
        print(f"{fam:9s} par {e['ash']['n_par_ash_only']}/{e['ash']['n_par_joint']}  ash>3: {e['ash']['n_ash_gt3']}/{e['ash']['n']} "
              f"(scaled {e['ash']['n_ash_gt3_scaled']}, floor1 {e['ash']['n_ash_gt3_scaled_floor1']}); null {e['null']['n_ash_gt3']}/{e['null']['n']} "
              f"(scaled {e['null']['n_ash_gt3_scaled']}, floor1 {e['null']['n_ash_gt3_scaled_floor1']}); prefer ash {e['ash']['n_prefer_ash']}; "
              f"chi2red S/ash/both {e['ash']['chi2red_S_median']:.2f}/{e['ash']['chi2red_ash_median']:.2f}/{e['ash']['chi2red_both_median']:.2f}\n"
              f"          silica with ash: ash {c['ash_median']:+.4f} [{c['ash_ci95'][0]:+.4f}, {c['ash_ci95'][1]:+.4f}]  "
              f"null {c['null_median']:+.4f} [{c['null_ci95'][0]:+.4f}, {c['null_ci95'][1]:+.4f}]  "
              f"offset {c['offset']:+.4f} [{c['offset_ci95'][0]:+.4f}, {c['offset_ci95'][1]:+.4f}]; "
              f"silica-only negative {e['ash']['n_sil_only_negative']}/{e['ash']['n']}, >3 sigma {e['ash']['n_sil_only_gt3']}")

    # ---- check: the nominal rows against the archived per-spectrum file -----------------------------------------
    arch = {}
    with open(OUT / "ash_positive_control.csv") as f:
        for r in csv.DictReader(f):
            arch[(r["sample"], r["occ"], round(float(r["alt"]), 1))] = r
    dmax, nchk = 0.0, 0
    for r in rows:
        if r["family"] != "nominal":
            continue
        a = arch[(r["sample"], r["occ"], round(float(r["alt"]), 1))]
        for k in ("M_sil", "N_ash", "M_sil_b", "chi2red_ash", "chi2red_both"):
            dmax = max(dmax, abs(r[k] - float(a[k])) / max(abs(float(a[k])), 1e-30))
        nchk += 1
    summ["check_nominal_against_archive"] = dict(n_rows=nchk, max_relative_difference=dmax)
    print(f"nominal rows against outputs/ace_v52/ash_positive_control.csv: {nchk} rows, max relative difference {dmax:.2e}")
    with open(OUT / "referee17_ash_enlarged_rows.json", "w") as f:
        json.dump(summ, f, indent=1)


if __name__ == "__main__":
    main()
