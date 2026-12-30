"""
referee18_ash_low_tangent.py -- the ash discriminator of the positive control applied to unflagged tropical spectra
at the altitudes of the flagged ash spectra (referee report 18, comment 2).

The positive control (reproduce/ace_ash_positive_control.py) fits the flagged ash spectra, 9-14.5 km, with templates
at one fixed geometry (20.5-km tangent, 33-km reference), and compares them with null occultations near 20.5 km.
That comparison is not matched in altitude.  This script asks how the same fixed discriminator behaves on spectra at
9-14.5 km that are NOT in the mission-wide ash list of Lecours et al. (2026): the lower tangents of the tropical
ensemble (20.1-25.0 N, June-August), paired with the ~20.5-km tangent of the same occultation.

Selection
  * occultations of the tropical ensemble (data/ace_floor/sample.csv extract) absent from the mission-wide ash list;
  * of these, the ones that pass the high-altitude null test (the 101 of data/ace/revision20260909/matrix_19_22.npz);
  * lower tangent: the spectrum at 9.0-14.5 km nearest H_LOW = 10.25 km (the median height of the flagged ash
    spectra), the lower of two equidistant ones; high tangent: the one nearest 20.5 km, the lower of two;
  * a second selection requires at least NBIN_MIN = 167 retained bins (the minimum of the flagged sample) in the
    lower spectrum before the nearest one is chosen.

Fit (identical to the enlarged family of the positive control, functions imported)
  * templates at the fixed 20.5 / 33 km geometry, background with the 250-nm second sulfate mode;
  * the within-occultation solar reference of the producer (median of the spectra at or above 30 km, at least two);
  * the producer's clipping rule and solver.

Counts per height: ash above 3 formal errors in the ash-only fit; the same after inflating the error by
sqrt(max(chi2red, 1)); both the inflated cut and a preference of the ash template over the silica template.

These lower tangents may hold tropospheric cloud, other gas residuals or unlabelled aerosol.  The counts are not a
false-positive rate.

Outputs
  outputs/ace_v52/referee18_ash_low_tangent.csv    per occultation and height
  outputs/ace_v52/referee18_ash_low_tangent.json   counts
Run from the repo root (needs the local ACE extract data/ace/v52_subset; ~1 min):
  python reproduce/referee18_ash_low_tangent.py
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
H_LOW, LOW_RANGE, H_HIGH = 10.25, (9.0, 14.5), 20.5
MODE = (250.0, 1.2)
NBIN_MIN = 167


def heights(occ):
    out = []
    for f in (F.DATA / "residual" / occ).iterdir():
        try:
            out.append(round(float(f.name.split(".", 1)[1].removesuffix(".gz")), 1))
        except ValueError:
            continue
    return sorted(out)


def main():
    nu = F.reference_grid()
    bases = F.build_bases(nu)
    nb = len(P.NAMES_BG)
    Jshape = F.basis_columns(P.H_SHAPE, P.H_REF_SHAPE, bases, nu, P.NAMES_BG + ("sil",))
    b2 = P.second_mode_bases(nu, *MODE)
    J2 = F.basis_columns(P.H_SHAPE, P.H_REF_SHAPE, b2, nu, ("c", "jrc", "jsc"))
    cols_bg = [Jshape[:, i] for i in range(nb)] + [J2[:, i] for i in range(3)]
    col_sil = Jshape[:, nb]
    col_ash = P.ash_cross_section_cm2(nu, P.load_ri(P.ASH_RI["calbuco"]), P.RM_ASH_UM, P.S_ASH)

    ash_occ = set()
    with open(P.ZEN / "ash-sulfate_missionwide.txt") as f:
        f.readline()
        for line in f:
            v = line.split()
            if v:
                ash_occ.add(v[0])
    with open(_ROOT / "data" / "ace_floor" / "sample.csv") as f:
        sample = [next(iter(r.values())) for r in csv.DictReader(f)]
    sample = [o for o in sample if (F.DATA / "residual" / o).is_dir()]
    null_ok = set(str(o) for o in np.load(F.SIDE / "matrix_19_22.npz", allow_pickle=True)["occs"])

    def fit(occ, alt):
        got = P.self_calibrated(occ, alt, nu)
        if got is None or got[1] < 30.0:            # the reference must come from >= 2 spectra at or above 30 km
            return None
        r = P.fit_family(got[0], nu, cols_bg, col_sil, col_ash)
        if r is None:
            return None
        z = r["N_ash"] / r["sN_ash"]
        zi = z / np.sqrt(max(r["chi2red_ash"], 1.0))
        return dict(alt=alt, h_ref=got[1], nbin=r["nbin"], mask_id=r["mask_id"], N_ash=r["N_ash"], sN_ash=r["sN_ash"], z_ash=z,
                    z_ash_inflated=zi, chi2red_ash=r["chi2red_ash"], dchi2_ash=r["dchi2_ash"],
                    dchi2_sil=r["dchi2_sil"], prefer_ash=bool(r["dchi2_ash"] > r["dchi2_sil"]),
                    M_sil_b=r["M_sil_b"], sM_sil_b=r["sM_sil_b"])

    unflagged = [o for o in sample if o not in ash_occ]
    n_low_spectra, occ_with_low = 0, []
    for occ in unflagged:
        low = [a for a in heights(occ) if LOW_RANGE[0] <= a <= LOW_RANGE[1]]
        n_low_spectra += len(low)
        if low:
            occ_with_low.append(occ)

    def run(nbin_min):
        rows = []
        for occ in occ_with_low:
            if occ not in null_ok:
                continue
            hs = heights(occ)
            low = sorted((a for a in hs if LOW_RANGE[0] <= a <= LOW_RANGE[1]), key=lambda a: (abs(a - H_LOW), a))
            hi_alt = sorted(hs, key=lambda a: (abs(a - H_HIGH), a))[0]
            rl = None
            for a in low:
                cand = fit(occ, a)
                if cand is not None and cand["nbin"] >= nbin_min:
                    rl = cand
                    break
                if nbin_min == 0:
                    break                               # the nearest spectrum or nothing
            rh = fit(occ, hi_alt)
            if rl is None or rh is None:
                continue
            for lab, r in (("low", rl), ("high", rh)):
                rows.append(dict(occ=occ, level=lab, **r))
        return rows

    def counts(rows):
        d = {}
        for lab in ("low", "high"):
            rs = [r for r in rows if r["level"] == lab]
            z = np.array([r["z_ash"] for r in rs])
            zi = np.array([r["z_ash_inflated"] for r in rs])
            pa = np.array([r["prefer_ash"] for r in rs])
            d[lab] = dict(n=len(rs), n_ash_gt3=int(np.sum(z > 3)), n_ash_gt3_inflated=int(np.sum(zi > 3)),
                          n_inflated_and_prefer_ash=int(np.sum((zi > 3) & pa)),
                          chi2red_ash_median=float(np.median([r["chi2red_ash"] for r in rs])),
                          alt_median=float(np.median([r["alt"] for r in rs])),
                          nbin_min=int(min(r["nbin"] for r in rs)), nbin_median=float(np.median([r["nbin"] for r in rs])))
        return d

    rows = run(0)
    rows_n = run(NBIN_MIN)
    with open(OUT / "referee18_ash_low_tangent.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["selection"] + list(rows[0]))
        w.writeheader()
        for sel, rs in (("nearest", rows), (f"nearest_with_nbin_ge_{NBIN_MIN}", rows_n)):
            for r in rs:
                w.writerow(dict(selection=sel, **r))
    summ = dict(script="reproduce/referee18_ash_low_tangent.py", second_mode=dict(r_med_nm=MODE[0], sigma=MODE[1]),
                template_geometry=dict(h_tangent_km=P.H_SHAPE, h_reference_km=P.H_REF_SHAPE),
                h_low_target_km=H_LOW, low_range_km=list(LOW_RANGE), h_high_target_km=H_HIGH,
                n_sample_occultations=len(sample), n_unflagged=len(unflagged),
                n_unflagged_with_low_spectra=len(occ_with_low), n_low_spectra=n_low_spectra,
                nearest=counts(rows), nbin_selected=dict(nbin_min_required=NBIN_MIN, **counts(rows_n)),
                note="Unlabelled lower tangents (cloud, gas residuals, aerosol not excluded); not a false-positive rate.")
    with open(OUT / "referee18_ash_low_tangent.json", "w") as f:
        json.dump(summ, f, indent=1)
    print(f"tropical ensemble: {len(sample)} occultations, {len(unflagged)} not in the ash list, "
          f"{len(occ_with_low)} of them with {n_low_spectra} spectra at {LOW_RANGE[0]}-{LOW_RANGE[1]} km")
    for sel, c in (("nearest", summ["nearest"]), (f"nbin >= {NBIN_MIN}", summ["nbin_selected"])):
        for lab in ("low", "high"):
            d = c[lab]
            print(f"  {sel:12s} {lab:4s} (median {d['alt_median']:.1f} km): n {d['n']}, ash > 3 sigma {d['n_ash_gt3']}, "
                  f"inflated {d['n_ash_gt3_inflated']}, inflated and ash preferred {d['n_inflated_and_prefer_ash']}; "
                  f"chi2red ash-only median {d['chi2red_ash_median']:.2f}; bins min {d['nbin_min']}")


if __name__ == "__main__":
    main()
