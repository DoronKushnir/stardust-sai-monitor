"""ace_nulltest_latitude.py -- Appendix M: the full-spectrum silica null test of Sect. 4.3 repeated at three latitudes.

The retrieval of reproduce/ace_fullspectrum_retrieval.py (2-cm^-1 bins, 760-1250 cm^-1, slant space, self-calibration
by the median residual above 30 km of the same occultation, sigma_bin = 8e-3, bin clipping at 4 sigma) is applied to
every residual spectrum with tangent height in three 1-km bins around 20.5 km, for three sets of occultations:

  tropical  the 143 occultations at 20.1-25.0 N, June-August (data/ace_floor/sample.csv; data/ace/v52_subset/residual)
  nhmid     168 occultations at 35-55 N, June-September (data/ace/latitude_sets/nhmid_manifest_v52.txt; residual_nhmid)
  ant       190 occultations at 60-90 S, August-September, inside the vortex (ant_manifest_v52.txt; residual_ant)

Three parameter sets, the silica amplitude always fitted, each with a constant:
  full  [A_f, dr_f, ds_f, M_sil, const]: the fit of Sect. 4.3 (round 127: the fine sulfate mode, the silica amplitude and
        the constant, which carries the gray term of the background).  Quoted in Appendix M.
  five, std: the same set (they differed in the treatment of the former coarse sulfate mode); kept for the archive layout.
The silica column is the reference layer per Tg viewed at the 20-km tangent ("t20") or at the tangent height of the
spectrum ("phys", the slant-fit convention of Sect. 4.3 and of the quoted numbers; on the tropical set it reproduces
the 0.025 Tg of ace_fullspectrum_retrieval.py).  The statistic is the robust scatter of the fitted mass
over the spectra of a bin, 1.4826 MAD, in Tg of the reference layer.

History: the values of rounds <= 114 (0.020 / 0.020 / 0.029 Tg at 20.5 km) came from an August 2026 version of this
test with a single-mode background [A, dr, ds, M_sil, const]; that script was not in the pipeline.  Round 115 ports it
on the calibrated two-component background and the corrected reference layer.

Needs the ACE-FTS v5.2 residual extracts (not shipped; fetch/reduce_ace_v52.py).  Run from the repo root:
    python reproduce/ace_nulltest_latitude.py      (a minute; writes outputs/ace_v52/nulltest_latitude.{json,csv})
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(Path(__file__).resolve().parent))

import ace_fullspectrum_retrieval as afr   # noqa: E402

OUT_JSON = afr.OUT / "nulltest_latitude.json"
OUT_CSV = afr.OUT / "nulltest_latitude_fits.csv"
SETS = {"tropical": ("residual", "20.1-25.0 N, Jun-Aug"), "nhmid": ("residual_nhmid", "35-55 N, Jun-Sep"), "ant": ("residual_ant", "60-90 S, Aug-Sep")}
MANIFEST = {s: _HERE / "data" / "ace" / "latitude_sets" / f"{s}_manifest_v52.txt" for s in ("nhmid", "ant")}
SAMPLE = _HERE / "data" / "ace_floor" / "sample.csv"
BIN_EDGES = (19.0, 20.0, 21.0, 22.0)
H_REF_MIN = 30.0
MIN_BINS = 100
# round 127: one fine sulfate mode; the gray term of the background is the constant.  The three sets coincide and the
# names are kept for the archive layout.
VARIANTS = {"five": ("f", "jrf", "jsf"), "std": ("f", "jrf", "jsf"), "full": ("f", "jrf", "jsf")}
H_SIL_T20 = 20.0


def occs_of(which):
    if which == "tropical":
        return [r["occultation"] for r in csv.DictReader(SAMPLE.open())]
    return [ln.split()[0] for ln in MANIFEST[which].read_text().splitlines() if ln.strip()]


def at(bases, name, h):
    names = name if isinstance(name, tuple) else (name,)
    b = sum(bases[n] for n in names)
    return np.array([np.interp(h, afr.H_GRID_KM, b[:, j]) for j in range(b.shape[1])])


def spectra_of(d, nu_grid):
    """[(h, tau)] for the tangent heights inside the bins, and the reference height."""
    files = []
    for f in d.iterdir():
        try:
            files.append((float(f.name.split(".", 1)[1].removesuffix(".gz")), f))
        except ValueError:
            continue
    alts = np.array([a for a, _ in files])
    hi = alts >= H_REF_MIN
    if hi.sum() < 2:
        return [], np.nan
    tref = np.nanmedian(np.array([afr.load_spectrum(f, nu_grid) for a, f in files if a >= H_REF_MIN]), axis=0)
    out = []
    for a, f in sorted(files):
        if BIN_EDGES[0] <= a < BIN_EDGES[-1]:
            with np.errstate(invalid="ignore", divide="ignore"):
                out.append((a, -np.log(afr.load_spectrum(f, nu_grid)) + np.log(tref)))
    return out, float(np.median(alts[hi]))


def fit(h, tau, h_ref, bases, nu_grid, names, h_sil):
    ok = np.isfinite(tau) & (nu_grid >= afr.NU_LO) & (nu_grid <= afr.NU_HI)
    if ok.sum() < MIN_BINS:
        return None
    cols = [at(bases, n, h) - at(bases, n, h_ref) for n in names]
    cols.append(at(bases, "sil", h_sil) - at(bases, "sil", h_ref))
    cols.append(np.ones_like(nu_grid))
    J = np.column_stack(cols)
    isil = len(names)
    theta, cov, use, _ = afr._solve(J, tau, ok, afr.SIG_BIN, isil)
    dof = use.sum() - J.shape[1]
    chi2 = float(np.sum((tau[use] - J[use] @ theta) ** 2) / afr.SIG_BIN ** 2 / dof)
    return float(theta[isil]), float(np.sqrt(cov[isil, isil])), chi2, int(use.sum())


def mad(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def main():
    missing = [s for s, (d, _) in SETS.items() if not (afr.DATA / d).is_dir()]
    if missing:
        raise SystemExit(f"ACE residual sets not present: {missing} (python fetch/reduce_ace_v52.py /path/to/ace_v52)")
    nu_grid = afr.reference_grid()
    bases = afr.build_bases(nu_grid)
    rows = []
    res = dict(script="reproduce/ace_nulltest_latitude.py", sigma_bin=afr.SIG_BIN, bin_edges_km=list(BIN_EDGES),
               variants={k: [("+".join(n) if isinstance(n, tuple) else n) for n in v] + ["sil", "const"] for k, v in VARIANTS.items()},
               units="Tg of the reference layer (16 km to 30 hPa); robust scatter 1.4826 MAD over the spectra of a bin", sets={})
    for which, (sub, label) in SETS.items():
        n_occ = 0
        for occ in occs_of(which):
            d = afr.DATA / sub / occ
            if not d.is_dir():
                continue
            spectra, h_ref = spectra_of(d, nu_grid)
            if not spectra:
                continue
            n_occ += 1
            for h, tau in spectra:
                row = dict(set=which, occ=occ, h=h)
                for tag, names in VARIANTS.items():
                    for conv, h_sil in (("t20", H_SIL_T20), ("phys", h)):
                        r = fit(h, tau, h_ref, bases, nu_grid, names, h_sil)
                        row[f"M_{tag}_{conv}"], row[f"sM_{tag}_{conv}"], row[f"chi2_{tag}_{conv}"] = (r[0], r[1], r[2]) if r else (np.nan,) * 3
                rows.append(row)
        S = dict(label=label, n_occultations=n_occ, bins={})
        for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
            sel = [r for r in rows if r["set"] == which and lo <= r["h"] < hi]
            B = dict(n_spectra=len(sel))
            for tag in VARIANTS:
                for conv in ("t20", "phys"):
                    M = np.array([r[f"M_{tag}_{conv}"] for r in sel]); sM = np.array([r[f"sM_{tag}_{conv}"] for r in sel])
                    fin = np.isfinite(M)
                    B[f"{tag}_{conv}"] = dict(n=int(fin.sum()), median_M=float(np.median(M[fin])), sigma_emp=mad(M[fin]), sigma_formal=float(np.median(sM[fin])),
                                              median_chi2=float(np.median([r[f"chi2_{tag}_{conv}"] for r in sel if np.isfinite(r[f"chi2_{tag}_{conv}"])])))
            S["bins"][f"{0.5 * (lo + hi):.1f}"] = B
        res["sets"][which] = S
        b = S["bins"]["20.5"]
        print(f"{which:9s} ({label}): {n_occ} occultations, {b['n_spectra']} spectra at 20-21 km; sigma(M) [Tg], t20: "
              + ", ".join(f"{tag} {b[tag + '_t20']['sigma_emp']:.4f} (formal {b[tag + '_t20']['sigma_formal']:.4f})" for tag in VARIANTS))
    q = {s: res["sets"][s]["bins"]["20.5"]["full_phys"]["sigma_emp"] for s in SETS}
    q5 = {s: res["sets"][s]["bins"]["20.5"]["five_t20"]["sigma_emp"] for s in SETS}
    res["quoted"] = dict(sigma_full_phys_20p5km_tg=q, nhmid_over_tropical=q["nhmid"] / q["tropical"], ant_over_tropical=q["ant"] / q["tropical"],
                         note="Appendix M (round 117): eight-parameter fit of Sect. 4.3, slant-fit convention, spectra at 20-21 km",
                         sigma_five_t20_20p5km_tg=q5,
                         note_five="five-parameter variant, layer viewed at 20 km; quoted in round 116 only")
    afr.OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT_JSON, "w"), indent=1)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("archived ->", OUT_JSON)


if __name__ == "__main__":
    main()
