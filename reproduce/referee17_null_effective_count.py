"""
referee17_null_effective_count.py -- largest excursion of the 101 null masses in its three normalizations and the
effective number of independent samples for the null level with unequal season sizes (referee report 17, T7).

Reads the archived per-occultation null fits (outputs/ace_v52/fullspectrum.csv) and the intraclass correlation of
outputs/ace_v52/nulltest_diagnostics.json (sample/full/variance_components); no ACE extract is needed.

Estimand of the effective count: the mean null level with every occultation weighted equally.  Under the one-way
random-effects model, var(mean) = s2 [icc sum(n_i^2)/n^2 + (1 - icc)/n], so
  n_eff = n / (1 + (m_w - 1) icc),   m_w = sum(n_i^2)/n   (the observation-weighted mean season size).
The archived 26.7 uses the plain mean season size n/k in place of m_w, which holds for equal seasons only.

Output: outputs/ace_v52/referee17_null_effective_count.json.   Run: python reproduce/referee17_null_effective_count.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "outputs" / "ace_v52"


def main():
    with open(OUT / "fullspectrum.csv") as f:
        rows = list(csv.DictReader(f))
    M = np.array([float(r["M_full"]) for r in rows])
    s = np.array([float(r["sM_full"]) for r in rows])
    yr = np.array([int(float(r["year"])) for r in rows])
    with open(OUT / "nulltest_diagnostics.json") as f:
        vc = json.load(f)["sample"]["full"]["variance_components"]
    icc = vc["icc"]
    n = len(M)
    ni = np.unique(yr, return_counts=True)[1].astype(float)
    med = float(np.median(M))
    rob = float(1.4826 * np.median(np.abs(M - med)))
    m_bar, m_w = n / len(ni), float(ni @ ni / n)
    out = dict(script="reproduce/referee17_null_effective_count.py", n=n, n_seasons=len(ni),
               season_sizes=[int(v) for v in ni], season_size_min=int(ni.min()), season_size_max=int(ni.max()),
               median_M=med, robust_scatter=rob,
               max_excursion=dict(formal_about_median=float(np.abs((M - med) / s).max()),
                                  robust_about_median=float(np.abs(M - med).max() / rob),
                                  formal_about_zero=float(np.abs(M / s).max())),
               icc=icc, mean_season_size=m_bar, n_eff_mean_season_size=float(n / (1 + (m_bar - 1) * icc)),
               observation_weighted_season_size=m_w, n_eff_equal_weight_mean=float(n / (1 + (m_w - 1) * icc)),
               n_eff_archived=vc["n_eff"])
    with open(OUT / "referee17_null_effective_count.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
