"""silica_layer_normalization.py -- paper 1, Appendix B (rounds 92 and 97): the mass-closure constant kappa
of the reference silica layer and its number density at 20 km, per Tg, and their convergence with the
altitude grid.

The layer of saimon.sai.create_silica_sai_layer has a constant mixing ratio, n_p(z) = kappa n_air(z), between
the 16-km tropopause and the 30-hPa level, the Segev-2026 D300o PSD (r_med = 268 nm, sigma = 1.31) and the
silica density 2200 kg m^-3. kappa follows from mass closure, so it depends on the altitude grid through the
discretized column integral and the position of the 30-hPa edge. Round 92 found that the earlier quotes
(kappa 4.9e-19, n_p(20 km) 8.9e5 m^-3 per Tg) came from a coarse grid; this script records the converged values
quoted in Appendix B (kappa 5.0e-19, n_p 9.3e5 m^-3 per Tg).

Run from the repo root:  python reproduce/silica_layer_normalization.py
Writes outputs/silica_layer_normalization.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from saimon.atmosphere import us_standard_atmosphere  # noqa: E402
from saimon.geometry import tangent_to_slant_paths
from saimon.sai import create_silica_sai_layer        # noqa: E402

OUT = ROOT / "outputs/silica_layer_normalization.json"
Z_TOP_M = 60_000.0
Z_REF_M = 20_000.0
STEPS_M = (2.0, 10.0, 100.0, 500.0)


def evaluate(dz_m: float) -> dict:
    alt = np.arange(0.0, Z_TOP_M + dz_m / 2, dz_m)
    col = create_silica_sai_layer(alt, 1.0, rmed_nm=268.0, sigma=1.31)
    n_p = col.number_density_m3()
    n_air = us_standard_atmosphere(alt).number_density_m3
    k = int(np.argmin(np.abs(alt - Z_REF_M)))
    assert abs(alt[k] - Z_REF_M) < 1e-6
    return dict(dz_m=dz_m, n_p_20km_m3_per_tg=float(n_p[k]), kappa_per_tg=float(n_p[k] / n_air[k]),
                mass_check_tg=float(col.global_mass_kg(alt_min_m=None) / 1e9),
                vertical_column_cm2_per_0p1tg=float(np.trapezoid(n_p, alt) * 0.1 * 1e-4),
                slant_column_m2_per_tg={f"{h:g}": float(tangent_to_slant_paths(np.array([h * 1e3]), alt)[0] @ n_p)
                                        for h in (20.0, 20.5, 22.0, 23.0)})


def main():
    rows = [evaluate(dz) for dz in STEPS_M]
    for r in rows:
        print(f"dz = {r['dz_m']:6.0f} m: n_p(20 km) = {r['n_p_20km_m3_per_tg']:.6g} m^-3 per Tg, "
              f"kappa = {r['kappa_per_tg']:.4e} per Tg (mass {r['mass_check_tg']:.6f} Tg)")
    fine = rows[0]
    res = dict(script="reproduce/silica_layer_normalization.py", rounds=[92, 97], grid_top_m=Z_TOP_M, grids=rows,
               converged=dict(kappa_per_tg=fine["kappa_per_tg"], n_p_20km_m3_per_tg=fine["n_p_20km_m3_per_tg"],
                              n_p_20km_cm3_at_0p1tg=0.1 * fine["n_p_20km_m3_per_tg"] * 1e-6,
                              n_p_20km_cm3_at_0p12tg=0.12 * fine["n_p_20km_m3_per_tg"] * 1e-6),
               quoted=dict(kappa_per_tg="5.0e-19", n_p_20km_m3_per_tg="9.3e5"))
    assert f"{fine['kappa_per_tg']:.1e}" == "5.0e-19" and f"{fine['n_p_20km_m3_per_tg']:.1e}" == "9.3e+05"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("archived ->", OUT)


if __name__ == "__main__":
    main()
