"""
coarse_droplet_settling.py -- fall speed of micron-sized sulfuric-acid droplets
at 20 and 12 km (slip-corrected Stokes; Seinfeld & Pandis 2016):

    v = 2 rho g r^2 C_c / (9 mu),   C_c = 1 + Kn (1.257 + 0.4 exp(-1.1 / Kn)),   Kn = lambda / r.

Supports the one-line statement of the residual-floor appendix that a coarse
sulfate mode of the sizes the gray term would require (median radius of
2 um or more) does not remain at 20 km.  It also gives the fall speed of the 150-250 nm second sulfate mode of the
ash positive control (9-14.5 km).  U.S. Standard Atmosphere;
droplet density of the calibrated solution (65 wt%, 223 K).

Output: outputs/coarse_droplet_settling.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from saimon.atmosphere import us_standard_atmosphere  # noqa: E402
from saimon.sulfate_background import sulfate_solution_density_kg_m3  # noqa: E402

RU, M_AIR = 8.314, 0.028964
G0, RE = 9.80665, 6.371e6
RADII_UM = [0.06, 0.15, 0.25, 0.7, 1.5, 2.0, 3.0, 8.0]
ALTS_KM = [20.0, 12.0]

res = {}
for Z_KM in ALTS_KM:
    atm = us_standard_atmosphere(np.array([Z_KM * 1000.0]))
    T = float(atm.temperature_k[0])
    P = float(atm.pressure_pa[0])
    mu = 1.458e-6 * T ** 1.5 / (T + 110.4)                      # Sutherland
    lam = (mu / P) * np.sqrt(np.pi * RU * T / (2 * M_AIR))      # mean free path
    g = G0 * (RE / (RE + Z_KM * 1000.0)) ** 2
    rho = float(sulfate_solution_density_kg_m3(65.0, 223.0))

    out = {"z_km": Z_KM, "T_K": T, "P_Pa": P, "mu_Pa_s": mu, "mean_free_path_um": lam * 1e6,
           "rho_droplet_kg_m3": rho, "rows": []}
    print(f"z = {Z_KM} km: T = {T:.2f} K, P = {P:.0f} Pa, mean free path = {lam*1e6:.3f} um, rho = {rho:.0f} kg/m3")
    for r_um in RADII_UM:
        r = r_um * 1e-6
        kn = lam / r
        cc = 1.0 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))
        v = 2.0 * rho * g * r ** 2 * cc / (9.0 * mu)
        row = {"radius_um": r_um, "Kn": kn, "C_c": cc, "v_m_s": v, "v_km_per_day": v * 86.4,
               "days_per_km": 1.0 / (v * 86.4)}
        out["rows"].append(row)
        print(f"  r = {r_um:5.2f} um: Kn = {kn:6.3f}, C_c = {cc:6.3f}, v = {v*1e3:8.4f} mm/s = "
              f"{v*86.4:7.4f} km/day ({1.0/(v*86.4):8.1f} days per km)")
    res[f"{Z_KM:g}km"] = out
(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs" / "coarse_droplet_settling.json").write_text(json.dumps(res, indent=1))
