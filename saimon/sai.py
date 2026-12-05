"""
sai.py -- Stratospheric Aerosol Injection modeling.

Provides models and profiles for artificial injection layers.
"""

from __future__ import annotations

import numpy as np

from .sulfate_background import SulfateAerosolColumn, LognormalModeProfile
from .materials import (SilicaRefractiveIndex, CalciteRefractiveIndex,
                        DolomiteRefractiveIndex, AluminaRefractiveIndex)
from .psd import LognormalPSD
from .aerosol_mie import mie_extinction_coefficient
from .mie import BohrenHuffmanMie
from .atmosphere import us_standard_atmosphere

# Density of solid Silica in kg/m^3
SILICA_DENSITY_KG_M3 = 2200.0

# Density of solid calcite (CaCO3) in kg/m^3 (standard literature value).
CALCITE_DENSITY_KG_M3 = 2710.0

# Density of solid dolomite (CaMg(CO3)2) in kg/m^3 (Handbook of Mineralogy,
# D(meas.) = 2.86 g/cm^3).
DOLOMITE_DENSITY_KG_M3 = 2860.0

# Density of solid alpha-alumina (corundum) in kg/m^3 (standard sapphire value).
ALUMINA_DENSITY_KG_M3 = 3980.0


def _create_material_sai_layer(
    altitude_m: np.ndarray,
    target_mass_tg: float,
    density_kg_m3: float,
    refractive_index,
    rmed_nm: float,
    sigma: float,
    tropopause_km: float,
    top_pressure_hpa: float,
    name: str,
) -> SulfateAerosolColumn:
    """Generic single-material SAI column with a constant mixing ratio relative
    to air from the tropopause up to ``top_pressure_hpa``, scaled to
    ``target_mass_tg``.  Shared by the silica and calcite constructors -- the
    only material-specific inputs are ``density_kg_m3`` and ``refractive_index``.

    The mixing ratio is fixed by mass closure on the continuous layer, from the
    tropopause to the exact altitude of ``top_pressure_hpa``, integrated on a
    1-m grid.  It therefore does not depend on ``altitude_m``.  Until paper 1
    round 115 the closure integrated the masked profile over ``altitude_m``,
    and the trapezoid from the top grid point to its zeroed neighbour added
    half a grid cell that the layer does not hold (2.0 % of the mass on a
    500-m grid; the half-cell excess found in Paper 2, round 51).

    The layer has sharp edges, and they are represented on the grid by the
    filled fraction of the cell they fall in (paper 1 round 118, referee
    report 15).  A grid point stands for the shell between the midpoints to
    its neighbours, which is the shell of ``geometry.tangent_to_slant_paths``
    and of the trapezoid of ``global_mass_kg``.  A shell that lies inside the
    layer carries the point value ``kappa * n_air(z_j)``.  A shell cut by the
    tropopause or by the top carries the mean of ``kappa * n_air`` over its
    filled part times the filled fraction, so the column of the shell is the
    column of the continuous layer inside it.  Until round 117 every grid
    point from the tropopause to the point nearest ``top_pressure_hpa``
    carried the full point value, which on a 500-m grid added 7.5 % to the
    vertical column and 2.7 % to the slant column at a 20-km tangent.
    """
    atm = us_standard_atmosphere(altitude_m)
    altitude_m = np.asarray(altitude_m, dtype=float)

    # The continuous layer: tropopause to the exact altitude of the top pressure.
    z_trop_m = tropopause_km * 1000.0
    z_scan = np.arange(z_trop_m, 60_000.0 + 0.5, 1.0)
    p_scan = us_standard_atmosphere(z_scan).pressure_pa
    z_top_m = float(np.interp(-top_pressure_hpa * 100.0, -p_scan, z_scan))

    # Shells of the grid points and the part of each that the layer fills.
    mid = 0.5 * (altitude_m[:-1] + altitude_m[1:])
    edges = np.concatenate([[altitude_m[0] - 0.5 * (altitude_m[1] - altitude_m[0])], mid,
                            [altitude_m[-1] + 0.5 * (altitude_m[-1] - altitude_m[-2])]])
    lo = np.clip(edges[:-1], z_trop_m, z_top_m)
    hi = np.clip(edges[1:], z_trop_m, z_top_m)
    fill = (hi - lo) / (edges[1:] - edges[:-1])
    n0_shape = np.zeros_like(altitude_m, dtype=float)
    full = fill > 1.0 - 1e-12
    n0_shape[full] = atm.number_density_m3[full]
    for j in np.flatnonzero((fill > 0.0) & ~full):
        zz = np.linspace(lo[j], hi[j], 201)
        n0_shape[j] = fill[j] * np.trapezoid(us_standard_atmosphere(zz).number_density_m3, zz) / (hi[j] - lo[j])

    # Mass closure on the continuous layer (see the docstring).
    z_cont = np.linspace(z_trop_m, z_top_m, int(np.ceil(z_top_m - z_trop_m)) + 1)
    col_cont = SulfateAerosolColumn(
        altitude_m=z_cont,
        modes=[LognormalModeProfile(name="sai_mode", rmed_m=rmed_nm * 1e-9, sigma=sigma,
                                    n0_m3_profile=us_standard_atmosphere(z_cont).number_density_m3)],
        density_kg_m3=density_kg_m3, weight_percent_h2so4=100.0,
        refractive_index=refractive_index, name=name)
    unscaled_mass_kg = col_cont.global_mass_kg()
    scale_factor = (target_mass_tg * 1e9) / unscaled_mass_kg
    n0_scaled = n0_shape * scale_factor

    mode_final = LognormalModeProfile(
        name="sai_mode", rmed_m=rmed_nm * 1e-9, sigma=sigma, n0_m3_profile=n0_scaled)
    return SulfateAerosolColumn(
        altitude_m=altitude_m, modes=[mode_final],
        density_kg_m3=density_kg_m3, weight_percent_h2so4=100.0,
        refractive_index=refractive_index, name=name)


def create_silica_sai_layer(
    altitude_m: np.ndarray,
    target_mass_tg: float,
    rmed_nm: float = 250.0,
    sigma: float = 1.05,
    tropopause_km: float = 16.0,
    top_pressure_hpa: float = 30.0,
    refractive_index=None,
) -> SulfateAerosolColumn:
    """
    Creates a stratospheric aerosol injection layer of Silica.

    The layer follows a constant mixing ratio relative to atmospheric air
    from the tropopause up to a specified pressure level.

    Parameters
    ----------
    altitude_m : np.ndarray
        Altitude grid in meters.
    target_mass_tg : float
        Total mass of the injected material in Tg.
    rmed_nm : float
        Median radius of the lognormal PSD in nm (default 250 nm).
    sigma : float
        Geometric standard deviation of the lognormal PSD (default 1.05).
    tropopause_km : float
        Lower boundary of the layer in km (default 16.0).
    top_pressure_hpa : float
        Upper boundary of the layer defined by atmospheric pressure in hPa (default 30.0).
    refractive_index : RefractiveIndexProtocol or None
        Silica refractive-index callable. If None (default), uses
        ``SilicaRefractiveIndex()`` from silica_stardust.yml (validity 0.1–20 µm).
        Pass ``SilicaRefractiveIndex('CSVFiles/SiO2_Franta2016.yml')`` for the
        Franta 2016 dataset (0.025–125 µm), needed for analyses past 20 µm.

    Returns
    -------
    SulfateAerosolColumn
        The configured SAI column object.
    """
    if refractive_index is None:
        refractive_index = SilicaRefractiveIndex()
    return _create_material_sai_layer(
        altitude_m=altitude_m, target_mass_tg=target_mass_tg,
        density_kg_m3=SILICA_DENSITY_KG_M3, refractive_index=refractive_index,
        rmed_nm=rmed_nm, sigma=sigma, tropopause_km=tropopause_km,
        top_pressure_hpa=top_pressure_hpa,
        name=f"Silica_SAI_{target_mass_tg}Tg")


def create_calcite_sai_layer(
    altitude_m: np.ndarray,
    target_mass_tg: float,
    rmed_nm: float = 268.0,
    sigma: float = 1.31,
    tropopause_km: float = 16.0,
    top_pressure_hpa: float = 30.0,
    refractive_index=None,
) -> SulfateAerosolColumn:
    """
    Creates a stratospheric aerosol injection layer of calcite (CaCO3).

    Identical constant-mixing-ratio profile and mass scaling as the silica
    layer, but with the calcite solid density (2710 kg/m^3) and, by default,
    the ray-arithmetic-mean calcite refractive index (Lederer 2026 convention)
    built from the ordinary/extraordinary CSV tables in CSVFiles/.

    Parameters mirror ``create_silica_sai_layer``.  The PSD defaults
    (rmed_nm=268, sigma=1.31) reuse the silica Segev-2026 "D300o" fit so the two
    materials are compared at identical size; this is a first-pass assumption,
    not a calcite-specific size distribution.

    Returns
    -------
    SulfateAerosolColumn
        The configured calcite SAI column object.
    """
    if refractive_index is None:
        refractive_index = CalciteRefractiveIndex()
    return _create_material_sai_layer(
        altitude_m=altitude_m, target_mass_tg=target_mass_tg,
        density_kg_m3=CALCITE_DENSITY_KG_M3, refractive_index=refractive_index,
        rmed_nm=rmed_nm, sigma=sigma, tropopause_km=tropopause_km,
        top_pressure_hpa=top_pressure_hpa,
        name=f"Calcite_SAI_{target_mass_tg}Tg")


def create_dolomite_sai_layer(
    altitude_m: np.ndarray,
    target_mass_tg: float,
    rmed_nm: float = 268.0,
    sigma: float = 1.31,
    tropopause_km: float = 16.0,
    top_pressure_hpa: float = 30.0,
    refractive_index=None,
) -> SulfateAerosolColumn:
    """
    Creates a stratospheric aerosol injection layer of dolomite (CaMg(CO3)2).

    Identical constant-mixing-ratio profile and mass scaling as the silica and
    calcite layers, but with the dolomite solid density (2860 kg/m^3) and, by
    default, the ray-arithmetic-mean dolomite refractive index (Querry 1987
    rays) built from the CSV tables in CSVFiles/.

    Parameters mirror ``create_calcite_sai_layer``, including the reused
    silica Segev-2026 "D300o" PSD defaults (rmed_nm=268, sigma=1.31) for an
    apples-to-apples material comparison.
    """
    if refractive_index is None:
        refractive_index = DolomiteRefractiveIndex()
    return _create_material_sai_layer(
        altitude_m=altitude_m, target_mass_tg=target_mass_tg,
        density_kg_m3=DOLOMITE_DENSITY_KG_M3, refractive_index=refractive_index,
        rmed_nm=rmed_nm, sigma=sigma, tropopause_km=tropopause_km,
        top_pressure_hpa=top_pressure_hpa,
        name=f"Dolomite_SAI_{target_mass_tg}Tg")


def create_alumina_sai_layer(
    altitude_m: np.ndarray,
    target_mass_tg: float,
    rmed_nm: float = 268.0,
    sigma: float = 1.31,
    tropopause_km: float = 16.0,
    top_pressure_hpa: float = 30.0,
    refractive_index=None,
) -> SulfateAerosolColumn:
    """
    Creates a stratospheric aerosol injection layer of alumina (alpha-Al2O3).

    Identical constant-mixing-ratio profile and mass scaling as the silica and
    calcite layers, but with the corundum solid density (3980 kg/m^3) and, by
    default, the ray-arithmetic-mean alumina refractive index (Querry 1985
    rays) built from the CSV tables in CSVFiles/.

    Parameters mirror ``create_calcite_sai_layer``, including the reused
    silica Segev-2026 "D300o" PSD defaults (rmed_nm=268, sigma=1.31) for an
    apples-to-apples material comparison.
    """
    if refractive_index is None:
        refractive_index = AluminaRefractiveIndex()
    return _create_material_sai_layer(
        altitude_m=altitude_m, target_mass_tg=target_mass_tg,
        density_kg_m3=ALUMINA_DENSITY_KG_M3, refractive_index=refractive_index,
        rmed_nm=rmed_nm, sigma=sigma, tropopause_km=tropopause_km,
        top_pressure_hpa=top_pressure_hpa,
        name=f"Alumina_SAI_{target_mass_tg}Tg")
