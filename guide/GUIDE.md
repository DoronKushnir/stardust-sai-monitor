# Guide

This guide explains what the repository computes, where each result of the
paper comes from, what the shipped data are, and how to verify a run.
Equations and derivations are in the paper (Appendices A–F); this guide
points to them rather than repeating them.

## 1. The chain in one paragraph

A solid aerosol layer (silica by default; calcite, dolomite, alumina in
Sect. 7) is placed in the stratosphere as a constant-mixing-ratio layer
between 16 and 24 km and its extinction spectrum is computed by Mie theory
over a lognormal size distribution from tabulated optical constants
(Appendix A). The natural sulfate background is a two-component (fine +
coarse) lognormal model whose 525-nm amplitude and profile follow GloSSAC at
20–25°N and whose partition and optical constants were fitted to the
ACE-FTS mid-infrared record (Appendix A6, E7). A solar-occultation
instrument sees both through a limb chord (Appendix C1). The detection
threshold is the Cramér–Rao bound on the injected mass after marginalizing
over the six background parameters (Appendix C4), with the visible/NIR
channel errors from the SAGE III/ISS product (Appendix B) and the
mid-infrared per-element floors measured on the ACE-FTS residual record
(Appendix E). The trace gases under the band are co-retrieved in an
optimal-estimation step whose budget is Appendix D. Sect. 4 runs the whole
measurement on real ACE-FTS spectra; Sect. 6 folds in a two-dimensional
silica field and orbit sampling.

## 2. Package map (`saimon/`)

| Module | Role | Paper |
|---|---|---|
| `atmosphere.py` | US Standard Atmosphere 1976; Rayleigh cross sections | App. A3 |
| `geometry.py` | spherical-shell chord matrix `tangent_to_slant_paths` | App. C1, Eq. C1 |
| `mie.py`, `psd.py`, `aerosol_mie.py` | Bohren–Huffman Mie series, lognormal PSDs, size-integrated extinction (cached) | App. A4, Eq. A7–A8 |
| `materials.py`, `refractive_index.py`, `density.py` | optical constants (silica: Kitamura + Popova, Franta; uniaxial crystals: ray mean; H2SO4: Lund Myhre / Biermann members spliced to Palmer–Williams with Lorentz–Lorenz) | App. A4–A5, Eq. A14 |
| `sai.py`, `sai_2d.py` | injected layers (`create_*_sai_layer`), the zonal 2-D field and orbit sampling | App. A4, Sect. 6 |
| `sulfate_background.py`, `backgrounds.py` | sulfate columns anchored to a 525-nm profile (`make_profile_column`) | App. A5–A6, Eq. A13 |
| `trace_gases.py` | HITRAN line-by-line cross sections resolution-matched to the element, MT_CKD continuum, CFC `.xsc`, MPI-Mainz UV/Vis, AFGL profiles | App. D |
| `o3_removal.py` | the optimal-estimation gas co-retrieval and its error budget | App. D2–D5 |
| `glossac.py`, `glossac_profiles.py` | GloSSAC access, tropical SAOD and latitude-bin profiles | App. A6, Fig. A2 |

## 3. Results map (`reproduce/`)

`python make_all.py --list` prints the table; in short:

| Paper | Script | Notes |
|---|---|---|
| Fig. 1 | `plot_slant_od_landscape_paper.py` | the gas curves come from the archived `outputs/slant_od_landscape_curves.npz` (HITRAN); rebuilt by the full chain |
| Fig. 2, 3 | `plot_refractive_index_paper.py`, `plot_spectral_shapes_paper.py` | |
| Sect. 2 numbers, Table C1 | `calibrated_background_problem.py` | K-channel scan, Franta comparison, Fisher inputs |
| Sect. 3 thresholds, Table 1 | `calibrated_background_thresholds.py` | window/band modes, brackets, floor and loading scans |
| Fig. 4, Sect. 4.1 | `analyze_ace_atlas.py`, `plot_ace_atlas_paper.py` | atlas bin vs gas model; element-averaged gas load |
| Fig. 5, Sect. 4.2 | `ace_mir_aerosol.py` | composites, anchor-constrained fits, matched GloSSAC anchors |
| Sect. 4.3 null tests, Ruang | `ace_fullspectrum_retrieval.py`, `ace_nulltest_convention.py`, `ace_ruang_bandshape.py` | |
| Table 2, Fig. F2 | `design_sensitivity_calibrated.py` | |
| Table F1, Fig. F1 | `resolution_sensitivity_calibrated.py`, `ace_nulltest_resolution.py` | |
| Table 3 | `materials_calibrated_thresholds.py` | |
| Sect. 6, Fig. 6 | `detectability_2d_calibrated.py` | `--o3-latitude outputs/o3_slant_latitude_measured.json` re-runs the map with the latitude-dependent floor (round 56; `results_o3lat.json`, `figures/detectability_2d_mass_contours_o3lat.png`) |
| Sect. 6 ozone load vs latitude | `o3_slant_latitude_measured.py` (measured, ACE v5.2 O3), `o3_slant_latitude_proxy.py` (AFGL cross-check) | slant τ_O3 ratios and floor factors per latitude band |
| Appendix A masses, Fig. A1–A2 | `reservoir_mass_saod.py`, `fit_segev_psd.py`, `reproduce_glossac_tropical_saod.py` | |
| Appendix D | `run_o3_removal_error.py`, `gas_removal_floor_880_widths.py`, `snr_integration_time_trade.py`, `mir_detector_etc.py`, `check_limb_emission_baseline.py`, `analyze_st_temperature_sensitivity.py`, `verify_cfc_contribution.py`, `analyze_hitran_o3_line_uncertainty.py`, `highres_gas_removal_budget.py` | |
| Appendix E, Table E1, Fig. E1 | `ace_floor/residual_floor_pipeline.py`, `ace_floor/residual_floor_paper1.py` | self-verifying archive (hashes in `manifest.json`) |
| Sect. 2.2 anchor epoch | `glossac_epoch_check.py` | the 20–25°N SAOD525 median on the paper's epoch and on SAGE III/ISS-only epochs (round 62) |
| App. D channel-count scaling | `ksweep_scaling.py` | the 1/sqrt(N) coefficient of the visible/NIR-only threshold and its value at 100 channels, from the channel scan of `calibrated_background_problem.py` (round 115) |
| App. M null test by latitude | `ace_nulltest_latitude.py` | the full-spectrum null test at 20–25°N, 35–55°N and inside the Antarctic vortex (round 115; ACE) |
| Sect. 1, 8 observables | `signal_vs_background.py` | 0.1 Tg of silica in particles per cm³, column density, and as fractions of the calibrated background's particles above 0.15 µm and optical depth (round 62) |
| Appendix F coatings | `sensitivity_sulfate_coating.py`, `sensitivity_composite_particle.py` | Bohren–Huffman coated-sphere optics (BHCOAT, validated against `saimon.mie`): a sulfuric-acid shell on the silica cores; a calcite core in a silica shell (rounds 62–63) |
| Sect. 4.3 positive control | `ace_ash_positive_control.py` | the discriminator on the Lecours et al. (2026) ash–sulfate spectra of the v5.2 release (round 63) |
| App. D element observable, Tables 2, D2–D3, Fig. 3 | `element_observable_closure.py`, `element_closure_table.py`, `plot_ace_atlas_element.py` | the gas budget, Jacobians, atlas comparison, SNR scan and a Monte Carlo closure test on the element observable −ln⟨T⟩ of the declared response, line-resolved on 0.0025 cm⁻¹ grids; the joint 38-parameter optimal-estimation state (round 70) |
| App. C rank check | `marginal_rank.py`, `marginal_rank_tests.py` | every archived configuration re-evaluated with the SVD marginalization after the rank shortcut was removed from `marginal()` (round 70) |
| Sect. 6 declared level | `latitude_declared_level.py` | the latitude numbers on the 20.47-km model level, the vertical response of the core, the campaign covariance (round 70) |
| Table D5 | `radiometric_budget.py` | the sourced radiometric budget (detector D*, NEP, transmission SNR per element) (round 70) |
| Table 8, Table A1 | `materials_uniaxial.py` | the carbonate and alumina thresholds under the Rayleigh-exact Clausius–Mossotti orientation average, the optical-constant provenance and perturbations (round 70) |
| App. A tail | `psd_tail_coagulation.py` | the measured PSD tail above 4 µm, settling times, Fuchs coagulation bookkeeping (round 70) |
| Sect. 4.3 diagnostics, Tables 3–4 | `ace_nulltest_diagnostics.py` | weighting and mask of every null-test row, χ² and coverage, conditioning, nonlinear backgrounds, the null-level drift, ash paired residuals (round 70) |

## 4. Conventions that matter

* The silica reference element is 8.80 µm (8.75–8.85 µm), the
  aerosol-extinction peak of the adopted optical constants; the design's
  retrieval band is 7.8–13 µm at 0.1 µm sampling (47 elements centred at
  7.80 … 13.20 µm, one of them on the resonance; O₃ core 9.3–10.0 µm
  excluded; from 7.80 µm since round 57), its minimal subset the 7.8–9.3 µm window (15 elements centred
  at 7.80 … 9.20 µm). The floors on that grid are the archive
  `data/ace_floor/w0p1_c880/` (the Appendix E scan, `w0p1/`, is on the
  x.x5 grid and shares the 8.80 µm element bit for bit).
* Element optical depths are `-ln <T>` over the element; thresholds are
  per 0.5-km retrieved shell at a 20-km tangent; the ACE null tests are
  quoted in the slant convention and converted (Sect. 4.3).
* Floors: the per-element floors of the thresholds carry the design's own
  R~100 optimal-estimation budget at the 8.80 µm element (2.466e-3 OD,
  `outputs/round43_tracegas/gas_removal_floor_widths.csv`) with the
  wavelength dependence of the measured ACE residual SDs
  (`data/ace_floor/w0p1_c880/atlas.json`, 19–22 km; scale 1.327 on the
  measured 1.858e-3 OD at 8.80 µm), converted to a per-shell extinction with
  the exact gain of the edge-bounded onion peel, |G_k| = g / P_kk with
  g = 1.097 (`saimon/onion_peel.py`; the paper's Eq. D8). The single source
  of these constants is `saimon/onion_peel.py`; the vertical-correlation
  bracket of the floor (coherent database term vs independent noise) is
  `m2_vertical_correlation_floor.py`.

## 5. Data (see `data/PROVENANCE.md`)

Nothing shipped is a third-party database. The ACE-FTS v5.2 release
extracts (143 + 42 occultations of residual spectra, 192 ozone profiles) are
not redistributed; they are rebuilt from the ACE team's release by
`fetch/reduce_ace_v52.py` and `fetch/reduce_ace_o3_l2.py`. GloSSAC is a 2-MB slice of the NASA file; the HITRAN-derived
cross-section grids are our computed products for the paper's bands.
`fetch/README.md` explains how to rebuild all of them from the originals.

## 6. Verifying a run

* `pytest -q` checks the package against numbers quoted in the paper and
  the shipped archives against the values quoted in Appendix E.
* `python reproduce/compare_reference.py` compares `outputs/` and
  `figures/` with `reference_outputs/` (the versions used in the paper):
  archived JSON numbers to the rounding of the text, figures by size.
* The residual-floor pipeline verifies every score table and hash of its
  own archive (`residual_floor_pipeline.py --finish-only`).

## 7. Known differences from the submitted manuscript

All masses in this section are on the corrected reference-layer normalization
of round 115 (December 2026). The values reported at the time of each earlier
round were higher by the factor 1/0.9805 and are restated here from their
rounded values.

* Table F1 (element-width scan) in the paper was corrected in round 50 to
  the values this repository produces (differences ≤ 2 %): the manuscript's
  earlier run had used the 8.74 µm record for the averaging-width scaling.
* The ACE null test (Sect. 4.3, Table F1 ACE columns) selects, per
  occultation, the tangent height nearest to 20.5 km.  Five ensemble
  occultations have two heights exactly equidistant (19.8/21.2 km,
  20.3/20.7 km, ...) and the paper's runs up to round 50 had let the
  directory listing order decide; `ace_fullspectrum_retrieval.py` now breaks
  the tie deterministically (lower height).  The manuscript's null-test
  numbers were updated to this deterministic run in round 51 (window
  0.032 -> 0.031 Tg, element-averaged 0.039 -> 0.037 Tg, per shell
  0.28 -> 0.27 Tg, fixed-coarse 0.022 -> 0.021 Tg; the full-spectrum null,
  0.025 / 0.08 / 0.19 Tg, is unchanged).  The ACE columns of Table F1 had
  last been run in round 33 (before the round-36 floor model) and were re-run
  in round 51 as well (band at 0.1 um: 0.18 -> 0.15 Tg per shell).
* Rounds 53–54 (referee report RC1): the whole chain was re-run on the
  edge-grid exact gain (0.885 of the former 1.24/P_kk), the design-budget
  floor anchor (1.327 on the measured atlas) and the 8.80-centred grid.
  Headline thresholds 0.079 -> 0.100 Tg (band) and 0.113 -> 0.138 Tg
  (window); per-shell ACE conversion rho 2.46 -> 2.33; Sect. 6 best bin
  0.021 -> 0.025 Tg; materials 0.63/0.59/0.123 -> 0.76/0.74/0.150 Tg. New
  steps: `floorc`, `spike`, `onion`, `m2`, `far`, `o3lat`, `tab53`; new
  Table 2 rows (third sulfate mode free, second optics member free, database
  term coherent). The round-51 reference outputs are in the git history.
* Round 56 (referee report RC2, S1): the AFGL proxy for the latitude
  dependence of the ozone load is replaced by the ACE v5.2 Level-2 O3
  retrievals of the same occultations (`o3meas`; extract
  `data/ace/o3_l2_v52/`): slant ratios 0.92 / 0.94 / 0.50 at 20 km, floor
  factors 0.93 / 0.95 / 0.60, and the map with the latitude-dependent floor
  (`fig6o3`) archived beside the baseline (`results_o3lat.json`). The
  baseline map (standard climatology) remains the paper's reference.
* The reference archives in `reference_outputs/` are the versions this
  repository regenerates; `outputs/calibrated_background_thresholds.json`,
  the Fisher inputs, the materials thresholds, the design-sensitivity
  scans (Table 2, Appendix F), the 2D study, the null tests and the floor
  records reproduce the manuscript's numbers exactly.


* Round 57 (referee report RC2, S3): the band starts at 7.80 µm (47
  elements) so the window is nested in it; every archive re-run — band
  baseline 0.099 Tg, window 0.138 Tg; the other numbers move by at most a
  few per cent (third mode 0.179, second member 0.125, alumina 0.147 Tg;
  ACE band null at 0.1 µm 0.18 Tg per shell; 2-D map within 1 %).
* Rounds 62–63 (co-author review, October 2026): no archived number of the
  earlier rounds changed. New steps `gepoch`, `obs`, `coat`, `comp`, `ash`:
  the GloSSAC anchor restricted to the SAGE III/ISS period 2017.5–2018.5
  is unchanged (0.00451 both ways); 0.1 Tg of silica is 0.093 cm⁻³ at
  20 km, 8.3e4 cm⁻² and 9 % of the background's particles above 0.15 µm
  (`signal_vs_background.json`); a sulfuric-acid shell of 0.1 / 0.3 / 1 / 3
  times the silica mass moves the band threshold to 0.113 / 0.135 / 0.172 /
  0.200 Tg (`sulfate_coating.json`); a calcite core in a silica shell gives
  0.76 / 0.75 / 0.51 / 0.33 / 0.10 Tg per teragram of particle mass for
  silica volume fractions 0 / 0.25 / 0.5 / 0.75 / 1 (`composite_particle.json`);
  the discriminator run on the 56 ash–sulfate spectra of Lecours et al.
  (2026) in the release returns ash above 3σ in 95 % of them against 1 % of
  the null sample, with the silica channel not fooled
  (`ace_v52/ash_positive_control.json`; the 42 flagged occultations were
  added to `data/ace/v52_subset/`). The manuscript's title was shortened
  in the same rounds.
