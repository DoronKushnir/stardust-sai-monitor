# Manifest: every paper object, its inputs, command, output and tier

For Kushnir et al. (2026), *Design of a dedicated solar-occultation satellite
for monitoring stratospheric solid aerosol injection*, Atmos. Meas. Tech. (in
review). This file links each figure, table and quoted number of the paper to
the script that produces it, the shipped inputs it reads (with their
provenance), the files it writes, whether `make_all.py --fast` regenerates it
or only `--full` does, and which of its inputs are themselves derived products
shipped with the repository.

**Current candidate.** `rc22-round138` makes the solution of the null-test solver consistent with its returned bins (referee report 19, Sect. 19); the latitude rows of Appendix M are regenerated and no number of the paper changed. The previous candidate: `rc21-round136` changes the solver of the null-test fits of Sect. 4.3 to the singular value decomposition already used by the ash control (Sect. 18); no number of the paper changed. The previous candidate: `rc20-round135` answers referee report 18 (Sect. 17): the ash-control fits are solved by singular value decomposition and their archives regenerated, and the discriminator is run on unflagged spectra at the altitudes of the ash sample. No adopted sensitivity changed. The previous candidate, `rc19-round131`, answers referee report 17 (Sect. 16). No adopted sensitivity changed. It adds the
`reproduce/referee17_*.py` checks, corrects two descriptive strings of `outputs/closure_final.json`, redraws Fig. 3 with
larger lettering and brings the object numbers of Sects. 2 and 3 to the current manuscript.

`rc18-round129` is `rc17-round127` plus the settling-speed script of rounds 128-129
(step `settle`, `reproduce/coarse_droplet_settling.py`, `outputs/coarse_droplet_settling.json`). It gives the two fall
speeds quoted in the manuscript: 0.13 km per day for a sulfate droplet of 2-um radius at 20 km (App. I) and 0.1 km per
month for a droplet of 0.25-um radius at 12 km (App. J). The label of one row of the robustness table changed and
`manuscript_tables/` was synced with the manuscript. No sensitivity changed.

`rc17-round127` changes the calibrated background to one sulfate mode at the GloSSAC 525-nm
extinction and a gray term (step `calbg`, `reproduce/calibrate_background_fine_gray.py`,
`outputs/ace_v52/background_fine_gray.json`, `figures/ace_gray_term.png`), in answer to the comment that the coarse
sulfate mode of the earlier model (1.5 um, 18 % of the 525-nm extinction) is not physical. The state vector has 45
parameters, six of them aerosol. The whole pipeline was rerun twice (the second pass because `lat70` reads archives
that later steps write). Band with the triplet 0.105 Tg per 0.5-km shell at 20 km (0.116 before; 0.116 with the
earlier 0.14-um correlation length of the discrepancy term, row `J_disc_gauss_rc16`), the fifteen 7.8-9.3 um
elements with the triplet 0.108 Tg, band alone 0.130 Tg. Its Zenodo version DOI is recorded after deposit
(doi:10.5281/zenodo.24723225 resolves to the latest version). It builds on `rc16-round126`
(Zenodo doi:10.5281/zenodo.25682252), the manuscript as first submitted to AMT; it is `rc15-round125` with the archive DOI recorded. It adds Table 1
(`mass_density_conversion.tex`, step `mdc`), the conversion between an assumed aerosol mass and the local particle number density at 20 km,
and no sensitivity changed. It builds on `rc14-round118` (Zenodo doi:10.5281/zenodo.24723226, the release cited by the arXiv version), which answers internal referee report 15.
The sharp edges of the reference silica layer are represented on the altitude grid by the filled fraction of the cells
they cut (`saimon/sai.py`); before, the 500-m grid added 7.5 % to the layer's vertical column and 2.7 % to its slant
column at a 20-km tangent. The thresholds per 0.5-km shell at 20 km are unchanged (band with the triplet 0.116 Tg).
Slant-convention quantities move by about 3 % (ACE-FTS slant-fit threshold 0.076 -> 0.079 Tg, shell conversion
2.33 -> 2.27, 0.18 Tg per shell unchanged). The reference density of the latitude maps (`saimon/sai_2d.py`) is the
same continuous spherical layer, which raises the enhancement by 0.66 % and lowers the map thresholds by 0.65 %.
The altitude scan ends at 16.5 and 23.5 km, the lowest and highest shells wholly inside the layer. The whole pipeline
was rerun. It builds on `rc13-round115`, which corrected the
normalization of the reference silica layer (the layer of the 500-m analysis grid held 0.9805 Tg per nominal Tg; every
threshold in Tg lower by the factor 0.9805), replaced producer literals by archive reads
(`reproduce/archived_baselines.py`) and added the steps `ksweep` and `nulllat`. It builds on `rc12-round109`, which added the
injection-point markers of the latitude figure to `rc11-round106`, which builds on `rc10-round97`. The manuscript
has Sects. 1-9 and Appendices A-M. Since RC10 the
manuscript gained the silica-plus-sulfate curve of the ACE figure, the particle
densities at the sensitivity, an equatorial-injection case and orbit revisit
statistics (`density_geometry_revisit.py`, step `dgr`); the detector-survey and
latitude-scenario tables left the manuscript, and the false-alarm paragraphs
moved from Sect. 5.3 to the last subsection of Appendix K. No sensitivity
changed between RC10 and RC12. Commit hashes quoted in older notes predate the history rewrite of
December 2026 that removed the ACE-FTS release extracts.
Section 0 maps every figure and table of that manuscript to its producer. The
numbered sections after it keep the provenance record of earlier candidates
under the manuscript numbering of their time. The archive is deposited at Zenodo
(doi:10.5281/zenodo.25682252 for `rc16-round126`; doi:10.5281/zenodo.24723225 resolves to the latest version).
Numbers quoted in the numbered sections after Section 0 and the entry-point paragraph are those of the round that
wrote them; where they differ from the archives, the archives and `tests/test_package.py` hold the values of this release.

## 0. Manuscript map (current candidate)

Objects are identified by file name; the TeX labels are in `manuscript_tables/`
and the manuscript. `manuscript_tables/` holds the 21 tables exactly as the
manuscript inputs them (captions and approximate signs edited by hand after
generation). For the nine tables with a producer, `tests/test_manuscript_tables.py`
checks that every number of the manuscript table appears, in order, in the
table the producer writes to `tables/` (the producers still write every
configuration, including the retired window and diagonal-floor columns).

| Object | Location | Producer (`make_all` step) | Archive(s) |
|---|---|---|---|
| `spectral_shapes_problem.png` | Sect. 2 | `plot_spectral_shapes_paper.py` (`fig3`) | Mie, D-OPT, D-GLO |
| `slant_od_landscape.png` | Sect. 3 | `plot_slant_od_landscape_paper.py` (`fig1`) | A-LAND |
| `mass_density_conversion.tex` (Table 1: 0.1 Tg is 0.093 cm^-3 in the reference layer, 0.27 cm^-3 within 20S-20N, 1.58 cm^-3 in a global 0.5-km shell, 2.31 cm^-3 in a 1-km layer within 20S-20N; the sensitivity density 0.098 cm^-3 is 0.105, 0.036, 0.0062 and 0.0042 Tg) | Sect. 2 (quoted in the abstract and Sect. 1) | `mass_density_conversion.py` (`mdc`) | `mass_density_conversion.json`, `adopted_robustness.json` (`rows/baseline/band`) |
| `error_budget.tex` | Sect. 3 | TYPED | `uncertainty_model.json` (`models/B_primary`, `noise_constants`), `gas_budget_conditioning.json` |
| `ace_mir_aerosol.png` | Sect. 4 | `ace_mir_aerosol.py` (`fig5`) | D-ACE143, D-ACEREV, D-FLOOR |
| `design_baseline.tex` | Sect. 5 | TYPED | `uncertainty_model.json`, `latitude_declared_level.json` (orbits), `radiometric_budget_observable.json` |
| `detectability_2d_mass_contours_adopted.png` | Sect. 6 | `adopted_latitude.py --figure` (`figlat`; map from `lat75`, FULL) | `detectability_2d_calibrated/map_pm41_adopted.npz` |
| `materials.tex` | Sect. 7 | TYPED | `materials_primary.json`, `materials_uniaxial.json`, `farir_adopted.json` |
| `notation_physical.tex`, `notation_retrieval.tex` | App. A | TYPED, definitional | -- |
| `segev_psd_fit.png` | App. B | `fit_segev_psd.py` (`figA1`) | D-DIG |
| `refractive_index_problem.png` | App. B | `plot_refractive_index_paper.py` (`fig2`) | D-OPT |
| `glossac_tropical_saod.png` | App. B | `reproduce_glossac_tropical_saod.py --paper` (`figA2`) | D-GLO |
| `optical_constants_provenance.tex` | App. B | `materials_uniaxial.py` (`uniax`, FULL) | `materials_uniaxial.json` (`provenance`) |
| kappa, n_p(20 km) per Tg | App. B | `silica_layer_normalization.py` (`norm`) | `silica_layer_normalization.json` |
| `sage3_level2_errors.tex` | App. C | `tableB1_predicted.py` (`tabB1`) | -- |
| `fisher_inputs.tex` | App. D | TYPED | `calibrated_background_problem.json` (`input_table`), `marginal_rank.json` (`part1_inputs`) |
| visible/NIR-only threshold against the channel count (6.4 Tg/sqrt(N) beyond 12 channels, 0.64 Tg at 100; round 115) | App. D | `ksweep_scaling.py` (`ksweep`) | `ksweep_scaling.json`, from `calibrated_background_problem.json` (`ksweep`) |
| channel rosters, single element, 3.8-um element | App. D | `restored_results_adopted.py` (`restored`) | `restored_results_adopted.json` (`channels`) |
| `parameter_counts.tex` | App. F | TYPED, definitional | -- |
| `element_closure.tex` | App. F | `element_closure_table.py` (`tabD2`) | closure, umodel, gasb76, close76 archives |
| `error_budget_scenarios.tex` | App. F | TYPED | `uncertainty_model.json` (`models`) |
| multi-tangent retrieval | App. G | `multitangent_retrieval.py` (`mtan`, FULL) | `multitangent_retrieval.json` |
| `radiometric_budget.tex` | App. H | `radiometric_budget_observable.py` (`radobs`) | `radiometric_budget_observable.json` |
| `scisat_ace_atlas_874.png` | App. I | `plot_ace_atlas_figure.py` (`fig4`) | `element_observable_closure.json`, D-ATLAS, D-XSEC, D-XSEC-FINE |
| `ace_floor_atlas.png`, `ace_residual_floors.tex` | App. I | `ace_floor/residual_floor_paper1.py` (`tabE1`) | D-FLOOR |
| `ace_control_diagnostics.tex` | App. J | TYPED | `ace_v52/nulltest_diagnostics.json`, `ace_null_baseline.json`, `ace_null_trend.json`, `ace_v52/{spike_test,fullspectrum_stats,ash_positive_control}.json` |
| `robust_summary.tex`, `altitude_scan.tex` | App. K | `adopted_robustness.py` (`robust`) | `adopted_robustness.json` (band columns) |
| `element_width_scan.tex` | App. K | `paper1_tables_round53.py` (`tab53`) | `ace_v52/nulltest_resolution.json` (ACE column) |
| `coating_scans.tex` | App. K | TYPED | `restored_results_adopted.json` (`coating`, `composite`), `sulfate_coating.json`, `composite_particle{,_uniaxial}.json` |
| outer elements, gas tolerance | Sect. 3, App. K | `outer_elements_gas.py` (`outer`) | `outer_elements_gas.json` |
| `materials_comparison.tex` | App. L | TYPED | `materials_primary.json`, `materials_scattering.json`, `restored_results_adopted.json` (`perturbations`) |
| `materials_farir.tex` | App. L | TYPED | `farir_adopted.json`, `materials_farir_uniaxial*.json` |
| fixed-level and best-height latitude numbers (in the text since round 101) | Sect. 6, App. M | `adopted_latitude.py --table` (`lattab`) | `adopted_latitude.json` |
| full-spectrum null test by latitude (eight-parameter fit of Sect. 4.3, slant-fit convention, 20-21 km: 0.026 Tg at 20-25N, 0.018 Tg at 35-55N, 0.018 Tg inside the Antarctic vortex; round 118) | App. M | `ace_nulltest_latitude.py` (`nulllat`; ACE) | `ace_v52/nulltest_latitude.json` (`quoted`) |
| 103-hPa injection | App. M | `inj103_adopted.py` (`inj103`) | `inj103_adopted.json` |
| particle densities at the sensitivity (0.098 cm^-3, 24.1 ng m^-3 at 0.105 Tg; 0.093 cm^-3, 23.0 ng m^-3 at 0.1 Tg) | abstract, Sects. 1-2, App. B | `density_geometry_revisit.py` (`dgr`) | `density_geometry_revisit.json` (`densities`) |
| equatorial injection (+-1 deg, 89 hPa: best bin 0.019-0.043 Tg within 20 deg, below 0.1 Tg 69S-73N, 20.5-km level no better than 0.26 Tg) | Sect. 6, App. M | same | `density_geometry_revisit.json` (`geometry`) |
| orbit revisit statistics (ISS-like 11,029 occultations per year, 2001 within 20 deg, 18-day return; 70-deg orbit 898 and 1512 poleward of 70 deg) | Sect. 6 | same | `density_geometry_revisit.json` (`revisit`) |
| false-alarm arithmetic | App. K (last subsection; Sect. 5.3 until round 101) | `false_alarm_trials.py` (`far`) | `false_alarm_trials.txt` |

Tables of earlier candidates that the manuscript no longer inputs:
`nulltest_conventions.tex` (still written by `tab53`), `ace_control_summary.tex`,
`mir_detectors.tex`, `latitude_scenarios.tex` (still written by `lattab`).

## Current model and reproduction entry point

The primary 45-parameter joint retrieval gives 0.105072 Tg (band plus triplet)
and 0.108048 Tg (the fifteen gas-modeled 7.8-9.3 um elements plus triplet,
formerly the window option), three sigma per 0.5-km shell at 20 km. The
manuscript quotes the band value; the diagonal-floor scenario 0.098/0.102 Tg
was removed from it in round 81 and survives only in the archives. The sections
below retain historical provenance; this map and Sect. 0 specify the active calculations.

| Result | Reproduction step | Archive |
|---|---|---|
| Adopted covariance, sensitivities and priors | `umodel`, `engine` | `outputs/uncertainty_model.json` |
| Gas uncertainty and silica posterior decomposition | `gasb76` | `outputs/gas_budget_conditioning.json` |
| Synthetic closure, all draws included | `close76` (full) | `outputs/closure_final.json` |
| Full-state objective check, refits and per-draw uncertainty/flags | `stable78` (full), including `closure_stability_summary.py` | `outputs/closure_stability.json`, `outputs/closure_stability_summary.{json,csv}` |
| Frozen-trend seasonal statistic with shared forecast error | `trend76` | `outputs/ace_null_trend.json` |
| Gas and closure tables | `tabD2`, after its producers | `tables/element_closure.tex` |
| Latitude maps and contiguous coverage | `lat75` (full), `lattab` | `outputs/adopted_latitude.json` |

Install `requirements.txt`, then run `python make_all.py --fast` from a fresh
checkout. `--full` also recomputes the expensive ensembles and maps. `tabD2`
runs after `gasb76` and the other archive producers in either workflow.
The gas producer, shipped archive and reader share the key `joint_round70_prior`.
The line-prediction contribution is 0.397e-3 OD; the separate removal-residual
contribution is 0.563e-3 OD, and the input marginal SD is 0.346e-3 OD.
Use file names and TeX labels to identify objects; manuscript numbering can
change when tables are added. The immutable preceding public release is
`rc9-round80`; RC10 (`rc10-round97`) adds the restructured manuscript (Sect. 15).
The Zenodo deposit of this release is doi:10.5281/zenodo.25682252.

## 1. Vocabulary

Tier (what regenerates the object):

| Tier | Meaning |
|---|---|
| **FAST** | `python make_all.py --fast` runs the step; the object is regenerated in minutes from the shipped `data/` and the archived `outputs/`. |
| **FULL** | only `python make_all.py --full` runs the step (hours); it recomputes the archive in `outputs/` from `data/`. Under `--fast` the archived output and, for figures, the shipped PNG are what the reader gets. |
| **SHIPPED (figure)** | the PNG in `figures/` is the deliverable under `--fast`; the script that draws it is a FULL step. Each of these scripts has a `--plot` mode that redraws the figure from its archive in seconds, but `make_all.py --fast` does not call it. |
| **TYPED (table)** | the `.tex` in the manuscript is typed from archive values; no script in this repository writes the table file. The archive and the keys holding each value are given. |
| **HITRAN** | the step needs the shipped element-resolution cross-section grids `data/trace_gases/xsec_cache/` (96 `.npz`, our computation from HITRAN2020 line lists; RC10 added five H2O node grids and one CO2 single-layer grid for the atlas figure); since round 70 also the 32 line-resolved 0.0025-cm^-1 grids and the four carved line lists (D-XSEC-FINE, D-LINES) of step `closure`, which imports `hapi` (`hitran-api`) for the partition sums only. |
| **ACE** | the step reads D-ACE143, D-ACE42 or D-ACEO3, which are not shipped. `make_all.py` skips it when the extract is absent, and the archived output (and shipped PNG) is what the reader gets. Steps: `fig5`, `null`, `spike`, `ruang`, `ash`, `o3meas` (fast) and `floor1`, `floor25`, `floorc`, `nullr`, `nulld`, `nlrefit` (FULL). |
| **LINE** | the step reads D-LINES, which is not shipped. `make_all.py` skips it when the lists are absent and the archived output is what the reader gets; `python fetch/fetch_hitran_lines.py` enables it. Steps: `fpc`, `umodel`, `mprim`, `engine`, `gasb76`, `lattab`, `figlat`, `restored`, `outer` (fast) and `closure`, `cvar`, `gconv`, `robust`, `lat75`, `mtan`, `farad`, `dda`, `close76`, `stable78` (FULL). |
| **HITRAN-full** | the step needs the untrimmed HITRAN line-list cache `data/trace_gases/hitran_cache/`, which is not shipped (`fetch/build_hitran_cache.py`; hours; hitran.org). |

Input identifiers (all under `data/`; source, reduction and regeneration
script per directory in `data/PROVENANCE.md`):

| ID | Files | Source and nature |
|---|---|---|
| D-OPT-SiO2 | `optics/SiO2_KitamuraPopova.yml`, `SiO2_Kitamura2007.yml`, `Popova.yml`, `SiO2_Franta2016.yml` | silica optical constants (Kitamura 2007 + Popova 1972; Franta 2016); file copies / digitizations |
| D-OPT-MIN | `optics/Al2O3_Querry-{e,o}.yml`, `Dolomite_Querry-{e,o}.yml`, `{alumina,calcite,dolomite}_optical_{Ordinary,ExtraOrdinary}Ray.csv` | alumina, dolomite (Querry), calcite (Long 1993) optical constants |
| D-OPT-H2SO4 | `optics/palmer_williams_75_*.csv`, `optics/h2so4_members/{myhre_h2so4,biermann_h2so4}/` | Palmer & Williams (1975); Lund Myhre et al. (2003) and Biermann et al. (2000) members from the HITRAN aerosol collection |
| D-OPT-ASH | `optics/ash_deguine2020/` | Deguine et al. (2020) volcanic-ash optical constants (ARIA) |
| D-GLO | `glossac/GloSSAC_V2.23_subset.nc` | NASA GloSSAC V2.23, 525 and 1020 nm, <= 40 km; subset by `fetch/reduce_glossac.py` |
| D-ACE143 | `ace/v52_subset/residual/<occ>/*.gz` for the 143 occultations of `ace_floor/sample.csv`; `ace/v52_subset/occultationlist.csv` | ACE-FTS v5.2 Level-2 residual release (FRDR, doi:10.20383/103.01245), registered access; **not shipped** (ACE-FTS data are not redistributed): built locally as a bit-identical subset by `fetch/reduce_ace_v52.py` (Sect. 7) |
| D-ACE42 | `ace/v52_subset/residual/<occ>/*.gz` for the 42 occultations of `ace/ash_lecours2026/ash_manifest_v52.txt` | same release, same reduction, **not shipped** (Sect. 7) |
| D-ACEO3 | `ace/o3_l2_v52/o3_profiles_v52.csv.gz` (192 occultations) | ACE-FTS v5.2 Level-2 O3 profiles; **not shipped**, built locally as a column extract by `fetch/reduce_ace_o3_l2.py`; occultations listed in `ace/o3_l2_occultations_v52.txt` |
| D-ACEREV | `ace/revision20260909/{matrix_19_22,basis,optics}.npz` | **derived product**: the 2-cm^-1 common-grid residual matrix of the 143 occultations at 19-22 km, the two-mode ensemble basis and the sulfate optics library, built from D-ACE143 and D-OPT-H2SO4 by the `reproduce/ace_floor/revision_*.py` scripts (not a `make_all` step) |
| D-FLOOR | `ace_floor/w0p1/`, `ace_floor/w0p25/`, `ace_floor/w0p1_c880/` (`atlas.json`, per-element `.json/.csv`, `manifest.json` with hashes, `matrix_*.npz`), `ace_floor/sample.csv` | **derived product**: the ACE residual-floor analysis records, built from D-ACE143 by FULL steps `floor1`, `floor25`, `floorc` |
| D-ATLAS | `ace_atlas/Tropics_016-020km.txt.gz`, `Tropics_020-024km.txt.gz` | ACE Atmospheric Atlas (Hughes et al. 2014, public), 950-1300 cm^-1 window by `fetch/reduce_ace_atlas.py` (950-1250 before round 70) |
| D-XSEC | `trace_gases/xsec_cache/*.npz` (96 grids) | **derived product**: Voigt cross-section grids computed by `saimon.trace_gases` from HITRAN2020 line lists for the paper's bands, gases and (T, P); `fetch/build_hitran_cache.py` |
| D-XSEC-FINE | `trace_gases/xsec_cache/{o3,n2o,ch4,h2o}_1067_1294_T*_P*_s0.0025.npz` (32 grids, 27 MB) | **derived product** (round 70): line-resolved 0.0025-cm^-1 Voigt grids of the four co-retrieved gases over 1067-1294 cm^-1 at the five budget nodes and at (T_eff, T_eff +- 5 K, P_eff); `fetch/build_finegrid_window.py` from D-LINES |
| D-LINES | `trace_gases/hitran_cache/cont_{o3,n2o,ch4,h2o}_1042_1319.{data,header}` | HITRAN2020 line lists of the four gases over 1042-1319 cm^-1; **not shipped** since RC11, downloaded by `fetch/fetch_hitran_lines.py` (a minute) and verified against `fetch/hitran_lines.sha256` |
| D-TG | `trace_gases/{afgl,mpi_mainz,mt_ckd,cfc_xsec,pseudolines}/` | AFGL profiles, MPI-Mainz UV/Vis, MT_CKD H2O continuum, HITRAN CFC `.xsc`, ClONO2 pseudo-lines, molecule metadata; file copies |
| D-DIG | `digitized/Segev2026_Fig2b.csv`, `Segev2026_CDF_best.xlsx`, `Wrana2021_Fig2a.csv`, `Wrana2021_Fig3.csv`, `Lederer2026_Fig2_massfraction.csv` | digitized / author-provided tables |
| D-MOD | `models/Silica_05_no_coagulation_with2D.nc` | Lederer et al. (2026) 2-D transport-model field, +-41 deg / 51 hPa injection |
| D-LEC | `ace/ash_lecours2026/{ash-sulfate_missionwide,data_pcc,data_calbuco}.txt`, `README.md`; `ash_manifest_v52.txt` (ours) | Lecours, Boone & Bernath (2026), Zenodo doi:10.5281/zenodo.21479502 |

Archived derived products in `outputs/` that other steps read (all
shipped; "A-" identifiers):

| ID | Files | Produced by | Tier of the producer |
|---|---|---|---|
| A-CBT | `outputs/calibrated_background_thresholds.json` | step `cbt` (`reproduce/calibrated_background_thresholds.py`) | FULL, 30-60 min. Holds the element grids, the per-element floors and the baselines; read by nearly every other step |
| A-CBP | `outputs/calibrated_background_problem.json` | step `cbp` | FULL, ~1 h |
| A-FLOORW | `outputs/round43_tracegas/gas_removal_floor_widths.csv` | step `floorw` | FULL, HITRAN, 1 min; the 8.80-um budget row |
| A-ALT | `outputs/detectability_2d/floor_altitude_scan.csv`, `floor_altitude_scan_w0p1.csv` | `reproduce/scan_floor_altitude.py` — **not a `make_all` step** (logs `outputs/round53_tracegas/scan_floor_altitude*.log`) | HITRAN; the floor versus tangent altitude read by `design` and `fig6` |
| A-ENG | `outputs/detectability_2d_calibrated/engine_{band,window}_{quiet,postHT}.npz` | step `fig6` | FULL; cached background engines that step `mat` requires (`assert cache.exists()`) |
| A-MAP | `outputs/detectability_2d_calibrated/map_pm41*.npz`, `results.json`, `results_o3lat.json`, `mmin_lat_*.csv` | steps `fig6`, `fig6o3` | FULL; read by `tablat` |
| A-FARIR | `outputs/materials_calibrated/farir_band_floors_w0p1.json` | `reproduce/farir_band_floors_w0p1.py` — **not a `make_all` step** (log `outputs/round53_tracegas/farir_band_floors_w0p1.log`) | HITRAN-full (HNO3); the far-infrared per-element floors of Table 8 |
| A-SCISAT | `outputs/scisat_atlas/taus_h{18.0,20.0,21.9}.npz` | `reproduce/analyze_ace_atlas.py --rebuild` — **not a `make_all` step** | HITRAN; the gas model drawn against the atlas in Fig. 3 |
| A-LAND | `outputs/slant_od_landscape_curves.npz` | step `fig1` with `--recompute` (included in `fetch/build_hitran_cache.py`) | HITRAN; the gas, Rayleigh, sulfate and material curves of Fig. 2 |
| A-ACEV52 | `outputs/ace_v52/{basis_spectra_cal.npz, fullspectrum.csv, fullspectrum_stats.json, nulltest.csv, nulltest_stats.json, mir_bands.csv, anchor_constrained_fits.json, glossac_matched_saod525.npz, sulfate_shape_grid.npz, element_sampling.json, spike_test.json, nulltest_convention.json, nulltest_resolution.json, ash_positive_control.{csv,json}}` | steps `fig5`, `null`, `nullc`, `spike`, `elem`, `ash` (FAST) and `nullr` (FULL) | recomputed from D-ACE143 / D-ACE42 by `--fast`, except `nulltest_resolution.json` |
| A-RESOLC | `outputs/resolution_fine_grid_cache.npz` | step `resol` | FULL; fine-grid Mie cache |
| A-TG | `outputs/o3_removal/*`, `outputs/snr_trade/*`, `outputs/highres/*`, `outputs/{alumina,calcite,dolomite}/*.csv`, `outputs/round43_tracegas/*.log`, `outputs/round53_tracegas/*.log` | steps `oe`, `snr`, `highres`, `limb`, `det` and the scripts `material_trace_gas_removal.py`, `calcite_trace_gas_removal.py` (not steps) | HITRAN / HITRAN-full; the Appendix D archives and the logs of every HITRAN run |
| A-CLOSURE | `outputs/element_observable_closure.json`, `.npz` | step `closure` (`reproduce/element_observable_closure.py`; round 70) | FULL, HITRAN (D-XSEC-FINE, D-LINES), ~45 min with `--ndraw 100` (the shipped archive; the Monte Carlo dominates); read by `tabD2` and `fig4` |
| A-RANK | `outputs/marginal_rank.{json,txt}` | step `rank` (round 70) | FAST, 3 min; A-CBT, A-CBP, A-ENG |
| A-LAT70 | `outputs/latitude_declared_level.json` | step `lat70` (round 70) | FAST, 1 min; A-MAP, D-MOD, `outputs/m2_vertical_correlation_floor.json`, `outputs/ace_v52/fullspectrum.csv` |
| A-RADIO | `outputs/radiometric_budget.{json,txt}`, `tables/radiometric_budget.tex` | step `radio` (round 70) | FAST, seconds; A-LAND (20-km optical depths), `reproduce/mir_detector_etc.py` |
| A-UNIAX | `outputs/materials_uniaxial.json`, `tables/optical_constants_provenance.tex` | step `uniax` (round 70) | FULL, ~30 min; A-ENG, A-CBT, D-OPT-MIN, D-OPT-SiO2 |
| A-TAIL | `outputs/psd_tail_coagulation.json` | step `tail` (round 70) | FAST, ~5 min; D-DIG (Segev tables), A-ENG, A-CBT, D-OPT-SiO2 |
| A-NULLD | `outputs/ace_v52/nulltest_diagnostics.json`, `nulltest_diagnostics_perocc.csv`, `basis_diag_<case>.npz` (caches) | step `nulld` (round 70) | FULL, ~15 min; D-ACE143, D-ACEREV, A-ACEV52 (`basis_spectra_cal.npz`, `spike_test.json`, `ash_positive_control.csv`), A-CBT |

In every row below the software commit is `c523d6c` (Sect. 0 above); the
column is kept so that a later release can record a different commit per
row if a step is re-run.

## 2. Figures

The object numbers of Sects. 2 and 3 follow the manuscript of `rc19-round131`. The other columns of a row keep the wording of the round that last changed its producer, and the dated sections below (Sects. 4 to 15) keep the numbering of their own candidate. Objects without a row here are in the manuscript map of Sect. 0, which lists every figure and table by file name: Fig. I3 (`ace_gray_term.png`), Table 1 (`mass_density_conversion.tex`), Tables A1 and A2 (`notation_physical.tex`, `notation_retrieval.tex`), Table F6 (`error_budget_scenarios.tex`), Table J1 (`ace_control_diagnostics.tex`), Tables L1 and L2 (`materials_comparison.tex`, `materials_farir.tex`).

| Paper object | Script / `make_all` step | Inputs | Output file(s) | Tier | Key assumptions | Commit |
|---|---|---|---|---|---|---|
| Fig. 1, `figures/spectral_shapes_problem.png` (`fig:spectral_shapes_hires`, Sect. 2) | `reproduce/plot_spectral_shapes_paper.py`, step `fig3` | D-OPT-SiO2 (Kitamura+Popova, Franta 2016); D-OPT-H2SO4 (member LM65T223) and D-GLO through the imported `calibrated_background_thresholds` background module | `figures/spectral_shapes_problem.png` | FAST (full recomputation; Mie only) | normalized extinction at z = 20 km; calibrated two-component sulfate background (CAL_QUIET, LM65T223); silica r_med = 268 nm, sigma = 1.31 | c523d6c |
| Fig. 2, `figures/slant_od_landscape.png` (`fig:landscape`, Sect. 3) | `reproduce/plot_slant_od_landscape_paper.py`, step `fig1` | A-LAND (archived curves); when recomputed (`--recompute`): D-XSEC / HITRAN line lists, D-TG (AFGL US-standard profiles, CFC `.xsc`, MT_CKD, MPI-Mainz), D-OPT-SiO2, D-OPT-MIN, D-OPT-H2SO4, D-GLO | `figures/slant_od_landscape.png` | FAST replays the archived curves; the curves themselves are HITRAN (`fetch/build_hitran_cache.py` lists `fig1`) | 20-km tangent; US-standard atmosphere and AFGL profiles; total trace gas only; calibrated background; the four materials at 1 Tg. The script docstring says "HITRAN2024 lines" while `data/PROVENANCE.md` says HITRAN2020 for the shipped grids — to confirm which edition the archived curves used | c523d6c |
| Fig. I1, `figures/scisat_ace_atlas_874.png` (`fig:ace_atlas`, App. I) | `reproduce/plot_ace_atlas_figure.py`, step `fig4`, from A-CLOSURE (`atlas_test/fine_boxcar`); the archive itself is written by step `closure` | A-CLOSURE; when recomputed: D-ATLAS (16-20 km tropical bin, 1067-1294 cm^-1), D-XSEC-FINE, D-LINES, A-CBT, D-OPT-SiO2, D-OPT-H2SO4 | `figures/scisat_ace_atlas_874.png` | FAST replays the archive; `closure` (FULL, HITRAN) recomputes it | both sides in the element observable -ln<T> on 0.02-um boxcars at the 18-km tangent; line-resolved O3, N2O, CH4, H2O, CFC-12 and the calibrated sulfate background with one O3 amplitude fitted on the 9.2-um element (0.75; 0.99 gas-only); the 8.80-um element predicted to -0.037 OD of the measured 0.453 OD. The superseded mean-optical-depth version (0.02-um-sampled <tau>, A-SCISAT) is still drawn by `reproduce/plot_ace_atlas_paper.py` (no step) | rc5-round70 |
| Fig. 3, `figures/ace_mir_aerosol.png` (`fig:ace_mir_aerosol`, Sect. 4.2) | `reproduce/ace_mir_aerosol.py`, step `fig5` | D-ACE143 (all tangent heights) + `occultationlist.csv`; D-ACEREV; D-FLOOR (`w0p1/` scores); D-GLO (matched SAOD525 anchors); D-OPT-SiO2. The script also names `data/ace_floor/w0p1_874/19_22_8.74um_scores.csv`, which is not shipped — the referee's `--fast` run succeeded, so the path must be optional; to confirm | `figures/ace_mir_aerosol.png`; `outputs/ace_v52/{mir_bands.csv, anchor_constrained_fits.json, glossac_matched_saod525.npz}` | FAST — full recomputation from the shipped ACE extracts (3 min) | slant space (no onion peel; ACE tangent heights refraction-corrected); 8.80-um element 8.75-8.85 um and 4.0-um continuum element; tau = -ln<T_resid> | c523d6c |
| Fig. 4, `figures/detectability_2d_mass_contours_adopted.png` (`fig:2d_mass_contours`, Sect. 6) | `reproduce/adopted_latitude.py --figure`, step `figlat`; the archive behind it from `reproduce/detectability_2d_calibrated.py`, step `fig6` (35 min); `--plot` redraws from the archive | A-CBT; D-FLOOR (`w0p1/atlas.json`: the 16-19 / 22-25 km floor ratios); A-ALT; D-GLO; D-MOD; D-OPT-SiO2; D-OPT-H2SO4 | `figures/detectability_2d_mass_contours.png`; `outputs/detectability_2d_calibrated/{results.json, map_pm41.npz, map_pm41_103hPa.npz, mmin_lat_*.csv, engine_*.npz}` | SHIPPED (figure) under `--fast`; FULL recomputes | +-41 deg / 51 hPa sustained-injection field (lifetime 1.11 yr) on the calibrated background; three floor scenarios (held, OE per altitude, atlas ratio); orbits ISS-like 51.6 deg and dedicated 70 deg; matched-filter campaign gain. Variant step `fig6o3` (`--o3-latitude outputs/o3_slant_latitude_measured.json`) writes `results_o3lat.json` and `figures/detectability_2d_mass_contours_o3lat.png` (figure not in the paper; feeds Table 7) | c523d6c |
| Fig. B1, `figures/segev_psd_fit.png` (`fig:segev_psd`) | `reproduce/fit_segev_psd.py`, step `figA1` | D-DIG (`Segev2026_Fig2b.csv`, `Segev2026_CDF_best.xlsx`) | `figures/segev_psd_fit.png` | FAST (full recomputation) | single-mode lognormal fits of the measured CDFs, truncated at 4 um; the D300o case gives the baseline r_med = 268 nm, sigma = 1.31 | c523d6c |
| Fig. B2, `figures/refractive_index_problem.png` (`fig:ri_compare`) | `reproduce/plot_refractive_index_paper.py`, step `fig2` | D-OPT-SiO2 (`SiO2_Kitamura2007.yml`, `Popova.yml`, `SiO2_Franta2016.yml`); D-OPT-H2SO4 (LM65T223 member, as the forward model uses it) | `figures/refractive_index_problem.png` | FAST (file plot) | sulfate curve = the calibrated background's member optics; NIR/MIR split at 3 um | c523d6c |
| Fig. B3, `figures/glossac_tropical_saod.png` (`fig:glossac_saod`) | `reproduce/reproduce_glossac_tropical_saod.py --paper`, step `figA2` | D-GLO | `figures/glossac_tropical_saod.png` | FAST (full recomputation from the subset) | tropical SAOD at 525 and 1020 nm from the shipped GloSSAC slice | c523d6c |
| Fig. I2, `figures/ace_floor_atlas.png` (`fig:ace_floor_atlas`) | `reproduce/ace_floor/residual_floor_paper1.py`, step `tabE1` | D-FLOOR `w0p1/` (`atlas.json`, `manifest.json`, `paired_sd_reductions.json`, `sensitivity.json`) and `w0p25/` (comparison column) | `figures/ace_floor_atlas.png`, `tables/ace_residual_floors.tex`, `ace_floor_export.json` (hashes of the archive, the exporter and both outputs) | FAST exports from the archive after verifying its hashes; the archive is FULL (steps `floor1`, `floor25` from D-ACE143, 30 min each) | 0.1-um elements at 19-22 km; one native tangent spectrum per occultation; complete calendar-year holdout; 500 bootstrap draws, seed 20260909 (`w0p1/config.json`) | c523d6c |
| Not in the manuscript, `figures/resolution_sensitivity_calibrated.png` (`fig:resolution_sensitivity`) | `reproduce/resolution_sensitivity_calibrated.py`, step `resol` (20 min); `--plot` redraws | A-CBT; D-FLOOR (`w0p1_c880/atlas.json`, `w0p25/atlas.json`, `w0p25/19_22_8.8um.json`); D-OPT-SiO2; A-RESOLC | `figures/resolution_sensitivity_calibrated.png`, `outputs/resolution_sensitivity_calibrated.json` | SHIPPED (figure) under `--fast`; FULL recomputes | Mie columns on a 0.005-um grid box-averaged into elements of width dlam; floors interpolated from the measured 0.1-um atlas SDs scaled to the 8.80-um budget; correlation lengths ell; five grid placements | c523d6c |
| Not in the manuscript, `figures/design_sensitivity_calibrated.png` (`fig:design_sensitivity`) | `reproduce/design_sensitivity_calibrated.py`, step `design` (20 min); `--plot` redraws | A-CBT; A-CBP; A-ALT; D-OPT-SiO2 (Kitamura+Popova, Franta 2016); D-DIG `Lederer2026_Fig2_massfraction.csv` for the agglomerate rows (to confirm) | `figures/design_sensitivity_calibrated.png`, `outputs/design_sensitivity_calibrated.json` | SHIPPED (figure) under `--fast`; FULL recomputes | z = 20 km; triplet + band / window; seven-parameter fit; scans of sigma_psd, r_med, visible noise, altitude, floor scale, background loading, enlarged background families | c523d6c |

Figures shipped in `figures/` that are **not** in the paper: `ace_ash_positive_control.png` (step `ash`; its `\includegraphics` is commented out in Sect. 4.3), `ace_fullspectrum_nulltest.png` (step `null`), `ace_ruang_bandshape.png` (step `ruang`), `detectability_2d_mass_contours_o3lat.png` (step `fig6o3`), `snr_integration_time_trade.png` (step `snr`).

## 3. Tables

| Paper object | Script / `make_all` step | Inputs | Output file(s) | Tier | Key assumptions | Commit |
|---|---|---|---|---|---|---|
| Table F1, `tables/parameter_counts.tex` (`tab:parameter_counts`, App. F) | none | — | — | TYPED; definitional (the count of fitted parameters per configuration), no computation | the six background parameters, the material amplitude, the self-calibration constant of the ACE fits, the gray offset of the robustness test | c523d6c |
| Table 2, `tables/error_budget.tex` (`tab:error_budget`, Sect. 3; rewritten in round 70 on the element observable: the eight rows are typed from A-CLOSURE `removal_budget_880` (photon 4.08e-4, line 2.29e-4, prior 2.06e-4, total 5.12e-4 OD at S = 2000; 2.10e-4 at S -> inf), `joint_vs_two_stage_window`, `joint_band` and `snr_scan`; the archived mean-optical-depth budget 2.466e-3 OD (A-FLOORW) is quoted for comparison) | steps `closure` (round 70) and, for the retained rows, `onion` (`onion_peel_geometry_exact.py`), `floorw`, `floorc`, `cbt`, `design`, `det` / `snr` | `saimon/onion_peel.py` (g = 1.097, P_kk = 159.9 km, 1/|G_k| = 145.7 km); A-FLOORW row (8.8, 0.1): `sigma_removal_od` = 2.4656e-3; D-FLOOR `w0p1_c880/atlas.json` 19-22 km (8.80-um SD 1.858e-3; per-element range); A-CBT `floor_anchor/floor_scale` = 1.327; `outputs/design_sensitivity_calibrated.json` `archived/{band,window}/mir_offset` (band 0.0998); photon term 6.9e-6/S m^-1 from the SNR-trade / detector steps (`outputs/round43_tracegas/{snr_integration_time_trade,mir_detector_etc}.log`; exact source to confirm) | — | TYPED from the archives named | OD slant per 0.1-um element at a 20-km tangent; edge-grid onion peel | c523d6c |
| Earlier candidates only (not input by the manuscript), `tables/nulltest_conventions.tex` (`tab:nulltest_conventions`, Sect. 4.3) | `reproduce/paper1_tables_round53.py`, step `tab53`, from `outputs/ace_v52/nulltest_convention.json` (step `nullc`), which reads `fullspectrum.csv` / `fullspectrum_stats.json` / `basis_spectra_cal.npz` (step `null`), A-CBT and `outputs/window_vis_roster_sweep.json` (step `roster`, FULL 10 min) | D-ACE143 (101 occultations with a tangent within 1.5 km of 20.5 km), D-ACEREV, D-OPT-SiO2, A-CBT | `tables/nulltest_conventions.tex`, `outputs/ace_v52/nulltest_convention.json` | FAST (the `.tex` is generated; `null` -> `nullc` -> `tab53` recompute from the shipped ACE extracts) — except the linearized rows that read the roster archive (FULL) | tangent nearest 20.5 km, ties to the lower height; bin-wise self-calibration by the >= 30 km median; rho = 2.33 at the 20.5-km median tangent | c523d6c |
| Earlier candidates only (not input by the manuscript), `tables/ace_control_summary.tex` (`tab:ace_control`, Sect. 4.3) | steps `null`, `spike`, `nullc`, `ruang`, `ash` | `outputs/ace_v52/fullspectrum_stats.json` (`n` 101; `full/sigma_emp` 0.02645, `full/median_M` 0.01138, `full/mmin_3sigma` 0.07935); `nulltest_convention.json` (`rho` 2.335 -> 0.18 Tg per shell); `spike_test.json` (`0.1/full/median` 0.1110, `sigma_emp` 0.02544); `ash_positive_control.json` (`n_ash_spectra` 56, `n_ash_occ` 41, `n_null` 101, `ash/frac_ash_gt3` 0.946 = 53/56, `null/frac_ash_gt3` 0.0099 = 1/101, `ash/frac_prefer_ash` 0.964 = 54/56, `lecours_compare/ratio_median_fixed_psd` 1.84 with `n` 9, `ash/M_sil_both_median` -0.012 +- 0.100). **Ruang row**: the numbers are printed by `ace_ruang_bandshape.py` (step `ruang`) and are not archived to a JSON — to confirm | — | TYPED; all steps FAST | see the row scripts | c523d6c |
| Table 3, `tables/design_baseline.tex` (`tab:design`, Sect. 5) | none writes it; numbers from steps `cbt`, `det`, `snr`, `fig6`, `far` | A-CBT (`band01_elements_um`, `window_elements_um`, `band01_floors_converted_m1`: the floor range 1.7-9.5e-8 m^-1 — to confirm against the array), `outputs/detectability_2d_calibrated/results.json` `orbits/ISS-like` (`per_day` 30.22, `lat_min/max` -70.3 / +69.9), `outputs/false_alarm_trials.txt` (decision threshold 1.51 x 0.099 = 0.15 Tg at one false alarm per year), Table B1 for the visible/NIR errors | — | TYPED; requirements table | — | c523d6c |
| Table K1, `tables/robust_summary.tex` (`tab:robust_summary`, App. K) | steps `design`, `resol`, `m2`, `coat`, `cbt` | `outputs/design_sensitivity_calibrated.json`: `sets/{band 8-13 @0.1, window 7.8-9.3 @0.1}/{sigma_psd, rmed, franta, g_vis, altitude, third_mode, second_member, agglomerate}` and `archived/{band,window}/{post_ht, optics_swap, mir_offset, uniform_floors, floor_scan, loading}`; `outputs/resolution_sensitivity_calibrated.json` (element width 0.05 / 0.25 um; correlated floors ell = 0.1 / 0.25 um); `outputs/m2_vertical_correlation_floor.json` `thresholds_tg/{band,window}/mixed_measured` (0.0767 / 0.1072); `outputs/sulfate_coating.json` `sets/*/{0.1,0.3}` ; `peak_um_vs_rmed` (8.79 -> 8.84 um). The coagulation row (1 / 8 Tg yr^-1) comes from the `agglomerate` set — to confirm | — | TYPED; `design`, `resol`, `coat` are FULL, `m2` FAST | perturbations one at a time around the 0.099 / 0.138 Tg baselines | c523d6c |
| Earlier candidates only (not input by the manuscript), `tables/latitude_scenarios.tex` (`tab:latitude_scenarios`, Sect. 6) | `reproduce/latitude_scenarios.py`, step `tablat` | A-MAP (`map_pm41.npz`, `map_pm41_o3lat.npz`) | `tables/latitude_scenarios.tex`, `outputs/latitude_scenarios.json` | FAST (table from the archived maps); the maps are FULL (`fig6`, `fig6o3`) | fixed 20.5-km bin versus best height; coverage = latitudes with threshold < 0.1 Tg; four scenarios (reference floor / measured altitude floor / measured ozone / both) | c523d6c |
| Table 4, `tables/materials.tex` (`tab:materials`, Sect. 7; design-band columns since round 70 from A-UNIAX `materials/<m>/b/{mmin_tg/{quiet,postHT}, peak_ext_m1_per_Tg}` under the Clausius-Mossotti average: calcite 0.780/0.776, dolomite 1.139/1.137, alumina 0.153/0.154 Tg; the ray-mean values below are reproduced by `materials/<m>/a`) | `reproduce/materials_uniaxial.py`, step `uniax` (round 70, 30 min); `reproduce/materials_calibrated_thresholds.py`, step `mat` (20 min) for the window and far-infrared columns. Note (round 70 port): `saimon/materials.py` now carries the working repository's Cauchy smoothing of the alumina ray-mean index below 5 um and the end-value hold outside the tables (October 2026); `mat` re-run with it leaves silica, calcite and dolomite unchanged to 1e-9 and moves alumina by -0.2 % in the band (0.1499 -> 0.1496 Tg, 0.150 as quoted), -0.15 % in the red extension (0.1461 -> 0.1459) and +12 % in the window (13.5 -> 15.2 Tg quiet, 11.4 -> 12.9 post-HT; the text's "13-25 Tg" lower end becomes 15 Tg); the shipped archive and `reference_outputs/outputs/materials_results.json` are the re-run | A-CBT; A-ENG (asserted present); A-FARIR; D-OPT-SiO2, D-OPT-MIN via `saimon.sai` factories | `outputs/materials_calibrated/results.json`: `materials/<m>/band/{quiet,postHT}` (0.099/0.098, 0.767/0.765, 0.731/0.735, 0.147/0.147), `window/quiet` (13-25 Tg for the three alternatives), `farir/{triplet_plus_farir_quiet, band_plus_farir_quiet, floor_scan, floors_m1, peak_wl_um}`, `peak_tau_per_Tg_20km_band/wl_um` | TYPED from the archive; `mat` is FULL and depends on `fig6` (A-ENG) and on A-FARIR, which no `make_all` step regenerates (HITRAN-full) | ray-arithmetic-mean optics for the uniaxial crystals; the silica detection PSD for every material; far-IR band of fifty 0.1-um elements with per-element OE floors bounded below by the SNR-2000 floor 3.4e-9 m^-1; brackets at 3x and 10x the floors | c523d6c |
| Table C1, `tables/sage3_level2_errors.tex` (`tab:combined`, App. C) | `reproduce/tableB1_predicted.py`, step `tabB1` (rewrites the "Predicted" column in place) | `saimon/onion_peel.py` constants; SNR = 2000, eps_R = 0.4 %, P_kk = 160 km, g = 1.10. The "Observed" column is Wrana et al. (2021) v5.1 values typed in the manuscript (D-DIG holds the digitized Wrana figures, not this column — to confirm) | `tables/sage3_level2_errors.tex` | FAST (predicted column generated); observed column TYPED from the literature | ATBD extinction profile with Angstrom exponent 1.73 at 20 km; full spherical Rayleigh limb integral | c523d6c |
| Table D1, `tables/fisher_inputs.tex` (`tab:input`, App. D) | step `cbp` (`calibrated_background_problem.py`, ~1 h) | `outputs/calibrated_background_problem.json` key `input_table`; A-CBT `floor_anchor` for the 8800-nm sigma_k (1.692e-8 m^-1) | — | TYPED from the archive; `cbp` is FULL | z = 20 km; calibrated two-component background; visible/NIR errors floored at SNR = 2000 | c523d6c |
| Earlier candidates only (not input by the manuscript), `tables/st_sensitivity.tex` (`tab:st_sensitivity`, App. D) | step `stT` (`analyze_st_temperature_sensitivity.py`, 8 min) | HITRAN line lists (marked "[HITRAN line lists]" in `make_all.py`; the shipped grids do not suffice); D-TG | printed; archived log `outputs/round43_tracegas/analyze_st_temperature_sensitivity.log` | TYPED from the printed output; the step is HITRAN-full; the shipped log is the record | +-15 K at fixed column and pressure; line-intensity S(T) only | c523d6c |
| Table B1, `tables/optical_constants_provenance.tex` (`tab:optical_provenance`, App. B) | `reproduce/materials_uniaxial.py`, step `uniax` (written from the `provenance` block of A-UNIAX) | D-OPT-SiO2, D-OPT-MIN, D-OPT-H2SO4 (file headers and the loaders of `saimon.materials` / `saimon.refractive_index`) | `tables/optical_constants_provenance.tex` | FULL (`uniax`) | source, range, temperature, interpolation and density per material as the code applies them | rc5-round70 |
| Tables F2 and F3, `tables/element_closure.tex` first and second parts (`tab:element_closure`, `tab:element_closure_sens`, App. F) | `reproduce/element_closure_table.py`, step `tabD2`, from A-CLOSURE | A-CLOSURE (`setup`, `removal_budget_880`, `joint_vs_two_stage_window`, `joint_band`, `snr_scan`, `response_knowledge`, `observable`, `rho_slant_to_shell_20km`) | `tables/element_closure.tex` | FAST (table); `closure` FULL for the archive | joint 38-parameter state and priors; window 7.8-9.3 um, 20-km tangent, S = 2000, sigma_eta = 2 %; masses 3 sigma per 0.5-km shell (slant x 2.61) | rc5-round70 |
| Tables F4 and F5, `tables/element_closure.tex` third and fourth parts (`tab:element_mc`, `tab:element_mc_variants`, App. F) | same script and step | A-CLOSURE `monte_carlo/{baseline,<variant>}/<mass>/{bias_median, sd, posterior_sigma_median, coverage_1sig, coverage_2sig, p_detect_3sig, p_detect_4p54sig}` (100 draws per mass, 33 per variant) | `tables/element_closure.tex` | FAST (table); `closure` FULL for the archive (`--ndraw 100`, the shipped archive; the binomial resolution of the fractions is +-5 points) | truths drawn from the priors with line, response and photon perturbations; damped iterated optimal estimation from the prior | rc5-round70 |
| Earlier candidates only (not input by the manuscript), `tables/mir_detectors.tex` (`tab:mir_detectors`, App. D; Table D2 before round 70) | none writes it; step `det` (`mir_detector_etc.py`) supports the NEP / SNR statements of the text; step `radio` (round 70) the sourced D* values | literature (detector heritage); log `outputs/round43_tracegas/mir_detector_etc.log`; A-RADIO `sourced_detectors` | — | TYPED; literature table | — | c523d6c |
| Table H1, `tables/radiometric_budget.tex` (`tab:radiometric_budget`, App. H) | `reproduce/radiometric_budget.py`, step `radio` | A-LAND (the 20-km gas, sulfate and silica optical depths at 8.80, 11.40 and 20.40 um), `reproduce/mir_detector_etc.py` (K_GEOM, element geometry), the sourced detector D* values in the script | `tables/radiometric_budget.tex`, `outputs/radiometric_budget.{json,txt}` | FAST | VOx microbolometer D* 1e9 (sourced; 2e10 is the ideal 300-K limit), 0.5-s and 0.17-s dwells, 100 reference samples, absorptance 0.8; transmission SNR 1.4-2.4e4 at 8.80 um; the systematics cap S = 2000 limits every chain | rc5-round70 |
| Table I1, `tables/ace_residual_floors.tex` (`tab:ace_floors`, App. I) | `reproduce/ace_floor/residual_floor_paper1.py`, step `tabE1` (see Fig. E1) | D-FLOOR `w0p1/` and `w0p25/` | `tables/ace_residual_floors.tex` (the exporter asserts every rounded value quoted in App. E against the archive; `tests/test_package.py::test_residual_floor_archive_quotes`) | FAST export; archive FULL (`floor1`, `floor25`) | as Fig. E1 | c523d6c |
| Table K2, `tables/element_width_scan.tex` (`tab:element_width`, App. K) | `reproduce/paper1_tables_round53.py`, step `tab53` | `outputs/resolution_sensitivity_calibrated.json` (step `resol`, FULL) and `outputs/ace_v52/nulltest_resolution.json` (step `nullr`, FULL 10 min; reads D-ACE143, D-ACEREV, D-FLOOR `w0p1/atlas.json`, A-CBT, `nulltest_convention.json`) | `tables/element_width_scan.tex` | FAST (table) over FULL archives | medians over five placements of the element grid; ACE null in the per-shell convention | c523d6c |
| Table K3, `tables/coating_scans.tex` (`tab:coating_scans`, App. K) | steps `coat` (`sensitivity_sulfate_coating.py`, 8 min) and `comp` (`sensitivity_composite_particle.py`, 8 min) | A-CBT; D-OPT-SiO2; D-OPT-H2SO4 (member); D-OPT-MIN (calcite) | `outputs/sulfate_coating.json` (`sets/*/<mu>/mmin_tg`, `shell_nm_at_rmed`, `peak_um`), `outputs/composite_particle.json` (`sets/*/<f_sil>/mmin_tg_total`, `shell_nm_at_rmed`, `silica_mass_fraction`, `peak_um_8_9`) | TYPED from the archives; both steps FULL. The manuscript's table comment cites the working-repository scripts (`scripts/sensitivity_sulfate_coating_round62.py`, `scripts/sensitivity_composite_particle_round63.py`); the public scripts are their ports and reproduce the same archives (rounds 62-63 commit) | Bohren-Huffman coated spheres (BHCOAT, validated against `saimon.mie`); sulfate density 1620.9 kg m^-3 (the member), silica 2200 kg m^-3; outer radius at the reference dispersion | c523d6c |
| Table K4, `tables/altitude_scan.tex` (`tab:altitude_scan`, App. K) | step `design` | `outputs/design_sensitivity_calibrated.json` `sets/{band 8-13 @0.1, window 7.8-9.3 @0.1}/altitude/{16,18,20,22,24}` (band 0.0550 / 0.0758 / 0.0991 / 0.1228 / 0.1431) with `altitude_floor_scale` from A-ALT | — | TYPED from the archive; `design` is FULL; A-ALT (the per-altitude floors) is not regenerated by any step (HITRAN, `scan_floor_altitude.py`) | per-element floors re-derived per tangent altitude by the OE budget | c523d6c |

## 4. Primary numbers and comparison archive inventory

The active headline values are 0.105072/0.108048 Tg from
`outputs/closure_final.json`, `estimator/{posterior_3sig_band_tg,posterior_3sig_window_tg}`.
The covariance-scenario archive `outputs/uncertainty_model.json` gives
0.105190/0.108169 Tg; these numerical differences do not change the quoted
0.105 Tg band value (the 7.8-9.3 um values round to 0.108 Tg).
The current closure is `outputs/closure_final.json`, its convergence audit is
`outputs/closure_stability.json`, and the gas decomposition is
`outputs/gas_budget_conditioning.json`. The single-sounding decision threshold
is about 0.18 Tg under the stated Gaussian search-count assumption.

The detailed inventory below includes retained comparison calculations.
Entries based on `calibrated_background_thresholds`, `element_observable_closure`
and the original map/material archives describe their specified diagonal-floor
or spectroscopic-only scenarios; they do not replace the primary values above.


| Number as quoted | Archive and key | Step (tier) | Inputs | Assumptions |
|---|---|---|---|---|
| Diagonal-floor comparison, band 0.099 Tg; window 0.138 Tg (Sects. 3, 5; Tables 5, 6) | `outputs/calibrated_background_thresholds.json` `results/"CALIBRATED quiet (LM65T223, 2-comp)"/"band 8-13 @0.1: measured floors"/"full 7-param"/"triplet + band01"/mmin_tg` = 0.09906 and `.../"window 7.8-9.3 @0.1: measured floors"/"full 7-param"/"triplet + window"/mmin_tg` = 0.13839 (asserted by `tests/test_package.py::test_thresholds_archive`) | `cbt` (FULL, 30-60 min) | D-GLO (20-25 N quiet-epoch 525-nm profile), D-OPT-SiO2, D-OPT-H2SO4, D-FLOOR (`w0p1_c880/atlas.json`, `w0p25/`), the 8.80-um budget (`saimon/onion_peel.py` `BUDGET_OD_880`; A-FLOORW) | 47 elements 7.80 ... 13.20 um (O3 core 9.3-10.0 um excluded); heritage triplet 448/756/1544 nm; per-shell convention at 20 km with g = 1.097; floors = measured atlas SDs x 1.327 |
| ACE full-spectrum null test: sigma(M) = 0.026 Tg, M_min = 0.079 Tg slant, 0.18 Tg per shell (Sect. 4.3, Tables 3, 4) | `outputs/ace_v52/fullspectrum_stats.json` `full/sigma_emp` 0.02645, `full/median_M` 0.01138, `full/mmin_3sigma` 0.07935, `n` 101; `outputs/ace_v52/nulltest_convention.json` `rho` 2.2667 (0.0794 x 2.27 = 0.18) | `null` (FAST, 5 min), `nullc` (FAST, 2 min) | D-ACE143, D-ACEREV (`basis.npz`, `matrix_19_22.npz`), A-CBT, D-OPT-SiO2 | 101 occultations at the tangent nearest 20.5 km; bin-wise self-calibration; empirical sigma = robust scatter of the fitted masses |
| Mean-optical-depth comparison floor at 8.80 um, 2.466e-3 OD = 1.692e-8 m^-1 | A-FLOORW `outputs/round43_tracegas/gas_removal_floor_widths.csv` row `target_um` 8.8, `width_um` 0.1, `sigma_removal_od` 2.4656e-3; `saimon/onion_peel.py` `BUDGET_OD_880`, `SIG_880_ABS` (asserted by `test_onion_peel_constants`); A-CBT `floor_anchor/budget_od_880` | `floorw` (FULL, HITRAN, 1 min); `onion` (FAST) | D-XSEC, D-TG (AFGL US-standard), D-OPT-SiO2 | R ~ 100 optimal-estimation co-retrieval of O3 + N2O over the window; tau_O3 = 1.154 at the element |
| Measured 8.80-um floor 1.86e-3 OD (1.858e-3), 95 % interval [1.63, 2.26] (Table E1; App. E) | D-FLOOR `w0p1_c880/atlas.json` and `w0p1/atlas.json` (19-22 km, 8.80-um element; bit-identical between the two archives, `test_c880_archive_anchor`); `tables/ace_residual_floors.tex` row "Silica 8.80"; A-CBT `floor_anchor/measured_sd_880_od` 0.00186, `floor_scale` 1.327 | `floorc`, `floor1` (FULL, 25-30 min each); `tabE1` (FAST) | D-ACE143 | held-year prediction error after the ensemble fit; one native spectrum per occultation; 500 bootstrap draws |
| Onion-peel gain g = 1.097, P_kk = 159.9 km, |G_k| = 6.863e-6 m^-1 per OD (App. B, D) | `saimon/onion_peel.py`; `outputs/onion_peel_geometry_exact.txt` | `onion` (FAST) | none (geometry) | edge-bounded 0.5-km shells, R = 6371 km, z = 20 km |
| Latitude coverages of the 20-km bin and of the best height; worst best bin (Table 7; Sect. 6) | `outputs/latitude_scenarios.json`: `fixed20_cov` = [-63, 63] / [-63, 63] / [-69, 71] / [-69, 69] deg, `best_cov` = [-89, 89] / [-69, 75] / [-89, 89] / [-79, 89] deg, `best_worst` = 0.084 / 0.205 / 0.080 / 0.132 Tg, `best_min` = 0.026 Tg, for the four scenarios in order. Related map keys: `results.json` `maps/pm41/band/quiet/oe/lat_range_20km_below_0p1` = [-69, 75]; `results_o3lat.json` same key = [-79, 89] (the values quoted in the README and guide). The scenario definitions differ between the table and those keys — to confirm that each sentence of Sect. 6 cites the intended one | `tablat` (FAST) over `fig6`, `fig6o3` (FULL) | A-MAP | coverage = threshold below 0.1 Tg; symmetric, year-round extension of the measured ozone ratios |
| Campaign gains 1.90 (ISS-like orbit) / 1.57 (dedicated 70 deg), 1.8 / 1.4 with the measured ozone floor; per-sounding peak gain 3.9 (Sect. 6) | `outputs/detectability_2d_calibrated/results.json` `scenarios/combined/band/quiet/gain_ISS-like` 1.9039, `gain_dedicated 70` 1.5740; `orbits/ISS-like/per_day` 30.22, `lat_min/max` -70.3 / 69.9; `orbits/dedicated 70/per_day` 25.35, +-86.8; `results_o3lat.json` 1.8421 / 1.4276. Peak gain 3.9 = `ref_20km/band` 0.09906 / `maps/pm41/band/quiet/oe/best_mmin` 0.0256 (to confirm) | `fig6`, `fig6o3` (FULL) | A-MAP inputs as Fig. 5 | matched filter over the year-one sampling; systematic floors not averaged as sqrt(N) |
| Materials: calcite 0.77, dolomite 0.73, alumina 0.147 Tg (silica 0.099) in the design band; far-IR columns (Table 8; Sect. 7) | `outputs/materials_calibrated/results.json` `materials/<m>/band/quiet` = 0.7665 / 0.7314 / 0.1467 / 0.0991; `band/postHT`; `farir/triplet_plus_farir_quiet` = 0.0323 / 0.0400 / 0.1280 / 0.0465; `farir/band_plus_farir_quiet` = 0.0236 / 0.0264 / 0.0749 / 0.0355; `farir/floor_scan` for the 3x / 10x brackets | `mat` (FULL) | A-CBT, A-ENG, A-FARIR, D-OPT-MIN | as Table 8 |
| Ash positive control: 56 spectra of 41 occultations; ash above 3 sigma in 53/56 against 1/101 in the null sample; ash shape preferred in 54/56; silica channel not fooled; column 1.8x the published value for 9 matched spectra (Sect. 4.3, Table 4) | `outputs/ace_v52/ash_positive_control.json` `n_ash_spectra` 56, `n_ash_occ` 41, `n_null` 101, `ash/frac_ash_gt3` 0.9464, `null/frac_ash_gt3` 0.0099, `ash/frac_prefer_ash` 0.9643, `ash/frac_sil_gt3` 0.0, `ash/M_sil_both_median` -0.0119 (robust SD 0.0999), `lecours_compare/ratio_median_fixed_psd` 1.841, `n_lecours_retrieval` 9 (asserted by `test_ash_positive_control_archive`). 42 flagged occultations are shipped (`ash_manifest_v52.txt`, `test_ash_occultations_shipped`); 41 contribute spectra at 9-14.5 km — to confirm the reason for the one difference | `ash` (FAST, 5 min) | D-ACE42, D-LEC, D-ACEREV, D-OPT-ASH, A-CBT | ash optics of Deguine et al. (2020), r_m = 0.085 um, S = 1.6; the same eight-parameter fit as the null test with an ash amplitude added |
| False alarms: 3.64e5 tests per year (33 bins x 30.2 events per day); 4.54 sigma per test for one false alarm per year, decision threshold 1.51 x M_min (0.15 Tg), P_det 0.06 at M_min and 0.93 at 2 M_min; 1.33 at one per month; 1.35 bare-3-sigma false positives per day (Sect. 5) | `outputs/false_alarm_trials.txt`, block "all 33 bins per event" | `far` (FAST) | none (Gaussian statistics; the event rate from `results.json` `orbits/ISS-like`) | Gaussian, independent errors |
| Silica extinction peak 8.80 um (Sect. 3.1) | `outputs/silica_peak_wavelength.txt` ("KitamuraPopova rmed= 268 sg=1.31: mono peak 8.800 um"; Franta 2016: 8.760 um); `test_silica_extinction_peak_is_at_8p80_um` | `peak` (FAST) | D-OPT-SiO2 | lognormal PSD r_med = 268 nm, sigma = 1.31 |
| Measured slant tau_O3 ratios 0.92 / 0.94 / 0.50 at a 20-km tangent (floor factors 0.93 / 0.95 / 0.60) at 20-25 N, 35-55 N, 60-90 S (Sect. 6) | `outputs/o3_slant_latitude_measured.json` `bands/<band>/ratio_median[16]` (h_tan 20.0 km) = 0.9185 / 0.9376 / 0.5024, `floor_factor[16]` = 0.9313 / 0.9473 / 0.6044, `n` = 138 / 17 / 27 of `per_occultation_n` 192 (`test_o3_latitude_measured_extract`) | `o3meas` (FAST) | D-ACEO3, A-CBT, A-FLOORW | reference = US Standard 1976 density x AFGL US-standard O3 VMR; floor line term linear in tau_O3 |
| Vertically coherent database term (Table 6 row; App. D.6): band 0.077, window 0.107 Tg | `outputs/m2_vertical_correlation_floor.json` `thresholds_tg/{band,window}/mixed_measured` = 0.0767 / 0.1072 (`mixed` = 0.0423 / 0.0592; `ratios/white_over_coherent_line` 5.18) | `m2` (FAST) | A-CBT, A-FLOORW | the line-intensity term coherent between tangent heights, the measured scatter white |
| 0.1 Tg of silica in observables: 0.093 cm^-3 at 20 km, 7.9e4 cm^-2, 9 % of the background's particles above 0.15 um, +16 % / +33 % of the vertical OD at 525 nm / 8.80 um (Sects. 1, 8) | `outputs/signal_vs_background.json` `silica/0.1/{n20_cm3 0.0933, column_cm2 7.91e+04}`, `ratios_0p1Tg_over_background/{n20_cm3_over_bg_above_015um 0.0937, vert_525 0.165, vert_880 0.334}` (`test_signal_vs_background_archive`) | `obs` (FAST, 1 min) | D-OPT-SiO2, D-GLO, D-OPT-H2SO4 via the background module | calibrated two-component background (modes 60 nm / sigma 1.6 and 1500 nm / sigma 1.8) |
| GloSSAC anchor at 20-25 N: 0.00451 (median SAOD525, 2016.5-2018.5, unchanged on the SAGE III/ISS-only epoch; Sect. 2.2) | `outputs/glossac_epoch_check.txt` (median 0.00451 both epochs; ratio 1.000). A-CBT `saod_cal_20_25N_quiet` = 0.00446 is a different statistic of the same slice — to confirm which one each sentence quotes | `gepoch` (FAST); `cbt` | D-GLO | — |
| Reservoir masses, App. A: quiet 0.40, elevated 1.00, post-eruption 24.2 Tg H2SO4 | `outputs/reservoir_mass_saod.json` `presets/{quiet,elevated,post_eruption}/M_H2SO4_Tg` (`test_reservoir_mass_archive`) | `mass` (FAST, 1 min) | D-GLO, D-OPT-H2SO4 | — |
| Sulfate shell / composite particle thresholds (Table F2; Table 6) | `outputs/sulfate_coating.json` `sets/"band 8-13 @0.1"/{0.1,0.3,1.0,3.0}/mmin_tg` = 0.113 / 0.135 / 0.171 / 0.200; `outputs/composite_particle.json` `sets/"band 8-13 @0.1"/{0.0,0.25,0.5,0.75,1.0}/mmin_tg_total` = 0.77 / 0.76 / 0.51 / 0.33 / 0.10 (`test_coated_sphere_archives_share_the_bare_silica_endpoint`) | `coat`, `comp` (FULL, 8 min each) | A-CBT, D-OPT-SiO2, D-OPT-H2SO4, D-OPT-MIN | BHCOAT coated spheres |
| Injection-recovery (spike) test: 0.1 Tg injected returns 0.111 Tg median (the null's +0.011 bias), scatter unchanged 0.026 Tg (Table 4) | `outputs/ace_v52/spike_test.json` `0.1/full/{median 0.1114, sigma_emp 0.0265}` | `spike` (FAST, 1 min) | D-ACE143, D-ACEREV, A-CBT | synthetic layer multiplied into the residual transmittance before the fit |
| Trace-gas budget scenarios and SNR trade, App. D | `outputs/o3_removal/*.csv` (step `oe`), `outputs/snr_trade/*.csv` (step `snr`), `outputs/highres/highres_gas_removal_budget.csv` (step `highres`), `outputs/round43_tracegas/*.log` (all HITRAN steps of round 43), `outputs/round53_tracegas/*.log` (re-runs with the exact gain) | `oe`, `snr`, `highres`, `limb` (FULL, HITRAN); `cont`, `cfc` (HITRAN-full); `stT`, `lines` (HITRAN line lists) | D-XSEC, D-TG, D-OPT-SiO2 | the logs are the archived record of every HITRAN-dependent run |
| Round 70 (referee round 5): gas optical depth of the 8.80-um element -ln<T> = 0.41 against <tau> = 1.19; element-observable removal error 5.1e-4 OD (photon 4.1, line 2.3, prior 2.1 e-4); joint window 0.067 / band 0.056 Tg per shell; two-stage on the same floors 0.023 Tg; paper floors as covariance with the gas state free 0.180 Tg; plateau 0.046 Tg, crossover S ~ 2200; unretrieved registration error 0.003 um -> +0.020 Tg, retrieved to 0.35 nm; vertical dz* 23.6 km (Sects. 3, 4.1, App. D) | A-CLOSURE `observable/{y_gas_880 0.4062, mean_tau_gas_880 1.1856}`, `removal_budget_880/0.02/snr2000/{sigma_total 5.115e-4, photon, line, prior_smoothing}`, `joint_vs_two_stage_window/0.02/{joint_window_triplet_shell, two_stage_window_triplet_shell}` (x3), `joint_vs_two_stage_window/paper_floors_joint/window_triplet_shell`, `joint_band/per_eta/0.02/joint_band_shell`, `snr_scan/{plateau_shell_triplet, snr_crossover_sqrt2}`, `response_knowledge/shift_0.003/silica_error_shell_tg`, `response_knowledge/posterior_sigma_shift_um`, `vertical_conversion` (`test_element_observable_closure_archive`) | `closure` (FULL, HITRAN, 45 min) | D-XSEC-FINE, D-LINES, D-ATLAS, A-CBT, A-FLOORW, D-OPT-SiO2, D-OPT-H2SO4 | boxcar response 0.1 um with 0.005-um Gaussian-softened edges; 20-km midlatitude state; S = 2000 per sample; HITRAN code midpoints as source-group priors (O3 code 5 = 5-10 %); independent per-line scatter 2 % |
| Spectroscopic diagnostic with coarse-radius prior 1000 nm, Monte Carlo closure: bias -0.001 to +0.004 Tg, scatter 0.019-0.024 against posterior 0.022 Tg, 67-75 % within 1 sigma, 0.1 Tg detected above 3 sigma in 96 % (49 % above 4.54 sigma), no null draw above 3 sigma (App. D, Table D3, Sect. 9) | A-CLOSURE `monte_carlo/baseline/{0.0,0.05,0.1,0.2}/...` and `monte_carlo/<variant>/{0.0,0.1}/...` | `closure` | as above | 100 draws per mass, 33 per variant (binomial resolution +-5 points) |
| marginal() rank re-evaluation: 108 configurations, none newly finite or infinite, max relative change 6e-12 (App. C) | A-RANK `summary/{n_configurations, newly_finite, newly_infinite, max_rel_diff_new_vs_old, max_rel_diff_new_vs_archive 1.7e-5}` (`test_marginal_rank_archive`) | `rank` (FAST, 3 min) | A-CBT, A-CBP, A-ENG | SVD_RTOL 1e-10, TPERP_RTOL 1e-8 |
| Latitude on the declared 20.47-km level: f = 3.80 in the northern core (3.07 in the southern, `cores_adopted`), 0.23-0.29 at the poles, 0.026 Tg core threshold, 0.42 Tg at 87 S, coverage 63 S-63 N; campaign common-error rho_c 0.18 -> sigma 2.5e-3 Tg; core vertical response: 1-km / 2-km smoothing costs 16 / 37 % (Sect. 6, Table 7) | A-LAT70 `quoted_number_map[*]/{quoted, value, level_km}`, `vertical_response`, `campaign/table_level_reference_floor` (`test_latitude_declared_level_archive`) | `lat70` (FAST) | A-MAP, D-MOD, `outputs/m2_vertical_correlation_floor.json`, A-ACEV52 `fullspectrum.csv` | the model level nearest 20 km is 20.4656 km (0.88 km thick); exact-20-km values are interpolated |
| Radiometric budget: transmission SNR 1.4-2.4e4 at 8.80 um for a VOx microbolometer with sourced D* 1e9 (Table D5) | A-RADIO `chain/8.80/vox_microbolometer/dwell_{0.5,0.17}/result/SNR_T_ratio` (23640, 13650), `sourced_detectors` (`test_radiometric_budget_archive`) | `radio` (FAST) | A-LAND, `mir_detector_etc.py` | see Table D5 row |
| Uniaxial optics (Table 8): dolomite 0.73 -> 1.14 Tg, calcite 0.77 -> 0.78, alumina 0.147 -> 0.153 under the Clausius-Mossotti average; (b)-(c) bracket <= 2.4 %; ray mean overestimates the Rayleigh peak absorption by 3.0 / 4.4 / 3.1; k +-20 % moves alumina to 0.10-0.86 Tg | A-UNIAX `materials/<m>/{ratio_b_over_a, ratio_c_over_b, b/mmin_tg, rayleigh_test_r10nm_band}`, `perturbations/materials/alumina` (`test_materials_uniaxial_archive`) | `uniax` (FULL, 30 min) | A-ENG, A-CBT, D-OPT-MIN, D-OPT-SiO2 | Rayleigh-exact orientation average of the polarizability (Bohren & Huffman 1983, Ch. 5); the far-infrared and composite-particle numbers are a separate re-computation (round 71, in progress in the working repository) |
| PSD tail: truncating the measured distribution above 4 um understates the threshold by 1.5 % (D300o; 11-12 % for D300 / D500); > 10-um particles hold 94-97 % of the removed mass and leave a 1-km shell within 1.2 days; coagulation halving time 231 yr at the threshold density 0.093 cm^-3 (App. A, Sect. 8) | A-TAIL `tail/cases/<case>/{measured_tail,flat_4_10um}/mmin_ratio_to_lognormal`, `settling/diameters`, `coagulation/{K_psd_mean_cm3_s, n_threshold_0p1Tg_cm3, halving_time_uniform_yr}` (`test_psd_tail_coagulation_archive`) | `tail` (FAST, 5 min) | D-DIG, A-ENG, A-CBT, D-OPT-SiO2 | Fuchs kernel, slip-corrected Stokes settling, US-standard 20-km state |
| Null-test diagnostics (Tables 3-4, Sect. 4.3): full-band weighting 8e-3 OD per 2-cm^-1 bin on 8.00-13.16 um, chi2 0.30, robust 0.0265 / SD 0.0221 / formal 0.0234 Tg, median +0.0114; 42 of 143 fail the two-spectra-above-30-km rule; drift +0.0230 +- 0.0026 Tg per decade; n_eff 36 (ICC 0.48); ash log ratio 0.85 +- 0.21 (factor 2.3), chi2 50 for 9 d.o.f. | A-NULLD `rows/full/*`, `sample/{selection, full/trend, full/variance_components}`, `chi2_coverage`, `svd`, `nonlinear_backgrounds`, `ash` (`test_nulltest_diagnostics_archive`) | `nulld` (FULL, 15 min) | D-ACE143, D-ACEREV, A-ACEV52, A-CBT | the same fit code as step `null` (`ace_fullspectrum_retrieval.py` imported) |
| Null-test convention conversion rho = 2.27 at 20.5 km (Table 3) | `outputs/ace_v52/nulltest_convention.json` `rho` 2.2667, `convention/median/{slant_od_per_tg 0.2072, shell_od_per_tg 0.0914}` | `nullc` (FAST) | A-CBT, `outputs/ace_v52/fullspectrum.csv` | per-Tg layer 16 km-30 hPa seen at the occultation's tangent |

## 5. Supplied artifacts

Every figure in the paper is drawn by a script in `reproduce/`; there is
no paper figure that exists only as a file. What `--fast` does **not**
redraw, so that the shipped PNG is the deliverable in that tier:

| Figure | File | Drawn by | Redraw from the archive | Regenerate the archive |
|---|---|---|---|---|
| Fig. 5 | `figures/detectability_2d_mass_contours.png` | `reproduce/detectability_2d_calibrated.py` (step `fig6`, FULL) | `python reproduce/detectability_2d_calibrated.py --plot` (seconds) | `python make_all.py --only fig6` (35 min) |
| Fig. F1 | `figures/resolution_sensitivity_calibrated.png` | `reproduce/resolution_sensitivity_calibrated.py` (step `resol`, FULL) | `... resolution_sensitivity_calibrated.py --plot` | `--only resol` (20 min) |
| Fig. F2 | `figures/design_sensitivity_calibrated.png` | `reproduce/design_sensitivity_calibrated.py` (step `design`, FULL) | `... design_sensitivity_calibrated.py --plot` | `--only design` (20 min) |

The working-repository scripts that originally produced every figure have
the same file names under `scripts/` of the analysis repository
(`plot_slant_od_landscape_paper.py`, `plot_refractive_index_paper.py`,
`plot_spectral_shapes_paper.py`, `plot_ace_atlas_paper.py`,
`ace_mir_aerosol.py`, `detectability_2d_calibrated.py`, `fit_segev_psd.py`,
`reproduce_glossac_tropical_saod.py`, `resolution_sensitivity_calibrated.py`,
`design_sensitivity_calibrated.py`; the floor atlas by
`SideStudies/ace_mir_sulfate/scripts/residual_floor_paper1.py`); the
`reproduce/` versions are their ports onto the `saimon` package and the
`data/` layout, and `reproduce/compare_reference.py` checks that they
regenerate the archived numbers (JSON to 1e-3 relative) and figure files.

Figures under `--fast` whose *drawing* is live but whose *physics input* is
an archived HITRAN product (replay of the gas model, recomputation of
everything else): Fig. 2 (A-LAND) and Fig. 3 (A-SCISAT); see Sect. 6.

## 6. Fast replay versus full recomputation

`make_all.py` has two tiers (`python make_all.py --list` prints every step
with its tier and runtime):

**`--fast`.** Runs the steps not marked heavy, in the dependency order listed by `python make_all.py --list`. It
*recomputes* from the shipped `data/`: the ACE-FTS demonstration (Fig. 4,
the null, injection-recovery, convention, element-sampling, Ruang, epoch and
ash-control steps: `fig5`, `null`, `nullc`, `spike`, `elem`, `ruang`,
`epoch`, `ash`), the reservoir masses, the silica peak and PSD checks, the
GloSSAC figure and epoch check, the Segev fit, the refractive-index and
spectral-shape figures, the onion-peel geometry, the vertical-correlation
bracket, the false-alarm statistics, the measured-ozone latitude ratios, the
observables of 0.1 Tg, the Table B1 predicted column, and the detector
numbers. It *replays* from archives: Fig. 2 (gas curves from A-LAND),
Fig. 3 (gas model from A-SCISAT), Table E1 / Fig. E1 (export from the
verified floor archive D-FLOOR), Tables 3, F1 and 7 (generated from the
archived JSON / maps). It does *not* touch Figs. 5, F1, F2 (Sect. 5).

**`--full` (several hours).** Additionally runs the 24 heavy steps (21 before round 70; `closure`, `uniax` and `nulld` are new), in
dependency order, which recompute every archive in `outputs/` and the floor
archives in `data/ace_floor/` from the shipped raw-side inputs: `cbt`, `cbp`
(thresholds and Fisher inputs from D-GLO, D-OPT-*, D-FLOOR), `roster`,
`floor1`, `floor25`, `floorc` (the residual-floor pipeline from D-ACE143;
each run re-verifies its own score tables and hashes), `design`, `resol`,
`nullr`, `mat`, `fig6`, `fig6o3`, `coat`, `comp`, and the HITRAN steps `oe`,
`floorw`, `snr`, `limb`, `highres` (from D-XSEC) plus `cont`, `cfc`, `stT`,
`lines` (which need the unshipped line lists and will fail without
`fetch/build_hitran_cache.py`). After a full run,
`python reproduce/compare_reference.py --json outputs/reference_comparison.json`
compares 51 JSON/CSV products with `reference_outputs/outputs/`. Its complete
policy is in `COMPARISON.md`; local execution receipts distinguish regenerated
products from checks of shipped archives, and figures are checked for existence.

**What `--full` does not recompute** (shipped as derived products, each
with its regeneration script):

| Derived input | Regenerated by | Needs |
|---|---|---|
| D-XSEC, the HITRAN cross-section grids | `fetch/build_hitran_cache.py` | `hitran-api`, hitran.org (hours); fetches that stall can leave an empty table (delete and rerun) |
| A-LAND, A-SCISAT, A-ALT, A-FARIR, `outputs/{alumina,calcite,dolomite}/` | `reproduce/plot_slant_od_landscape_paper.py --recompute`, `reproduce/analyze_ace_atlas.py --rebuild`, `reproduce/scan_floor_altitude.py`, `reproduce/farir_band_floors_w0p1.py`, `reproduce/material_trace_gas_removal.py`, `reproduce/calcite_trace_gas_removal.py` | D-XSEC or the full HITRAN cache; none of these is a `make_all` step (to confirm whether they should be added as a third tier) |
| D-ACEREV (common-grid matrix, ensemble basis, optics library) | `reproduce/ace_floor/revision_*.py` | D-ACE143, D-OPT-H2SO4 |
| D-GLO | `fetch/reduce_glossac.py` | the 530-MB GloSSAC V2.23 file (NASA Earthdata login) |
| D-ACE143, D-ACE42 | `fetch/reduce_ace_v52.py` | the registered ACE-FTS v5.2 release (Sect. 7) |
| D-ACEO3 | `fetch/reduce_ace_o3_l2.py` | the same release (Level-2 ascii files) |
| D-ATLAS | `fetch/reduce_ace_atlas.py` | the public ACE atlas files |

Not reproducible from this repository at any tier, because the inputs are
not ours to redistribute or not data at all: the SAGE III/ISS Level-2
uncertainties of Table B1 (literature values, Wrana et al. 2021), the
detector heritage of Table D2 (literature), the ACE Level-1-to-residual
step (the ACE team's retrieval; we start from the released residuals), the
GloSSAC gridding (NASA; we start from the released file), and the HITRAN
line-list download itself.

## 7. Data access and redistribution

* **ACE-FTS v5.2 Level-2 residual product.** FRDR, doi:10.20383/103.01245
  (Bernath et al., 2005; Boone et al., 2020). The ACE team distributes it on
  registration (https://ace.scisat.ca). Registration gates *access* to the
  full release; it does not gate the reproducibility of this paper, because
  every ACE-dependent result starts from the extracts shipped here.
* **What is shipped.** `data/ace/v52_subset/`: the residual spectra at all
  tangent heights of the 143 occultations at 20.1-25.0 N, June-August
  2004-2024 (`data/ace_floor/sample.csv`) and of the 42 occultations of the
  release flagged as ash-sulfate mixtures by Lecours et al. (2026)
  (`data/ace/ash_lecours2026/ash_manifest_v52.txt`), 185 occultation
  directories in all, plus the matching rows of `occultationlist.csv` (184
  rows: one ash occultation has no row in the release's list). The files
  are the released residual files rewritten with shortest-round-trip number
  formatting and gzip compression — **bit-identical values** — by
  `fetch/reduce_ace_v52.py` (`tests/test_package.py::test_ace_subset_round_trip`
  checks one file against the release's values). `data/ace/o3_l2_v52/` is a
  column extract of the Level-2 ozone profiles of 192 occultations made the
  same way (`fetch/reduce_ace_o3_l2.py`). The extracts are shipped with the
  ACE team's knowledge (see the Code and data availability statement of the
  paper and `data/PROVENANCE.md`); they are released here under CC BY 4.0 as
  derived data, and the ACE-FTS data policy and citations apply to any reuse.
* **What a reader without registration can recompute.** Everything
  downstream of the shipped extracts: the residual-floor pipeline (steps
  `floor1`, `floor25`, `floorc`, from the raw residual spectra), the
  demonstration of Sect. 4 (Fig. 4, the null, spike, convention,
  element-width and ash-control tests), the measured-ozone latitude ratios,
  and everything that depends on them (every threshold, table and map).
* **What a reader without registration cannot recompute.** The extraction
  itself — selecting the 143 + 42 occultations from the 5460 of the release
  and the 192 ozone profiles from the Level-2 ascii files — and the
  metadata audit that `residual_floor_pipeline.py` runs when the ACE
  `data_issues.csv` is present (that file is never packaged; the pipeline
  skips the audit without it). A registered reader can repeat the extraction
  with `fetch/reduce_ace_v52.py /path/to/ace_v52` and verify that the
  result is byte-identical to the shipped files with `CHECKSUMS.sha256`.
* **ACE Atmospheric Atlas** (`data/ace_atlas/`): public download
  (https://ace.scisat.ca), spectral-window extract.
* **GloSSAC V2.23** (`data/glossac/`): NASA ASDC, free Earthdata login;
  a 7-MB subset of the 530-MB file with the original variable names.
* **HITRAN2020**: line lists are fetched from hitran.org by HAPI and are not
  redistributed; the shipped `xsec_cache/` grids are our computed products.
* **Lecours et al. (2026) tables** (`data/ace/ash_lecours2026/`): Zenodo
  doi:10.5281/zenodo.21479502, file copies with their README.
* **Optical constants, digitizations, the 2-D model field**: see
  `data/PROVENANCE.md` (refractiveindex.info CC0 files, cited papers,
  ARIA, this group's own work).

## 8. Persistent archive

* **Zenodo deposit**: doi:10.5281/zenodo.25682252 (this release, `rc16-round126`); doi:10.5281/zenodo.24723226 holds `rc14-round118`, the release cited by the
  arXiv version of the paper, and doi:10.5281/zenodo.24723225 resolves to the latest version. The deposit
  captures the tagged release of this repository at the tag the paper's Code and data availability statement
  names (`rc16-round126`). The deposit contains the repository tree (code, `data/`,
  `outputs/`, `figures/`, `tables/`, `reference_outputs/`) with this
  manifest and `CHECKSUMS.sha256`.
* **Licences**: code MIT (`LICENSE`, Doron Kushnir, Stardust Solutions
  Ltd.); derived data in `data/` and the figures CC BY 4.0 (`data/LICENSE`),
  with the third-party sources' own terms and citations as listed in
  `data/PROVENANCE.md`.
* **Provenance**: `data/PROVENANCE.md` (per directory: source, reduction,
  regeneration script), `fetch/README.md` (how to obtain the originals),
  `data/ace_floor/*/manifest.json` (hashes of every file of the floor
  archives, verified by `residual_floor_pipeline.py --finish-only` and by
  the exporter), `ace_floor_export.json` (hashes of the archive manifests,
  the exporter and the exported table and figure).
* **Checksums**: `CHECKSUMS.sha256` at the repository root lists the SHA-256
  of the shipped data and reference files, with paths relative to the repository root. The exact inventory is the checksum file itself. Verify
  with

  ```bash
  shasum -a 256 -c CHECKSUMS.sha256          # prints one OK per file
  shasum -a 256 -c CHECKSUMS.sha256 --quiet  # silent when everything matches
  ```

  (`sha256sum -c CHECKSUMS.sha256` on Linux). Regenerate after changing a
  shipped file with `git ls-files -z data reference_outputs | sort -z |
  xargs -0 shasum -a 256 > CHECKSUMS.sha256`. Local-only, git-ignored files
  (`data/trace_gases/hitran_cache/`, `data/ace_floor/w0p25/matrix_*.npz`)
  are not listed because they are not part of the repository.

## 9. Open items marked "to confirm" in this manifest

Collected here so that they can be closed one by one: the HITRAN edition
behind A-LAND (Fig. 2); the optional `w0p1_874` path in `ace_mir_aerosol.py`
(Fig. 4); the source of the photon-noise term in Table 2; the Ruang row of
Table 4 (printed, not archived); the floor range 1.7-9.5e-8 m^-1 of
Table 5; the coagulation row of Table 6 (`agglomerate` set and the Lederer
mass fractions); the observed column of Table B1; the per-sounding peak
gain 3.9 (ratio of archive keys); the 41-versus-42 ash occultations; the
scenario behind each coverage sentence of Sect. 6; the 0.00451 versus
0.00446 GloSSAC anchors; whether the non-step producers of A-ALT, A-FARIR,
A-SCISAT, A-LAND and the material trace-gas floors should become a third
`make_all` tier; the release tag and the Zenodo DOI. Round 70 port: the
shipped closure archive is the working repository's `--ndraw 100` run; the
port was verified in this tree with `--ndraw 5` (every deterministic block
identical, the Monte Carlo statistically consistent), see
`tests/test_package.py` and the port note of referee round 5; the far-infrared
and composite-particle columns under the orientation-averaged optics (round
71) are not yet ported.

## 10. Rounds 71 and 74 (referee round 6; tag `rc6-round74`)

The commits of the round-70 port (`2cdb0f1`, `b846684`, `cb13365`, tag `rc5-round70`) were made on 25-26 October 2026 but not pushed until this round; the public HEAD seen by the referee on 27 October was `c523d6c`. The state tagged `rc6-round74` contains them and the rows below. Every archive listed here reproduces the working repository's to the printed precision; the FULL steps were verified by a short run where noted.

| Archive / object | Script and step | Inputs | Outputs | Tier | Verified |
|---|---|---|---|---|---|
| A-FARIR71 `outputs/materials_farir_uniaxial{,_silica,_calcite,_dolomite,_alumina,_red}.json` (Table 8 far-infrared and red-extension columns, Sect. 7, App. F4; round 71) | `reproduce/materials_farir_uniaxial.py`, step `farir71` | A-CBT, A-ENG, A-FARIR floors (`outputs/{calcite,dolomite,alumina}/*_band_floors_20km.csv`), D-OPT-MIN, D-OPT-SiO2 | per-material and merged archives | FULL (~1 h per material) | archives shipped from the working run; not rerun here |
| A-COMP71 `outputs/composite_particle_uniaxial.json` (Table F2 calcite-core rows; round 71) | `reproduce/sensitivity_composite_particle_uniaxial.py`, step `comp71` | A-CBT, `outputs/composite_particle.json`, D-OPT-MIN (calcite rays), D-OPT-SiO2 | archive | FULL (8 min) | rerun here in round 75: every value within 1e-12 of the shipped archive |
| A-NLREFIT `outputs/ace_nulltest_nonlinear_refit{,_narrow,_narrow_nonneg,_nonneg,_wide,_wide_nonneg}.json`, `_perocc*.csv`, `mie_qext_tables.npz` (Sect. 4.3: null median -0.009 to +0.010 Tg over the background representations, robust scatter 0.015-0.022 Tg, size parameters at a box boundary in 97-100 % of fits; round 71) | `reproduce/ace_nulltest_nonlinear_refit.py`, step `nlrefit` | D-ACE143, A-ACEV52 (`basis_spectra_cal.npz`), A-CBT, D-OPT-H2SO4 | archives | FULL (hours, multiprocess) | archives shipped |
| A-FPC `outputs/closure_flat_prior_check.json` (App. D4, Table D2: the round-70 joint model under a flat aerosol prior; window 0.067 -> 0.092 Tg, hybrid band 0.056 -> 0.060 Tg) | `reproduce/closure_flat_prior_check.py`, step `fpc` | A-CLOSURE machinery (D-XSEC-FINE, D-LINES), A-CBT | archive | FAST (10 s) | rerun here, identical |
| A-UMODEL `outputs/uncertainty_model.json`, `uncertainty_model_audit.npz` (Table 2 all rows; Sect. 3.2-3.3; App. D4: primary model band 0.1164 / window 0.1645 Tg with the triplet, 0.1693 / 0.3297 alone; scenarios; prior scan; response derivatives; App. D9 multi-tangent rows and the coherent-O3 ratio 0.22; the exponential-scan ratios) | `reproduce/uncertainty_model.py`, step `umodel` | A-CLOSURE machinery, A-CBT (`window_floors_m1`, `band01_floors_m1`, `floor_anchor/floor_scale`), `outputs/ace_v52/nulltest_resolution.json` (neighbour correlations 0.609 / 0.140), A-LAND (`slant_od_landscape_curves.npz`, outer-element gas OD) | archive + audit npz (Jacobians, covariances, gain, averaging kernel) | FAST (10 s) | rerun here, identical |
| A-CVAR `outputs/closure_variants.json` (Table D3 lower rows: five fixed databases, out-of-prior x2/x3, Biermann-member truth, line widths x1.1; binomial intervals of the round-70 rows) | `reproduce/closure_variants.py`, step `cvar` (`--ndraw 33 --seed 74`) | A-CLOSURE machinery and archive, A-CBT, D-OPT-H2SO4 (Biermann member) | archive | FULL (15 min) | rerun here in round 75 with the shipped arguments: every value within 2e-9 of the shipped archive (seeded draws) |
| A-GCONV `outputs/grid_convergence.{json,_s0.005.npz,_s0.0025.npz,_s0.00125.npz}` (App. D4: mass error of the 0.005 and 0.0025 grids against 0.00125, +0.0138 and -0.0006 Tg per shell) | `reproduce/grid_convergence.py`, step `gconv`; the 0.00125 grids by `python fetch/build_finegrid_window.py 0.00125` (32 grids, 54 MB, not shipped; ~25 min) and the 0.005 grids by subsampling (done by the script) | D-XSEC-FINE (+ the finer grids), D-LINES | archive; the three driver dumps | FULL, HITRAN | the comparison replays from the shipped dumps; the grids were rebuilt in the working repository |
| A-MSCAT `outputs/materials_scattering.json` (Sect. 7, App. F4: Rayleigh scattering factors true vs effective index, scattering fractions on the reference PSD, perturbation envelopes under convention b: calcite 0.743-0.910, dolomite 0.738-1.139, alumina 0.147-0.361 Tg) | `reproduce/materials_scattering.py`, step `mscat` | A-ENG, A-CBT, D-OPT-MIN, A-UNIAX (silica envelope) | archive | FULL (30 min) | rerun here in round 75: identical to the shipped archive |
| A-MPRIM `outputs/materials_primary.json` (Table 8 'adopted model' column: silica 0.116, calcite 0.402, dolomite 0.768, alumina 0.177 Tg) | `reproduce/materials_primary.py`, step `mprim` | A-UMODEL, A-CLOSURE machinery, A-CBT, D-OPT-MIN, D-OPT-SiO2 | archive | FAST (1 min) | rerun here, identical |
| A-RADOBS `outputs/radiometric_budget_observable.json`, `tables/radiometric_budget.tex` (Table D5 at the element observable: 8.80-um y = 0.406 gas / 0.491 total; SNR_T 2.9e4 / 5.1e4; separated shot, detector, reference and floor terms; calibration tolerances; drift 7.1e-6 per second) | `reproduce/radiometric_budget_observable.py`, step `radobs` (uses the functions of `radiometric_budget.py`) | A-LAND, A-CLOSURE (`observable`), `reproduce/mir_detector_etc.py` | archive, Table D5 | FAST | rerun here, identical |
| A-NULLB `outputs/ace_null_baseline.json` (Sects. 4.3, 5.3: coverage 60/94/99 % about zero, 69/98/100 % about the median; drift 0.0223 +- 0.0025 (OLS) / 0.0027 (year blocks); prospective split 9/54 above 3 sigma; secular ramps absorbed 82 % by a rolling 3-season median) | `reproduce/ace_null_baseline.py`, step `nullb` | A-NULLD (`nulltest_diagnostics_perocc.csv`) | archive | FAST (10 s) | rerun here, identical |
| Tables D2-D3 `tables/element_closure.tex` | `reproduce/element_closure_table.py` (rewritten), step `tabD2` | A-CLOSURE, A-UMODEL, A-FPC, A-CVAR, A-GCONV | `tables/element_closure.tex` | FAST | rerun here |
| Table 2 `tables/error_budget.tex` (TYPED) | from A-UMODEL `models/*`, `correlation`, `audit/prior_width_scan`, A-FPC | — | — | TYPED | values asserted by `test_round74_archives` |
| Table 8 'adopted model' column (TYPED from A-MPRIM) | — | — | — | TYPED | asserted |

Headline numbers of round 74 (Sects. 1, 3.2, 5.3, 9, abstract): sensitivity 0.12 Tg (A-UMODEL `models/B_primary/band_triplet` = 0.1164), window 0.16 Tg (`window_triplet` = 0.1645); decision threshold 0.18 Tg (1.51 x 0.1164); 90 % completeness at 0.23 Tg (1.94 x 0.1164); alumina 0.18, calcite 0.40, dolomite 0.77 Tg (A-MPRIM). The round-70 numbers superseded by them (0.099 / 0.138 Tg; 0.067 / 0.056 Tg) remain in the archives as the diagonal-floor scenario and the spectroscopic model, and are quoted as such.

## 11. Round 75 (completion of referee round 6; tag `rc6-round75`)

The items the round-74 reply listed as not done. One engine (`reproduce/adopted_model_engine.py`) evaluates the adopted measurement model of Table 2 at any tangent height, background amplitude, ozone load and aerosol template (line-resolved gas model at the chord, per-line responses, exact Jacobian of the element observable; at 20 km it reproduces A-UMODEL to 0.1 %; the per-shell template uses the edge-bounded one-shell path over the onion-peel gain, and the sulfate background below 16 km is the full GloSSAC profile, cached in `outputs/adopted_engine_bg_full.npz`). The heavy round-71/74 archives shipped in `rc6-round74` without a public rerun were rerun in this checkout: A-CVAR within 2e-9 (seeded draws), A-MSCAT and A-COMP71 identical, A-GCONV identical after the 0.00125-cm^-1 grids were rebuilt by `fetch/build_finegrid_window.py 0.00125`, A-FARIR71 silica within 3e-15 (the other materials and A-NLREFIT were still running when the tag was made; see the git log for their completion).

| Archive / object | Script and step | Inputs | Outputs | Tier | Verified |
|---|---|---|---|---|---|
| A-ROBUST75 `outputs/adopted_robustness.json`, `_profiles.npz` (Table 6 'adopted model' columns, Table F3 adopted columns, Sect. 5.2: baseline 0.1163 / 0.1643 Tg; third mode x1.51, second member x1.12, width 1.8 +70 %, r_med 600 nm +55 %, coating +24/+68 %, discrepancy term x2 +66 %; altitude 0.074 (16 km) to 0.201 Tg (24 km), 0.167/0.152 with the measured bins; the scenario column reproduces Table 6 of rounds 53-67 to rounding) | `reproduce/adopted_robustness.py`, step `robust` | engine, A-CBT, A-UMODEL, D-OPT-SiO2 (Kitamura-Popova, Franta), D-OPT-H2SO4 (LM65T223, LM72T213, B70T215), `reproduce/sensitivity_sulfate_coating.py` (coated-sphere optics) | archive, Mie-profile cache, `tables/robust_summary.tex`, `tables/altitude_scan.tex` | FULL (4 min; 3 min of Mie builds, cached) | rerun here |
| A-LAT75 `outputs/adopted_latitude.json`, `outputs/detectability_2d_calibrated/map_pm41_adopted.npz` (Sect. 6, Table 7, Fig. 5: 20.47-km level 0.115 Tg, cores 0.030, coverage 61S-61N, best-height worst 0.101 / 0.207 Tg (measured bins), gains 1.89 / 1.56; measured ozone -0.6 / -4 % at 20 km) | `reproduce/adopted_latitude.py`, step `lat75` | engine, A-2D (`map_pm41.npz`: f2d, q_obsc), GloSSAC quiet medians (D-GLOSSAC), `outputs/o3_slant_latitude_measured.json`, A-FLOOR atlas (altitude bins), `saimon.sai_2d` orbits | archive, map, `tables/latitude_scenarios.tex`, `figures/detectability_2d_mass_contours_adopted.png` | FULL (10 min) | rerun here |
| A-MTAN75 `outputs/multitangent_retrieval.json` (App. D9: shells 14-40 km, 199 parameters, 2600 rows; 20-km shell 0.056 Tg with per-shell sulfate amplitudes, 0.070 / 0.090 Tg with 0.5 / 1-km fields of view, 0.062 Tg per 1-km shell, 0.029 Tg with the sulfate profile prescribed; floor common 0.050, discrepancy correlated over 1 / 2 km 0.045 / 0.037 Tg) | `reproduce/multitangent_retrieval.py`, step `mtan` | engine | archive | FULL (5 min) | rerun here |
| A-FARAD75 `outputs/farir_adopted.json`, `_bg.npz` (Table 8 last column: band + far-IR under the adopted model 0.037 / 0.025 / 0.030 / 0.074 Tg at the calculated floors, x3 and x10 in brackets; far-IR only reproduces A-FARIR71 to 1e-6) | `reproduce/farir_adopted.py`, step `farad` | engine, A-FARIR floors (`farir_band_floors_w0p1.json`), `reproduce/materials_calibrated_thresholds.py` (far-IR element sets, backgrounds), D-OPT-MIN | archive, far-IR background cache | FULL (1 h of far-IR backgrounds, cached) | rerun here |
| A-DDA75 `outputs/dda_uniaxial.json`, `dda_uniaxial_convergence.json` (App. F4: discrete-dipole solution for the uniaxial spheres, 7 elements around each band peak, 9 radii, anchored to the exact Rayleigh average at 20 nm; the two scalar prescriptions tested against it) | `reproduce/dda_uniaxial.py`, step `dda` | D-OPT-MIN ray tables, `saimon.mie`, engine (threshold re-evaluation) | archives | FULL (30 min, 4 processes) | rerun here |
| Tables D2-D3 `tables/element_closure.tex` (four floats since round 75; state count 46 parameters, 15 source groups) | `reproduce/element_closure_table.py`, step `tabD2` | A-CLOSURE, A-UMODEL, A-FPC, A-CVAR, A-GCONV | table | FAST | rerun here |

Headline numbers are unchanged (0.12 / 0.16 Tg at 20 km); the multi-tangent inverse shows the single-tangent shell-equivalent convention to be conservative by a factor of about two for a point field of view.

## 12. Round 76 (referee round 7; tag `rc7-round76`)

| Archive / object | Script and step | Inputs | Outputs | Tier | Verified |
|---|---|---|---|---|---|
| A-CLOSE76 `outputs/closure_final.json` (Tables D4-D5: synthetic-truth closure of the FINAL estimator, 47 rows + triplet, adopted covariance, flat aerosol prior; window estimator; spectroscopic-only diagnostic; misspecification rows and fixed databases on the final estimator; seed 76) | `reproduce/closure_final.py`, step `close76` | engine (A-ROBUST75 machinery), A-CLOSURE forward model, `reproduce/closure_variants.py` helpers (alternative member, line widths) | archive | FULL (40 min) | rerun here |
| A-GASB76 `outputs/gas_budget_conditioning.json` (Table D2: the 8.80-um gas budget by its conditioning, known-aerosol diagnostic 5.12e-4 OD, joint with the coarse-radius prior 4.64e-3, through the final gain 3.10e-3 OD; the silica posterior decomposition band 0.0388 = 0.0349 (+) 0.0169, window 0.0548 = 0.0441 (+) 0.0325 Tg per shell) | `reproduce/gas_budget_conditioning.py`, step `gasb76` | engine, A-CLOSURE `removal_budget` | archive | FAST (10 s) | rerun here |
| A-TREND76 `outputs/ace_null_trend.json` (Sects. 4.3, 5.3: the frozen pre-deployment trend rule, its forecast covariance from a year-block bootstrap, ramps and steps through the rule, training 2004-2015 and 2004-2009) | `reproduce/ace_null_trend.py`, step `trend76` | A-NULLD (`nulltest_diagnostics_perocc.csv`) | archive | FAST (10 s) | rerun here |
| A-MTAN75 (revised) `outputs/multitangent_retrieval.json` (App. D9: radiance-averaged field of view, y_F = -ln sum w_h exp(-y_h) with radiance-weighted Jacobians; sub-ray spacing 0.25 km checked against 0.125 km: 0.5-km field 0.070 -> 0.074 Tg, 1 km 0.090 Tg) | `reproduce/multitangent_retrieval.py`, step `mtan` | engine | archive | FULL (6 min) | rerun here |
| Table 8 `tables/latitude_scenarios.tex` (contiguous passing intervals of 2-degree grid centres, bin and area-weighted fractions) | `reproduce/adopted_latitude.py --table` (reads the archived maps) | A-LAT75 maps | table | FAST | rerun here |
| Tables D2, D4, D5 `tables/element_closure.tex` | `reproduce/element_closure_table.py` (rewritten) | A-CLOSURE, A-UMODEL, A-FPC, A-GCONV, A-GASB76, A-CLOSE76 | table | FAST | rerun here |
| `reproduce/compare_reference.py` | extended to the round-71/74/75 archives; absolute tolerance 1e-8 for numerical zeros; wall-clock fields skipped | — | — | — | historical comparison status; superseded by the RC9 reconciliation and explicit policy in COMPARISON.md |

The headline numbers are unchanged. The round-70 closure ensembles with the coarse-radius prior of 1000 nm remain in `outputs/element_observable_closure.json` and `closure_variants.json` as a diagnostic; the tables now show the closure of the final estimator.

## 13. RC8 corrections, candidate rc8-round78

The seasonal mean retains shared forecast covariance. Gas prediction, input line
covariance and removal residual are separate predictands. The 1596-draw closure
audit retains every draw and both initial/refined uncertainties and flags;
1547 draws are refitted under the full-state objective check and all pass.
The maximum row changes in mean bias and SD are 0.000524 and 0.000363 Tg
after the broader refinement; 2-sigma coverage is unchanged in every row.
`closure_stability_summary.py` also compares replacing only the 72 initial
stopping-rule failures, without dropping any draw. The original closure archive
now retains per-draw posterior standard deviations, flags and iteration counts.

A separate fresh snapshot completed all 44 fast steps. The final candidate
regression checks include explicit shared-forecast covariance, producer/consumer
order, schema consistency, prediction-variance closure and per-draw coverage.
The version-7 tag remains immutable. This candidate is prepared locally and has
not been published or deposited on Zenodo.

## 14. RC9 comparison and reference reconciliation

The standard comparison now covers the seasonal, gas, final-closure, per-draw
stability and JSON/CSV stability-summary products. `COMPARISON.md` specifies the
numerical policy, exact flags/counts, explicit optimizer/bit-identity diagnostics,
and independent all-draw convergence, objective and coverage checks. Missing
outputs, structural changes and scientific failures cause a nonzero exit.

The quick latitude-persistence diagnostic uses stable chronological sorting with
input CSV row order retained at tied times. Its reference is refreshed from this
rule, without excluding persistence fields. Three stale alumina archive-comparison
fields are reconciled with the current scalar-optics archive; no new far-infrared
forward calculation is claimed. `reference_reconciliation_rc9.json` records the
changed fields and input hashes.

A `make_all.py` run writes an untracked local receipt. The comparator labels an
output regenerated only when its current hash matches a successful step's record;
otherwise the result is explicitly an archive-consistency check. Full closure,
latitude forward grids and far-infrared calculations are not rerun merely by
running the comparator or the fast workflow.

RC9 validation used a separate snapshot from the tracked RC8 candidate plus the
RC9 changes, without untracked working-checkout caches. All 44 fast steps passed
(702 seconds summed step time), all 65 tests passed, and all 3987 checksums
passed. The extended comparison passed all 51 products, of which 22 had
matching regeneration receipts and 29 were archive-consistency checks.
The full optimization ensemble and far-infrared forward models were not rerun
in this validation. One existing all-NaN-slice test warning remains.

## 15. RC10: the restructured manuscript (rounds 81-97)

Ported from the working repository: the round-81 to round-93 changes of
`adopted_latitude.py` (band-only table and figure, `--figure`),
`uncertainty_model.py` (signal-to-noise scan of the band with the triplet),
`ace_mir_aerosol.py` (panel d without the retired mean-optical-depth budget),
`ace_floor/residual_floor_paper1.py` (0.25-um column removed), and the
29 October label/notation changes of eight producers that followed RC9. New
producers: `plot_ace_atlas_figure.py` (the atlas figure in its round-72 layout,
which RC6-RC9 had not shipped; it needs five H2O node grids and one CO2 grid now
in D-XSEC), `restored_results_adopted.py`, `outer_elements_gas.py`,
`inj103_adopted.py` and `silica_layer_normalization.py`.
`element_closure_table.py` now writes the band rows the manuscript quotes.

Reference values for the five new archives are those of the working
repository that produced the manuscript. They reproduce here to better than
1e-5 relative, except two configurations in which the silica amplitude is
unidentifiable (thresholds of order 1e5-1e6 Tg), which differ by 2-7 % with the
BLAS library. `compare_reference.py` labels those two fields as diagnostics,
and the manuscript reports them only as unidentifiable.


RC10 validation used a fresh clone of the committed candidate, without
untracked working-checkout caches. All 3999 checksums passed, all 49 fast steps
passed, all 75 tests passed, and the comparison passed all 56 products (27 with
matching regeneration receipts, 29 archive-consistency checks). Every
manuscript table and figure that the fast workflow writes regenerated
byte-identical to the committed file. The full optimization ensembles, maps
and far-infrared forward models were not rerun in this validation.

## 16. Round 131 (referee report 17; candidate `rc19-round131`)

Each check is one script that reads shipped archives unless noted and writes a JSON of the same name. Run as
`python reproduce/<script>`. None is a `make_all.py` step, and none changes an adopted number.

| Referee comment | Script | Output | What it gives | Needs | Time |
|---|---|---|---|---|---|
| 1 (ash control, App. J, Sect. 4.3, Table J1) | `referee17_ash_enlarged_rows.py` | `outputs/ace_v52/referee17_ash_enlarged_rows.{csv,json}` | per-spectrum rows of the ash control (56 ash, 101 null) for the nominal background and three second-mode backgrounds; counts with the fit that defines each; occultation-clustered 95 % intervals of the co-fitted silica and of its offset to the matched null (+0.548 Tg-equivalent nominal; offset -0.118, interval -0.158 to -0.080, with the 250-nm second mode) | local ACE-FTS extracts (`fetch/README.md`) | 8 s |
| 2 (discrepancy correlation, App. F, App. K, Table F6) | `referee17_covariance_stress.py` | `outputs/referee17_covariance_stress.json` | sample correlations of the 143 held-year error vectors over the 47 elements; fixed-gain stress test (discrepancy 0.02483 to 0.03536 Tg, three sigma 0.12940 Tg against the adopted 0.10507 Tg); whole-year resampling; reoptimized and regularized gains (reply only) | shipped | 20 s |
| 3 (closure, alternate acid member, Table F5) | `referee17_closure_alt_member.py` | `outputs/referee17_closure_alt_member.json` | replay of the two alternate-member closure cases with the member on all 47 elements (median bias +0.00018 Tg at zero mass, +0.00332 Tg at 0.1 Tg) | HITRAN line lists (`fetch/fetch_hitran_lines.py`) | 4 min |
| 4 (background selection, gray term, App. I) | `referee17_background_objective.py` | `outputs/ace_v52/referee17_background_objective.json` | per-occultation and composite objectives of the mode selection; resampling interval of the high-minus-deep gray contrast; effective radius and mass per unit 525-nm extinction of the candidate modes | shipped | 16 s |
| 5 (other materials, Table 4, Table L1, App. L) | `referee17_materials_peaks.py` | `outputs/referee17_materials_peaks.json` | sampled maxima of the extinction per Tg and their ratios to silica; discrepancy scale at the maxima. The peak columns of the manuscript come from this script, not from the fixed elements of `PEAK_UM` in `materials_uniaxial.py` | shipped | 1 s |
| 6 (decision rule, campaign gain, App. K, Sect. 6) | `referee17_false_alarm_arithmetic.py` | `outputs/referee17_false_alarm_arithmetic.json` | threshold for one expected false alarm in 361,350 searches (4.543 sigma, 0.159 Tg) and crossing probabilities; closure recount; null-series median, drift and lag-one correlation; campaign gain under repetition of the event pattern; multi-tangent values | shipped | 2 s |
| 7 (ozone mask, gas shares, App. E) | `referee17_tracegas_checks.py` | `outputs/referee17_tracegas_checks.json` | atlas transmissions of the elements at 9.2 to 10.1 um; per-gas mean optical depths and shares of the 8.80-um element; N2O residuals | shipped atlas extract, HITRAN line lists | 1 min |
| T1, T2 (triplet errors, App. C) | `referee17_triplet_sigma.py` | `outputs/referee17_triplet_sigma.json` | square roots of the triplet covariance diagonal | shipped | 1 min |
| T4 (channel scan, App. M altitude ratios) | `referee17_t4_checks.py` | `outputs/referee17_t4_checks.json` | channel-count scan below 1 Tg; altitude ratios to the 20-km value | shipped | 1 s |
| T7 (null statistics, App. J) | `referee17_null_effective_count.py` | `outputs/ace_v52/referee17_null_effective_count.json` | three normalizations of the largest null excursion; effective count for the equally weighted mean (22.4; `nulltest_diagnostics.json` keeps 26.7 from the mean season size) | shipped | 1 s |

Other changes of the round. `outputs/closure_final.json` and its reference copy: the strings `estimator/covariance` and
`estimator/prior` now name the adopted correlation length (0.1896 um) and the six aerosol parameters; no number changed.
`reproduce/ace_mir_aerosol.py`: larger lettering in Fig. 3. `requirements-lock.txt`: the versions of an environment in
which the tests pass. Rows of Sect. 4 written before round 127 that quote ash-control and null-diagnostic values
(53/56, 1/101, 54/56, -0.012 +- 0.100, n_eff 36) are superseded by the current archives
(`outputs/ace_v52/ash_positive_control.json`, `nulltest_diagnostics.json`) and by the scripts above.

## 17. Round 135 (referee report 18; candidate `rc20-round135`)

| Referee comment | Script | Output | What it gives | Needs | Time |
|---|---|---|---|---|---|
| 1 (individual silica readings of the ash control, App. J, Sect. 4.3, Table J1, Conclusions) | `referee17_ash_enlarged_rows.py` (rerun) | `outputs/ace_v52/referee17_ash_enlarged_rows.{csv,json}` | 250-nm family: 8 of 56 joint silica estimates positive, 3 above three formal errors (ss38092 12.3 km, ss43527 10.1 km, ss65180 14.5 km), 2 after inflation by the joint reduced chi-square; silica-only 3 positive, none above three. 150-nm family: 6 positive, 2 above three | D-ACE42, D-ACE143 (local extract) | 3 min |
| 2 (discriminator at the altitudes of the ash sample) | `referee18_ash_low_tangent.py` | `outputs/ace_v52/referee18_ash_low_tangent.{csv,json}` | the fixed 20.5/33-km templates and the 250-nm second mode on the 35 tropical occultations that are not in the ash list, have a spectrum at 9-14.5 km and pass the null selection: ash above three formal errors in 28 at the lower tangent (25 after inflation, 16 also preferring ash) and in none near 20.5 km; median reduced chi-square 3.35 and 0.27; 13 of 25 with at least 167 retained bins. Unlabelled spectra; not a false-positive rate | D-ACE143 (local extract) | 1 min |
| 3 (ash archive against its producer) | `ace_ash_positive_control.py` (step `ash`, changed) | `outputs/ace_v52/ash_positive_control.{csv,json}`, `reference_outputs/outputs/ash_positive_control.json` | see below | D-ACE42, D-ACE143 | 5 min |
| T3 (source-group error and the silica amplitude, App. F) | `referee18_group_leakage.py` | `outputs/referee18_group_leakage.json` | silica response to a one-prior-standard-deviation error of each of the 15 source groups through the joint gain: largest +0.00155 Tg (N2O, source reference 10, 3.5 % prior), 0.0030 Tg in quadrature, part of the 0.0167-Tg prior contribution | D-LINES (local HITRAN lists) | 1 min |

**The ash archive (comment 3).** At `rc19-round131` the shipped `ash_positive_control.json` did not come from the shipped
producer: a rerun moved ten fields of the two second-mode families (for example the joint silica robust spread of the
150-nm family, 0.1240 shipped against 0.1111 rerun). How the shipped summary came to differ is not established; the
per-spectrum file `referee17_ash_enlarged_rows.csv` matched its producer. The rerun itself was fragile. The fits inverted the
normal matrix, whose condition number is 2e13 to 2e14 for the nine-parameter joint fit, so rounding moved bins across
the 4-sigma clip. The producer now solves by singular value decomposition of the whitened unit-column design matrix
(condition number up to 1.45e7, rank tolerance 1e-10, no singular value dropped; recorded under `solver` in the JSON).
Both archives and the reference copy were regenerated with it. The nominal-background rows are unchanged to the last
digit. In the 250-nm family every value quoted in the manuscript is unchanged at the quoted precision (silica with ash
-0.143, offset -0.119, interval -0.158 to -0.079; counts 53/56, 0/101, 53/56). In the 150-nm family the joint silica
median moves from -0.180 to -0.183 and the offset from -0.160 to -0.163 (interval -0.208 to -0.124). A new test,
`test_ash_solver_and_retained_mask`, checks the recorded tolerance and, when the local extract is present, refits the
56 spectra of both families and compares the number of retained bins with the archived rows.

A comparison of the clean tag (`compare_reference.py` on the shipped files) and a comparison after regenerating the
ACE products from the local extract are different checks. Both now pass for all 60 products on the machine of the
release (Python 3.14.6, the versions of `requirements-lock.txt`).

`manuscript_tables/ace_control_diagnostics.tex` and `element_closure.tex` follow the manuscript (Table J1 row of the
ash control; the correlation length of Table F2 in one math expression).

## 18. Round 136 (null-test solver; candidate `rc21-round136`)

`reproduce/ace_fullspectrum_retrieval.py` gains `svd_solve` (singular value decomposition of the whitened,
unit-column design matrix; singular values below 1e-10 of the largest are dropped, which happens in no fit of the
paper) and `_solve` calls it in place of `np.linalg.inv` of the normal matrix. `reproduce/ace_ruang_bandshape.py`
calls the same function. The steps `null`, `nulllat`, `spike`, `ruang`, `nullr`, `nulld` and `ash` were rerun.

| Archive | Largest relative change of any entry |
|---|---|
| `outputs/ace_v52/fullspectrum_stats.json` | 2e-9 |
| `outputs/ace_v52/fullspectrum.csv` | 2e-7 |
| `outputs/ace_v52/nulltest_latitude.json` | 2e-9 |
| `outputs/ace_v52/nulltest_latitude_fits.csv` | 2e-6 (on an entry of 7e-6) |
| `outputs/ace_v52/nulltest_resolution.json` | 4e-8 |
| `outputs/ace_v52/spike_test.json` | 7e-10 |
| `outputs/ace_v52/nulltest_diagnostics.json` | 1.4e-6, apart from the entries below |
| `outputs/ace_v52/ash_positive_control.{csv,json}` | none (own solver since round 135) |

The entries `svd/*/trunc/*/{max,median}_abs_dM_over_sM` of the diagnostics compare the fit with a decomposition
of the same matrix. They fell from 2e-9 to 5e-15, since the fit is now that decomposition.

The step `nulld` reads cached bases `outputs/ace_v52/basis_diag_<case>.npz`, which are not shipped and are not
rebuilt when the background model changes. Delete them before rerunning the step after such a change. A rerun on
caches older than round 127 gave different values for three cases of `nonlinear_backgrounds`.

Tests: `test_null_solver_is_svd` in `tests/test_package.py`.

## 19. Round 138 (referee report 19; candidate `rc22-round138`)

| Comment | Change | Archive |
|---|---|---|
| 1 (solver) | `ace_fullspectrum_retrieval._solve`: masks compared bin by bin; a fourth fit without clipping when the third pass changed the mask | `outputs/ace_v52/nulltest_latitude.{json,_fits.csv}` regenerated; reference and checksum updated |
| 1 (test) | `test_null_solver_solution_matches_returned_mask`: a 40-point case on which the earlier loop returns 4.894 for rows of mean 4.793, and 200 random cases, each compared with a fresh fit on the returned rows | `tests/test_package.py` |
| 3 (bins) | `fit_family` records the retained bins as `mask_id` (first 48 bits of the SHA-1 of the packed mask); `test_ash_solver_and_retained_mask` compares count and bins | `outputs/ace_v52/{ash_positive_control,referee17_ash_enlarged_rows,referee18_ash_low_tangent}.csv` (new column only) |

Steps rerun: `null`, `nulllat`, `spike`, `ruang`, `nullr`, `nulld`, `ash`, and the two `referee1[78]_ash_*` scripts.
Changed: the latitude archive only. Fourteen of the 700 rows differ by more than 1e-9 Tg, 13 Antarctic and one tropical
(the referee counts 13 with the final refit alone; the difference of one is not traced). The summaries of the 19-20 km Antarctic bin move (median 0.0456 to 0.0450 Tg, robust
scatter 0.0330 to 0.0326 Tg, physical-height convention); no other summary moves. The 101-occultation null sample
(`fullspectrum*`, `nulltest_diagnostics*`, `spike_test`, `nulltest_resolution`) is identical: eight of its fits
drop one bin each, and none reaches a third pass that changes the mask.

The clipping loop of the ash control keeps its count-based stopping rule. Its mask is only used to refit every
model without clipping, so its solutions always matched their bins. Comparing its masks bin by bin as well would
change the retained bins of some flagged spectra and with them the archived control (for example the joint
silica median of the 250-nm family from -0.1428 to -0.1436 Tg); this was tried and not adopted.

## 20. Solution density of the mass diagnostic (1 Jan 2027; no candidate tag)

`reproduce/calibrate_background_fine_gray.py` computed the mass per unit 525-nm optical depth of every sulfate
member with one rounded solution density, 1650 kg m^-3. It now takes the density of the forward model at the
member's weight per cent and temperature (`saimon.sulfate_background.sulfate_solution_density_kg_m3`; 1621 kg m^-3
for 65 wt%, 223 K and 1718 kg m^-3 for 72 wt%, 213 K). The optics cache records the convention and is rebuilt once.
The script also rebuilds `data/ace_floor/ensemble_geometry.csv` only when the extract holds the imager files, since a
rebuild without them blanked the imager column of the stored file.

Steps rerun: `calbg` and `referee17_background_objective.py`.
Changed: the mass fields only. The adopted mode (60 nm, 1.8) has 0.290 g m^-2 per unit 525-nm optical depth
(0.2955 before), and the manuscript's Appendix I quotes 0.29 (0.30 before). Mass ratios between modes of one member,
the fits, the gray term, the adopted background, every threshold and `figures/ace_gray_term.png` are unchanged (other
archived values move by less than 2e-13 relative).

Text-only changes of 1 January 2027, with no value changed: the caption of the residual-floor table names the
survey's target elements and the band peaks of dolomite and alumina (11.2 and 12.6 um), and the 20 % gray case of
the robustness table is labelled "level of the ACE-FTS undisturbed-epoch composite" (was "cloud-affected sounding"),
in the producers, in `tables/robust_summary.tex` and in `manuscript_tables/`. `manuscript_tables/` was synchronized
with the manuscript (five files; three of them differ by white space only). `reference_outputs/` is unchanged.
