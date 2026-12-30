# stardust-sai-monitor

Code, derived data and reproduction scripts for

> Kushnir, D. et al. (2026), *Design of a dedicated solar-occultation
> satellite for monitoring stratospheric solid aerosol injection*, Atmos. Meas.
> Tech. (in review).

Every figure, table and quoted number in the paper regenerates from this
repository. The third-party datasets the analysis rests on (GloSSAC, the ACE
atlas, HITRAN) are shipped only as the small derived extracts the paper
actually uses, each documented in `data/PROVENANCE.md`, and the scripts in
`fetch/` rebuild those extracts from the originals for anyone who wants the
full chain.

**ACE-FTS data are not redistributed.** The ACE-FTS v5.2 Level-2 release
(residual spectra and ozone profiles; FRDR, doi:10.20383/103.01245) must be
obtained from the ACE team with a registered account
(https://databace.scisat.ca), as the ACE data-user instructions ask. The
repository ships the occultation lists, the scripts that rebuild the extracts
from the release (`fetch/README.md`), and the derived products of our analysis
(`data/ace_floor/`, `data/ace/revision20260909/`, `outputs/ace_v52/`). The
steps that read the release files (marked ACE in `python make_all.py --list`)
are skipped when the extracts are absent, and their archived results are
used. Earlier tags of this repository included the extracts; they were
removed in December 2026.

**HITRAN line lists are not redistributed either.** The adopted-model engine
and the closure steps read the HITRAN2020 lines of four gases between 1042 and
1319 cm⁻¹. `python fetch/fetch_hitran_lines.py` downloads them in about a
minute and checks them against the hashes of the lists the paper used. Without
them these steps (marked LINE) are skipped and their archived results are
used. The cross-section grids computed from HITRAN are shipped.

Third-party files keep the terms of their sources (`data/THIRD_PARTY.md`).

## Install

```bash
git clone https://github.com/DoronKushnir/stardust-sai-monitor.git
cd stardust-sai-monitor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # ~1 min: package + shipped data sanity checks
```

`requirements-lock.txt` pins the versions of an environment in which the test
suite passes (CPython 3.14). Use it if an unpinned install tries to build
netCDF4 from source.

Python >= 3.10, pure Python (numpy, scipy, matplotlib, netCDF4, pyyaml);
`hitran-api` is needed only for the full raw-data chain (`fetch/README.md`).
The repository is about 180 MB, almost all of it the derived data in
`data/` (`data/PROVENANCE.md`). Run everything from the repository root.

## Reproduce the paper

```bash
python make_all.py --fast      # all figures and tables from the shipped archives, ~15 min
python make_all.py --full      # recompute every archived result first (several hours)
python make_all.py --list      # the steps, what each produces, and its runtime
python make_all.py --only fig4 fig5
```

`--fast` redraws every figure and table from the archived intermediate
results in `outputs/` (the state they had when the paper was compiled) and
recomputes the fast analyses. `--full` reruns the heavy analyses in
dependency order: the detection thresholds and Fisher inputs (Sects. 2–3),
the ACE-FTS residual-floor pipeline (Appendix E), the sensitivity and
two-dimensional studies (Sect. 6, Appendix F), and the trace-gas budget
(Appendix D). The results land in `outputs/`, `figures/` and `tables/`;
`reference_outputs/` holds the versions used in the paper for comparison
(`python reproduce/compare_reference.py --json outputs/reference_comparison.json`).
The comparison covers 60 JSON/CSV products, including the seasonal/gas budgets
and all closure-stability products. It checks retained draws, convergence and
coverage independently of reference equality. `COMPARISON.md` states the numeric
tolerances and explicit diagnostic exclusions. Local hash-backed execution receipts
separate regenerated results from comparisons of shipped archives.
`MANIFEST.md` maps every figure, table and quoted number of the paper to its
`make_all` step, inputs, outputs and tier (fast replay versus full
recomputation), and `CHECKSUMS.sha256` lists the SHA-256 of every shipped file
under `data/` and `reference_outputs/` (`shasum -a 256 -c CHECKSUMS.sha256`).

## Layout

```
saimon/            the forward model and analysis package
  config.py        data/output locations (SAIMON_ROOT override)
  atmosphere.py, geometry.py             US-standard atmosphere, slant paths
  mie.py, psd.py, aerosol_mie.py         Mie extinction over lognormal PSDs
  materials.py, refractive_index.py      optical constants (silica, calcite, dolomite, alumina, H2SO4)
  sulfate_background.py, backgrounds.py  calibrated two-component sulfate background
  sai.py, sai_2d.py                      injected solid-aerosol layers (1-D and zonal 2-D)
  trace_gases.py, o3_removal.py          HITRAN cross sections, optimal-estimation gas co-retrieval
  glossac.py, glossac_profiles.py        GloSSAC access
reproduce/         one script per figure/table/number of the paper (see make_all.py --list)
  ace_floor/       the ACE-FTS residual-floor pipeline (Appendix E), self-verifying archive
data/              shipped derived data (CC BY 4.0), see data/PROVENANCE.md
outputs/           archived intermediate results (regenerated by --full)
figures/, tables/  the paper's figures and tables (regenerated by --fast)
reference_outputs/ the versions used in the paper
manuscript_tables/ the tables exactly as the manuscript inputs them
fetch/             obtaining and reducing the original datasets (full chain)
tests/             pytest suite
examples/          small worked examples (slant optical depths, thresholds for a custom PSD)
guide/             the guide: model, assumptions, data, and how the results map to the paper
```

## What the numbers depend on

The primary result is the 45-parameter joint gas/aerosol retrieval with 47
mid-infrared elements and the visible/NIR triplet. Its covariance includes
radiometric noise, input line covariance and an empirical discrepancy term
with spectral correlation; the six aerosol parameters (silica, the sulfate
and gray amplitudes, the radius and width of the sulfate mode and a gray
offset of the visible/NIR channels) have effectively flat priors. The
conditional three-sigma sensitivities at 20 km are **0.105 Tg per 0.5-km
shell for the band** and **0.108 Tg for the fifteen 7.8-9.3 µm elements**
(0.130 and 0.176 Tg without the triplet). The declared PSD, atmosphere and
covariance are part of these predictions; they are not demonstrated flight
performance.

Since round 127 the calibrated background is one sulfate mode at the GloSSAC
525-nm extinction and a gray term (5 % of that extinction in the undisturbed
epoch). The former coarse sulfate mode (1.5 µm, 18 % of the 525-nm
extinction) was not sulfate. The change of the band sensitivity from 0.116 to
0.105 Tg comes from the correlation length of the discrepancy term, which is
refitted to the null residuals of the new background (0.19 µm, 0.14 µm
before); with the earlier length the band value is 0.116 Tg (row
`J_disc_gauss_rc16` of `outputs/uncertainty_model.json`).
`SAIMON_BACKGROUND=two_sulfate_modes` evaluates the earlier background in
`reproduce/calibrated_background_thresholds.py` for comparison.

`outputs/uncertainty_model.json`, `outputs/gas_budget_conditioning.json`
and `outputs/closure_final.json` contain the primary sensitivity, posterior
decomposition and closure ensemble. `outputs/closure_stability.json` adds
the full-state convergence audit and per-draw uncertainties. The diagonal-floor
comparison gives 0.098/0.102 Tg and uses independent errors per element; it
must not be confused with the adopted joint model. See the current-model map
at the beginning of `MANIFEST.md` for commands and outputs.

The seasonal trend test retains the shared intercept/slope forecast covariance.
Its retrospective 4.54 crossings are comparison statistics, not calibrated
seasonal false-alarm rates or detection probabilities.

## Revision history

All masses in this list are on the corrected reference-layer normalization of
round 115. The values reported at the time of each earlier round were higher
by the factor 1/0.9805 and are restated here from their rounded values.

* **Rounds 53–54 (referee report RC1, September 2026).** Edge-grid exact
  onion-peel gain (was the centre-grid two-term 1.24); the design budget as
  the floor anchor everywhere (was the measured ACE floor); the element grid
  centred on 8.80 µm (new floor archive `data/ace_floor/w0p1_c880/`);
  enlarged-background-family rows, an injection-recovery (spike) test, the
  trials-factor/false-alarm analysis, the slant-ozone latitude check and the
  coherent-vs-independent conversion of the floor added. Thresholds moved from
  0.079/0.113 to 0.100/0.138 Tg; `reference_outputs/` holds the new versions
  (the round-51 versions are retrievable from the annotated tag `round51`,
  commit 6f66a83; this state is tagged `round53-54`, commit e94c047). The
  repository history is complete, not squashed; an archived release (Zenodo)
  captures one tagged state, so use the tags rather than the history when
  working from an archive.
* **Round 56 (referee report RC2, September 2026).** The latitude dependence
  of the trace-gas floor now rests on measured ozone: the ACE-FTS v5.2
  Level-2 O3 retrievals of the paper's own occultations (new extract
  `data/ace/o3_l2_v52/`, step `o3meas`) give slant τ_O3 ratios to the budget
  profile of 0.92 / 0.94 / 0.50 above a 20-km tangent at 20–25°N, 35–55°N
  (summer) and in the Antarctic vortex, and the 2-D map re-run with the
  latitude- and altitude-dependent floor (step `fig6o3`, results
  `outputs/detectability_2d_calibrated/results_o3lat.json`) widens the 0.1-Tg
  coverage of the 20-km bin from 69°S–73°N to 77°S–85°N while leaving the
  plume-core threshold at 0.025 Tg. The AFGL cross-check (`o3lat`) stays.
  This state is tagged `rc2-round56`.
* **Round 70 (referee report 5, October 2026).** The trace-gas budget,
  the Jacobians, the atlas comparison of Sect. 4.1 and the threshold chain
  are re-formulated on the element observable −ln⟨T⟩ of the declared
  response, line-resolved on 0.0025 cm⁻¹ grids (new shipped grids and
  carved line lists under `data/trace_gases/`, step `closure`): at the
  8.80 µm element the gas optical depth is 0.41 in that convention against
  the mean optical depth 1.19; the joint 38-parameter retrieval gives
  0.067 Tg (window) and 0.056 Tg (band) per shell, and the adopted
  thresholds 0.099/0.138 Tg are kept as conditional values. A Monte Carlo
  closure test (Tables D2–D3), the rank-safe `marginal()` (`rank`,
  `ranktest`), the latitude numbers on the declared 20.47-km level
  (`lat70`), the sourced radiometric budget (`radio`), the Clausius–Mossotti
  orientation average for the uniaxial crystals (`uniax`: dolomite
  0.74 → 1.14 Tg, calcite 0.78, alumina 0.154), the PSD tail and
  coagulation bookkeeping (`tail`) and the null-test diagnostics (`nulld`)
  are new steps; Fig. 3 is now drawn from the closure archive. The atlas
  extract was widened to 950–1300 cm⁻¹. `saimon/materials.py` carries the
  working repository's Cauchy smoothing of the alumina ray-mean index below
  5 µm and the end-value hold outside the tables (introduced there in
  October 2026; the archived Table 8 values are unchanged to the quoted
  digits, see `MANIFEST.md`).

* **Round 57 (referee report RC2, S3; September 2026).** The design band now
  starts at 7.80 µm — 47 elements 7.80 … 13.20 µm (O₃ core excluded) instead
  of 45 from 8.00 µm — so that the 7.8–9.3 µm window is its short-wavelength
  subset (`reproduce/calibrated_background_thresholds.py`,
  `resolution_sensitivity_calibrated.py`, `paper1_tables_round53.py`). The
  whole chain was re-run: band baseline 0.100 -> 0.099 Tg (window unchanged,
  0.138 Tg), third-mode / second-member rows 0.181/0.138 -> 0.179/0.125 Tg,
  alumina 0.150 -> 0.147 Tg, ACE band null on the design's elements 0.16 ->
  0.18 Tg per shell; the 2-D map and the measured-ozone variant move by about
  1 % (best bin 0.025 Tg, 20-km coverage 69°S–73°N / 77°S–85°N unchanged).
  `reference_outputs/` holds the round-57 versions; tag `rc2-round56` keeps
  the previous state.
* **Round 59 (referee report RC3, September 2026).** Fig. F1 legend corrected
  to the 7.8–13 µm band and the figure regenerated (archive unchanged); tag
  `rc3-round59`.
* **Round 71 (follow-up to referee report RC5, October 2026).** The far-infrared,
  red-extension and composite-particle thresholds recomputed under the
  orientation-averaged (Clausius-Mossotti) optics (`reproduce/materials_farir_uniaxial.py`,
  `sensitivity_composite_particle_uniaxial.py`) and a converged per-occultation
  nonlinear (Mie-in-the-loop) ACE refit (`ace_nulltest_nonlinear_refit.py`);
  archives shipped, steps `farir71`, `comp71`, `nlrefit` (FULL).
* **Round 74 (referee report RC6, October 2026).** One measurement model for the
  headline sensitivity, propagated as a full covariance through the joint
  element-observable retrieval (`reproduce/uncertainty_model.py`; Table 2,
  App. D4): band 0.116 / window 0.165 Tg per shell with the triplet replace the
  diagonal-floor 0.099 / 0.138 Tg, which is now a defined scenario. Closure-test
  variants (`closure_variants.py`), grid convergence (`grid_convergence.py`,
  `fetch/build_finegrid_window.py 0.00125`), the flat-aerosol-prior check
  (`closure_flat_prior_check.py`), the anisotropic-scattering and perturbation
  envelopes under the adopted optics (`materials_scattering.py`), the materials
  under the adopted model (`materials_primary.py`), the radiometric chain at the
  element observable (`radiometric_budget_observable.py`) and the null-baseline
  procedure test (`ace_null_baseline.py`); Tables D2-D3 by the rewritten
  `element_closure_table.py`. Tag `rc6-round74`.
* **Round 75 (completion of referee report RC6, October 2026).** The adopted
  measurement model evaluated at any tangent height, background and template
  (`reproduce/adopted_model_engine.py`) and carried through the robustness scans
  (`adopted_robustness.py`; Tables 6 and F3), the altitude and latitude maps
  (`adopted_latitude.py`; Sect. 6, Table 7, Fig. 5), the far-infrared columns
  (`farir_adopted.py`; Table 8) and a multi-tangent forward and inverse model
  with the field of view, the sampling, common-reference errors and cross-height
  covariance (`multitangent_retrieval.py`; App. D9: 0.056 Tg per 0.5-km shell at
  20 km with per-shell sulfate amplitudes, 0.071 and 0.090 Tg with 0.5- and 1-km
  fields of view, against the single-tangent shell-equivalent 0.116 Tg); a
  discrete-dipole solution for the uniaxial materials (`dda_uniaxial.py`; App. F4).
  The heavy round-71/74 archives (closure variants, materials scattering,
  composite particle, far-infrared, nonlinear refit, 0.00125-cm^-1 grids) were
  rerun in this checkout. Tag `rc6-round75`.
* **Round 76 (referee report RC7, October 2026).** The closure test rerun on the
  final estimator (`reproduce/closure_final.py`; Tables D4-D5), the gas budget by
  its conditioning and the posterior decomposition (`gas_budget_conditioning.py`;
  Table D2), the frozen pre-deployment trend rule (`ace_null_trend.py`; Sects. 4.3,
  5.3), the radiance-averaged field of view (`multitangent_retrieval.py`; App. D9),
  contiguous latitude intervals (`adopted_latitude.py --table`; Table 8) and the
  extended `compare_reference.py`. Tag `rc7-round76`.
* **Rounds 81-97 (restructured manuscript, November 2026).** The manuscript was
  reorganized into Sects. 1-9 and Appendices A-M; the 7.8-9.3 µm window option
  and the diagonal-floor scenario were removed, and the band with the triplet
  (0.116 Tg per shell) is the only quoted configuration. Producers updated to the
  band-only tables and figures; new steps `figlat`, `inj103`, `restored`, `outer`
  and `norm`; the atlas figure in its round-72 layout (`plot_ace_atlas_figure.py`,
  step `fig4`); `manuscript_tables/` with the tables as the manuscript inputs them
  and `tests/test_manuscript_tables.py`. `MANIFEST.md` Sect. 0 maps the current
  manuscript. Tag `rc10-round97`.
* **RC11 (manuscript as submitted to arXiv, December 2026).** The ACE figure
  gained the sulfate-plus-silica curve (`ace_mir_aerosol.py`); new step `dgr`
  (`density_geometry_revisit.py`: particle densities at the sensitivity, an
  equatorial-injection case from the same transport file, orbit revisit
  statistics); `manuscript_tables/` updated (20 tables; the detector survey
  and the latitude-scenario table left the manuscript). The ACE-FTS release
  extracts and the raw HITRAN line lists are no longer shipped (see below and
  `data/THIRD_PARTY.md`); the history was rewritten to remove the ACE-FTS
  extracts, so commit hashes quoted in earlier notes no longer resolve. No
  sensitivity changed. Tag `rc11-round106`.
* **RC12 (December 2026).** The latitude figure marks the two injection points
  (`adopted_latitude.py --figure`); citation metadata and the archive DOI added.
  Tag `rc12-round109`.
* **Round 125 (December 2026, manuscript as submitted to AMT).** The abstract
  and Sects. 1-2 state the sensitivity first as a local particle number
  density (0.11 cm^-3, 27 ng m^-3 at 20 km) and then as the equivalent burden
  of the reference layer, and the manuscript gained Table 1, the conversion
  between an assumed aerosol mass and the local number density for four
  spatial distributions (new step `mdc`, `mass_density_conversion.py`).
  `manuscript_tables/` holds the 21 tables of this manuscript; the
  residual-floor exporter writes its table without comment lines, as the
  manuscript inputs it. No sensitivity changed. Tag `rc15-round125`; released as
  `rc16-round126`, which only records the archive DOI of this version.
* **Round 118 (December 2026).** Internal referee report 15. The sharp edges
  of the reference silica layer are represented on the altitude grid by the
  filled fraction of the cells they cut (`saimon/sai.py`); the 500-m grid had
  added 7.5 % to the layer's vertical column and 2.7 % to its slant column at
  a 20-km tangent. Thresholds per 0.5-km shell at 20 km are unchanged.
  Slant-convention values move by about 3 % (ACE-FTS slant-fit threshold
  0.076 -> 0.079 Tg, shell conversion 2.33 -> 2.27; 0.18 Tg per shell
  unchanged; null test by latitude 0.026, 0.018 and 0.018 Tg). The latitude
  maps use the same continuous spherical reference layer (`saimon/sai_2d.py`):
  enhancement +0.66 %, thresholds -0.65 %, fixed-level coverage 69 % and
  best-height coverage 98 % of the bins. The altitude scan ends at 16.5 and
  23.5 km, the shells wholly inside the layer. The two cores are archived
  separately (`latitude_declared_level.json`, `cores_adopted`). The comparator
  applies exact comparison only to coverage and detection fractions. The
  whole pipeline was rerun. Candidate `rc14-round118`.
* **Round 115 (December 2026).** The reference-layer
  normalization in `saimon/sai.py` now closes the mass on the continuous layer
  from the tropopause to the 30-hPa level; before, the layer of the 500-m
  analysis grid held 0.9805 Tg per nominal Tg. Every threshold in Tg is lower
  by the factor 0.9805 and every per-Tg quantity higher by 1.0199 (band with
  the triplet 0.119 -> 0.116 Tg per shell); the whole pipeline was rerun and
  `reference_outputs/` holds the new versions. `fetch/fetch_hitran_lines.py`
  now also fetches the O3 541–1644 cm⁻¹ list needed by the `lines` step;
  `reproduce/farir_adopted.py`, `reproduce/ace_nulltest_nonlinear_refit.py`,
  `reproduce/materials_farir_uniaxial.py` and `reproduce/adopted_robustness.py`
  had faults that stopped or degraded a full rerun and are fixed. Thresholds
  that other producers quoted as literals are now read from the archives
  (`reproduce/archived_baselines.py`). Two numbers of the manuscript that had
  no archived source are now pipeline steps: `ksweep` (`ksweep_scaling.py`,
  App. D: 6.4 Tg/sqrt(N) beyond 12 visible/NIR channels, 0.64 Tg at 100) and
  `nulllat` (`ace_nulltest_latitude.py`, App. M: the full-spectrum null test
  at 20-25°N, 35-55°N and inside the Antarctic vortex, 0.025, 0.017 and
  0.017 Tg with the eight-parameter fit of Sect. 4.3 (0.026, 0.018 and 0.018 Tg since round 118); it reads two more
  residual sets that `fetch/reduce_ace_v52.py` now writes). Candidate
  `rc13-round115`.
* **Round 127 (comments of Y. Lederer, December 2026).** The calibrated
  background is one sulfate mode carrying the whole GloSSAC 525-nm extinction
  and a gray term: 60 nm, width 1.8, Lund-Myhre 65 wt%/223 K and a gray term
  of 5 % in the undisturbed epoch, 80 nm, 1.8, 72 wt%/213 K and 4 % after
  Hunga (`reproduce/calibrate_background_fine_gray.py`, step `calbg`,
  `outputs/ace_v52/background_fine_gray.json`). The earlier coarse sulfate
  mode (1.5 µm, width 1.8, 18 % of the 525-nm extinction) is not physical as
  sulfate; it stood for gray extinction on the ACE-FTS lines of sight. The
  state vector has 45 parameters, six of them aerosol
  (`A_sil, A_f, A_g, r_f, s_f, v_g`); `v_g` is a gray offset of the
  visible/NIR channels only. The whole pipeline was rerun twice. Band with
  the triplet 0.116 -> 0.105 Tg per shell, the 7.8-9.3 µm elements with the
  triplet 0.165 -> 0.108 Tg, band alone 0.169 -> 0.130 Tg. The change of the
  band value is the refitted correlation length of the discrepancy term
  (0.14 -> 0.19 µm); with the earlier length it is 0.116 Tg. The ACE-FTS
  null test gives 0.18 Tg per shell (unchanged) against 0.13 Tg for the
  corresponding model. The ash positive control needs a second sulfate mode
  in the background (with the nominal background a co-fitted silica
  amplitude is not null). Other changes: App. D scaling 5.1 Tg/sqrt(N)
  (0.51 Tg at 100 channels); null test by latitude 0.028, 0.017 and 0.032 Tg
  (the vortex value was 0.018 Tg); calcite, dolomite and alumina in the
  design band 0.27, 0.55 and 0.14 Tg. `reproduce/
  plot_slant_od_landscape_paper.py` no longer reuses an archive computed for
  another background, `fig4` runs after `closure` (both write the atlas
  figure), and `closure_stability.py` allows 2000 function evaluations in the
  refit. Candidate `rc17-round127`.
* **Rounds 128-129 (author review, December 2026).** New step `settle`
  (`reproduce/coarse_droplet_settling.py`, Stokes settling with the slip
  correction in the U.S. Standard Atmosphere) for the two fall speeds quoted in
  App. I and App. J. One row label of the robustness table reworded;
  `manuscript_tables/` synced with the manuscript. No sensitivity changed.
  Candidate `rc18-round129`.
* **Round 131 (referee report 17, December 2026).** Ten checks
  `reproduce/referee17_*.py` with their archives (`MANIFEST.md` Sect. 16):
  the ash control per spectrum with occultation-clustered intervals, a
  fixed-gain stress test of the discrepancy correlation (0.129 Tg against the
  adopted 0.105 Tg), the alternate-member closure on all 47 elements, the
  sampled extinction maxima of the other materials, and the decision-rule
  arithmetic. Two descriptive strings of `outputs/closure_final.json`
  corrected, Fig. 3 redrawn with larger lettering, `requirements-lock.txt`
  added, object numbers of `MANIFEST.md` Sects. 2 and 3 brought to the
  manuscript. No adopted sensitivity changed. Candidate `rc19-round131`.
* **Round 135 (referee report 18, December 2026).** The ash positive control. Its fits are now solved by singular
  value decomposition (the inverse of the normal matrix was not stable for the nine-parameter joint fit, and the
  shipped summary did not match a rerun); archives and reference regenerated, quoted values unchanged at the
  quoted precision. New checks: the discriminator on unflagged tropical spectra at the altitudes of the ash sample
  (`referee18_ash_low_tangent.py`: ash above three formal errors in 28 of 35, none near 20.5 km), and the leakage
  of a source-group error into the silica amplitude (`referee18_group_leakage.py`). See `MANIFEST.md` Sect. 17.
  No adopted sensitivity changed. Candidate `rc20-round135`.
* **Round 136 (December 2026).** The null-test fits of Sect. 4.3 (`ace_fullspectrum_retrieval._solve`, also used by the
  latitude, resolution, spike and diagnostics steps) and the Ruang composite fit are solved by the same singular value
  decomposition as the ash control, in place of the inverse of the normal matrix. Every archived number of these steps
  agrees with the previous archive to better than 2 parts in 10^6; their archives and references are regenerated.
  No number of the paper changed. Candidate `rc21-round136`.
* **Round 138 (referee report 19, December 2026).** The clipping loop of the null-test solver returned, when its third
  pass changed the retained bins, that mask with the solution of the fit before it. It now compares masks bin by bin
  and refits on the last mask without further clipping, so the solution, covariance, residual and degrees of freedom
  share one set of bins. Fourteen of the 700 latitude rows of Appendix M change by more than 1e-9 Tg (largest: ss91915, 0.451 to 0.392 Tg); the 20-21 km summaries quoted in the paper and the 101-occultation
  null sample do not change. The ash rows record their retained bins (`mask_id`). Candidate `rc22-round138`.

## Licence

Code: MIT (`LICENSE`). Our own data products, tables and figures: CC BY 4.0
(`data/LICENSE`). Third-party files keep the terms of their sources, listed file
by file in `data/THIRD_PARTY.md`, with the citations of `data/PROVENANCE.md`.


The RC9 candidate `rc9-round80` adds the comparison/provenance corrections and
stable chronological ordering of the quick persistence diagnostic. The scientific
retrieval and its headline sensitivities are unchanged. The current candidate is `rc22-round138` (not yet deposited; the last archived release is `rc16-round126`,
https://doi.org/10.5281/zenodo.25682252, the manuscript as first submitted to AMT; the arXiv version of the paper cites `rc14-round118`,
https://doi.org/10.5281/zenodo.24723226; https://doi.org/10.5281/zenodo.24723225 resolves to the latest version); historical release notes above do not assert a new run of
every heavy analysis.

The Atmospheric Chemistry Experiment (ACE), also known as SCISAT, is a Canadian-led
mission mainly supported by the Canadian Space Agency.
