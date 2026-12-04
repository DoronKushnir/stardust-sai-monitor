# Obtaining the original data (full chain)

Everything in the paper regenerates from the shipped derived data in `data/`
(see `data/PROVENANCE.md`), except the steps that read the ACE-FTS release
extracts (marked ACE in `python make_all.py --list`). Those extracts are not
redistributed; build them with the two `reduce_ace_*` commands below.  The scripts here let you rebuild those derived
files from the original sources, which are not redistributed:

| Source | Where | Then run |
|---|---|---|
| GloSSAC V2.23 (`GloSSAC_V2.23_NC4.nc`, 530 MB) | https://asdc.larc.nasa.gov/project/GloSSAC (free NASA Earthdata login) | `python fetch/reduce_glossac.py /path/to/GloSSAC_V2.23_NC4.nc` |
| ACE-FTS v5.2 Level-2 release incl. residual spectra (FRDR doi:10.20383/103.01245) | registered account with the ACE team (https://databace.scisat.ca); not redistributed here | `python fetch/reduce_ace_v52.py /path/to/ace_v52` (expects `residual/<occ>/…` and `occultationlist.csv`; writes `data/ace/v52_subset/`, including the mid-latitude and Antarctic sets `residual_nhmid/` and `residual_ant/` of step `nulllat`) and `python fetch/reduce_ace_o3_l2.py /path/to/ace_v52` (expects `l2_asc/*.asc`; writes `data/ace/o3_l2_v52/`; the 192 occultations are listed in `data/ace/o3_l2_occultations_v52.txt`); place `data_issues.csv` next to it to enable the pipeline's metadata audit |
| ACE Atmospheric Atlas (Hughes et al., 2014), tropical 16–20 km bin | https://ace.scisat.ca (public) | `reproduce/analyze_ace_atlas.py --rebuild` (needs the HITRAN cache) |
| HITRAN2020 line lists of the 1042–1319 cm⁻¹ window (read by the adopted-model engine and the closure steps, marked LINE in `python make_all.py --list`) | fetched by HAPI from hitran.org (`pip install hitran-api`); not redistributed here | `python fetch/fetch_hitran_lines.py` (a minute; reports whether the download is identical to the lists the paper used) |
| HITRAN2020 line lists, all bands | fetched by HAPI from hitran.org (`pip install hitran-api`) | `python fetch/build_hitran_cache.py` (hours; fills `data/trace_gases/hitran_cache/` and `data/trace_gases/xsec_cache/`) |

Set `SAIMON_ROOT` to point the package at another copy of the repository
layout if you keep raw data elsewhere.
