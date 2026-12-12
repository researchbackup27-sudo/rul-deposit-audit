# Deposit versions

The four deposits audited in the paper, the public copy each was read from, and what is known
about its version and contents. Every deposit was read at the version available in September
2026. Where a checksum is given it was computed on the files; where none is given, none was
recorded at the time of reading, and the file counts below are the manifest to check a copy
against.

The extraction modules (`extraction/`) take the local folder of each copy as an argument;
nothing is downloaded by this repository.

## Polymer extrusion filter

| Item | Value |
|---|---|
| Source | Zenodo, concept record 20710451 |
| Version used | record 25037472, doi [10.5281/zenodo.25037472](https://doi.org/10.5281/zenodo.25037472), published 2026-12-10 |
| Copy read | in September 2026, a copy holding the files of the version 2 archives and the version 1 label file, which is the combination record 25037472 now distributes |
| Verified | 2026-12-12: the copy read equals record 25037472 byte for byte on the 60 low-frequency files and `Labels.csv` (SHA-256), and by file name and size on all 120 signal files |
| Files | `Labels.csv` (823 B); `Extruder Parameters.zip` (216,012 B, 60 files `Run<N>_extruder.csv`, 1 Hz, 7 columns); `Extruder Current.zip` (100,921,578 B, 60 files `Run<N>_current.csv`, 1 kHz, 2 columns) |
| Zip MD5 (Zenodo) | `Extruder Current.zip` 4a4361dd75ad72990afb9a4764ccb74b; `Extruder Parameters.zip` 0f3701bb7eef6c5265cdb1613cfdfe77 |
| `Labels.csv` | MD5 1c95de05260199551f94dfcb65b1f3ec; SHA-256 75f3bdefa44d095abb7b31eac36856b836b9d9a2d20a6d8581251aff325630e9 |
| Per-file SHA-256 | [`versions/polymer_zenodo_25037472.sha256`](versions/polymer_zenodo_25037472.sha256): every member of both archives and `Labels.csv`; after unzipping into one folder, `sha256sum -c` (or `shasum -a 256 -c`) checks a copy |

The record has three versions. The label file is identical (same SHA-256) in the first and
the newest; the two signal archives are identical in the second and the newest.

| Version | Record | Published | Files (size, MD5) |
|---|---|---|---|
| 1 | 20710452 | 2026-06-16 | `Labels.csv` (823 B, 1c95de05260199551f94dfcb65b1f3ec); `Extruder_Parameters.zip` (198,274 B, a4a437cf266d8e93f54057ec0ed8f381); `Extruder_Current.zip` (93,333,461 B, 4272b4bbf31ea1230574932727c8c8b1) |
| 2 | 21987832 | 2026-08-18 | `Extruder Current.zip` (100,921,578 B, 4a4361dd75ad72990afb9a4764ccb74b); `Extruder Parameters.zip` (216,012 B, 0f3701bb7eef6c5265cdb1613cfdfe77) |
| 3 | 25037472 | 2026-12-10 | the two archives of version 2, unchanged, and `Labels.csv` of version 1, unchanged |

Contents as read: 60 runs (42 clog, 18 burst), each with one 1 Hz and one 1 kHz file;
27,748 rows over the 60 low-frequency files.

## C-MAPSS

| Item | Value |
|---|---|
| Source | NASA Prognostics Center of Excellence data repository, "Turbofan Engine Degradation Simulation Data Set" (C-MAPSS) |
| Version used | the public release (no version identifier is issued), folder `CMAPSSData` |
| Copy read | a copy of the NASA release, read in September 2026 |
| Files used | `train_FD001.txt` ... `train_FD004.txt` (Leg 3, the downstream benchmark); `test_FD00x.txt` and `RUL_FD00x.txt` (Leg 1 on the test splits) |
| Format | whitespace-separated, 26 columns: unit, cycle, 3 operating settings, 21 sensors |
| Manifest | training units FD001 100, FD002 260, FD003 100, FD004 249 (709); test units 100, 259, 100, 248 |
| Checksums | none recorded |

## FEMTO / PRONOSTIA (IEEE PHM 2012 challenge data)

| Item | Value |
|---|---|
| Source | FEMTO-ST institute, PRONOSTIA rig; IEEE PHM 2012 prognostic challenge |
| Copy read (A) | Kaggle dataset `egorefimow/smallone`, folder `Pronostia dataset`; read in September 2026; all Leg 3 and downstream results |
| Copy read (B) | Kaggle dataset `alanhabrony/ieee-phm-2012-data-challenge`, folder `ieee-phm-2012-data-challenge-dataset-master`; read in September 2026; file counts only |
| Version | the Kaggle dataset version current in September 2026; no version number was recorded |
| Format | one `acc_*.csv` per 10 s snapshot (hour, minute, second, microsecond, horizontal and vertical acceleration); `temp_*.csv` for most bearings, temperature in the fifth column |
| Checksums | none recorded |

Manifest: `acc_*.csv` files per bearing folder. The two copies agree on all 28 folders.

| Bearing | `Learning_set` | `Test_set` | `Full_Test_Set` |
|---|---|---|---|
| Bearing1_1 | 2,803 | | |
| Bearing1_2 | 871 | | |
| Bearing2_1 | 911 | | |
| Bearing2_2 | 797 | | |
| Bearing3_1 | 515 | | |
| Bearing3_2 | 1,637 | | |
| Bearing1_3 | | 1,802 | 2,375 |
| Bearing1_4 | | 1,139 | 1,428 |
| Bearing1_5 | | 2,302 | 2,463 |
| Bearing1_6 | | 2,302 | 2,448 |
| Bearing1_7 | | 1,502 | 2,259 |
| Bearing2_3 | | 1,202 | 1,955 |
| Bearing2_4 | | 612 | 751 |
| Bearing2_5 | | 2,002 | 2,311 |
| Bearing2_6 | | 572 | 701 |
| Bearing2_7 | | 172 | 230 |
| Bearing3_3 | | 352 | 434 |

## IMS

| Item | Value |
|---|---|
| Source | NSF I/UCR Center for Intelligent Maintenance Systems, bearing run-to-failure data |
| Copy read | Kaggle dataset `vinayak123tyagi/bearing-dataset`, read in September 2026 |
| Version | the Kaggle dataset version current in September 2026; no version number was recorded |
| Format | one whitespace-separated file per snapshot, named by its timestamp `YYYY.MM.DD.hh.mm.ss`; 8 columns in the first test, 4 in the other two |
| Documentation | `Readme Document for IMS Bearing Data.pdf`, shipped in the copy |
| Checksums | none recorded |

Manifest:

| Test | Folder in the copy | Files | First file | Last file |
|---|---|---|---|---|
| 1 | `1st_test/1st_test` | 2,156 | 2003.10.22.12.06.24 | 2003.11.25.23.39.56 |
| 2 | `2nd_test/2nd_test` | 984 | 2004.02.12.10.32.39 | 2004.02.19.06.22.39 |
| 3 | `3rd_test/4th_test/txt` | 6,324 | 2004.03.04.09.27.46 | 2004.04.18.02.42.55 |

## Software

The saved outputs of the downstream benchmark record numpy 2.0.2 and pandas 2.3.3 (Python 3,
CPU); no other version was recorded when the paper's numbers were produced. The scripts that
rescore the shipped accumulators (`analysis/stratified_resampling.py`,
`analysis/threshold_sensitivity.py`, `analysis/grouped_resampling.py`) and
`analysis/h3_fold_labels.py` were re-run on 2026-12-12 with Python 3.14, numpy 2.5.1, pandas
3.0.5 and scipy 1.18.0 and returned the saved outputs exactly.
