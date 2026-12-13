# Preparing the paper cohorts

Run the preparation command from the repository root. Each output directory holds one input representation for one database. Choose a new directory on a drive with enough space. For M3CV, the two four-band signal arrays together occupy about 17.5 GiB. Processing streams the recordings to disk.

```bash
python -m synclagnet.data.prepare --dataset m3cv --raw-root /path/to/M3CV --representation multiband --out prepared/m3cv/multiband
```

Use `multiband` for SyncLagNet and its ablations. For the baselines, prepare the representation selected by the model configuration. The other representation names are `single` and `ifnet2band`.

| Dataset ID | Original directory under `--raw-root` | Paper cohort | S1 / S2 / S3 windows |
| --- | --- | --- | --- |
| `m3cv` | `Enrollment_Info.csv`, `Calibration_Info.csv`, `Enrollment/epoch*.mat`, `Calibration/epoch*.mat` | `sub001` through `sub020`, all competition tasks. S1 uses Enrollment rows with Usage 1 and S2 uses Calibration rows with Usage 2. The original CSV row order is preserved. | 12,227 / 6,070 / — |
| `cog` | `sub-01/ses-S1/eeg/*.set` and companion `.fdt` files. The repeated folder level `sub-01/sub-01/...` is also supported. | 26 of 29. IDs 25, 27 and 28 were excluded. Includes 0-, 1- and 2-back plus four beginning/end resting recordings. | 8,379 / 7,929 / 7,809 |
| `cmx7` | `sub-001/ses-01/eeg/sub-001_ses-01_task-nback_eeg.edf` and the other BIDS task EDFs | 28 of 30. IDs 008 and 014 lacked S1 in the study copy. The task keys distinguish active and passive movement. | 9,535 / 8,662 / 8,626 |
| `acams` | `session1/s1_1.mat` through `s21_5.mat`, repeated in `session2/`; each contains a 14-channel `eeg` array. | 21 participants, five consecutive stages per session. Stages 2–4 run low to high workload in S1 and high to low in S2. Running this experiment requires access to the authors' ACAMS recordings. | 4,095 / 4,095 / — |

Obtain the public recordings from [M3CV on Kaggle](https://www.kaggle.com/competitions/eeg-biometric-competition/data), [COG-BCI on Zenodo](https://zenodo.org/records/7413650) and [CMx7-MM on OpenNeuro](https://openneuro.org/datasets/ds007554/versions/1.0.0). Extract the downloads before running the command.

### How inputs are formed

1. ACAMS uses its native 128 Hz rate. The other databases use 250 Hz. For COG/CMx7, continuous recordings are resampled only when required. Each recording contributes complete, nonoverlapping four-second windows. Each M3CV MAT already contains one window and the reader takes the first 64 EEG rows.
2. Within each window the code replaces channels whose variance exceeds five times the median channel variance. Replacement uses good immediately adjacent input rows, or all good channels if neither neighbour is available. It then applies the common-average reference across all channels.
3. Each band receives a fourth-order zero-phase Butterworth bandpass, a 50 Hz zero-phase IIR notch and a per-channel z-score within the window. The single band is 4–45 Hz. The four bands are 4–8, 8–13, 13–30 and 30–45 Hz. IFNet uses 4–16 and 16–40 Hz.

The public task-recording manifest in [recordings.tsv](recordings.tsv) specifies which COG and CMx7 recordings and how many complete windows contributed to the archived experiments. [cohorts.json](cohorts.json) stores the subject lists, channel input order, expected counts and checksums for the label order. ACAMS channel labels in this file refer to row positions in the MAT array. Its file order follows the original filename ordering because the training split uses row indices.

### Output layout

`X_train.npy` contains all S1 windows. `X_test_s2.npy` and, where applicable, `X_test_s3.npy` contain query windows. Each signal array has a pair of matching label arrays, for example `y_train_identity.npy` and `y_train_task.npy`. Signals use float32 with dimensions `[window, channel, time]` for single-band input and `[window, band, channel, time]` for filter-bank input. Labels are int64. Each database uses a contiguous zero-based identity index. Its mapping is recorded in the generated `meta.json`.
