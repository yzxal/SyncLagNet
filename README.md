# SyncLagNet

Offline experiments for **Cross-Session EEG Biometrics with Antisymmetric Time-Lag and Riemannian Representations**. This repository contains the SyncLagNet encoder, the 15 comparison methods in Table II and all seven ablations and module replacements in Table VI. Each experiment trains on session 1 (S1), enrolls one prototype per identity and evaluates identification and verification in a later session.

## Reproduce M3CV

Run the commands below from the repository root. The main experiments used Python 3.12.3, PyTorch 2.8.0 with CUDA 12.8 and an RTX 5090. The dependencies below also support CPU operation. Other GPUs and library builds can produce small numerical differences.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For a CPU environment, install directly from `requirements.txt` and add `--device cpu` to the training and evaluation commands. Download the M3CV competition recordings separately. Point `--raw-root` to the directory containing `Enrollment_Info.csv`, `Calibration_Info.csv`, `Enrollment/` and `Calibration/`. The preparation command creates a new directory on your machine. M3CV's four-band arrays alone occupy about 17.5 GiB.

```bash
python -m synclagnet.data.prepare --dataset m3cv --raw-root /path/to/M3CV --representation multiband --out prepared/m3cv/multiband
python train.py --dataset m3cv --model full --data-dir prepared/m3cv/multiband --seeds 42
python evaluate.py --data-dir prepared/m3cv/multiband --checkpoint runs/m3cv/full/seed-42/best.pt
```

The evaluator prints JSON with one result per query session. These reference values use the 20 enrolled identities and 6,070 S2 queries.

| M3CV S2 | Rank-1 (%) | EER (%) | FRR at FAR = 1% (%) |
|---|---:|---:|---:|
| SyncLagNet, seed 42 | 76.66 | 8.91 | 34.17 |
| SyncLagNet, five-seed mean (Table II) | 77.94 | 9.68 | 34.34 |

To reproduce the five-seed mean after the example, train the four remaining seeds, then supply all five checkpoints to the evaluator. Each run has its own directory. To repeat an existing run, select a new output root with `--out`.

```bash
python train.py --dataset m3cv --model full --data-dir prepared/m3cv/multiband --seeds 7 2026 1024 987
python evaluate.py --data-dir prepared/m3cv/multiband --checkpoint runs/m3cv/full/seed-42/best.pt runs/m3cv/full/seed-7/best.pt runs/m3cv/full/seed-2026/best.pt runs/m3cv/full/seed-1024/best.pt runs/m3cv/full/seed-987/best.pt
```

## Datasets and cohort selection

| Dataset ID | Included identities | Channels / Hz | S1 enrollment | S2 queries | S3 queries | Source |
|---|---:|---|---:|---:|---:|---|
| `m3cv` | 20 | 64 / 250 | 12,227 | 6,070 | — | [M3CV competition](https://www.kaggle.com/competitions/eeg-biometric-competition/data) |
| `acams` | 21 | 14 / 128 | 4,095 | 4,095 | — | In-house ACAMS recordings; this run requires access to the authors' data. |
| `cog` | 26 | 62 / 250 | 8,379 | 7,929 | 7,809 | [COG-BCI](https://zenodo.org/records/7413650) |
| `cmx7` | 28 | 32 / 250 | 9,535 | 8,662 | 8,626 | [CMx7-MM](https://openneuro.org/datasets/ds007554/versions/1.0.0) |

M3CV selects `sub001`–`sub020` from Enrollment and Calibration. COG-BCI excludes participants 25, 27 and 28. CMx7-MM excludes participants 8 and 14, who lacked S1 in the study copy. The repository includes the subject and channel orders, recording-selection metadata and S1 train/validation **row indices** for the five seeds. All EEG arrays are generated locally. See the [data preparation guide](synclagnet/data/README.md) for the expected raw file layouts and preprocessing steps.

## Baselines

Use the same training and evaluation commands with the model ID below. Prepare each input representation once per dataset. For example, to run EEGNet on M3CV:

```bash
python -m synclagnet.data.prepare --dataset m3cv --raw-root /path/to/M3CV --representation single --out prepared/m3cv/single
python train.py --dataset m3cv --model eegnet --data-dir prepared/m3cv/single --seeds 42
python evaluate.py --data-dir prepared/m3cv/single --checkpoint runs/m3cv/eegnet/seed-42/best.pt
```

| Preprocessing flag | Model IDs |
|---|---|
| `single` (4–45 Hz) | `eegnet`, `deepconvnet`, `shallowconvnet`, `darnnet`, `drfnet`, `mcgpnet`, `conformer`, `deformer`, `msvtnet`, `ctnet`, `tcformer` |
| `multiband` (4–8, 8–13, 13–30, 30–45 Hz) | `fbcnet`, `fbmsnet`, `spdcnn`, SyncLagNet and every ablation |
| `ifnet2band` (4–16 and 16–40 Hz) | `ifnet` |

Before running DARN, DRFNet, EEG-Deformer, MSVTNet or CTNet, fetch their pinned upstream model sources. This step downloads source files and verifies each SHA-256 digest. It can be run once while connected to the internet. Training then uses the local cache.

```bash
python -m synclagnet.baselines.prepare all
```

For a single method, replace `all` with its model ID. The [baseline guide](synclagnet/baselines/SOURCES.md) describes the upstream sources, licenses and method-specific training procedures.

## Ablations

Each row uses the same S1 split, preprocessing, optimizer, checkpoint selection and evaluation as the full model. Change `--model` in the M3CV example:

| Table VI | Model ID | Change from the full model |
|---|---|---|
| SyncLagNet (Full) | `full` | BRC + LNC, electrode graph and auxiliary branch supervision; 208-dimensional embedding |
| w/o BRC | `no_brc` | Remove the static band-relative covariance descriptor; keep the lag feature |
| w/o LNC | `no_lnc` | Remove the lag residual |
| w/o EFGA | `no_efga` | Use the 144-dimensional covariance branch with the main classifier |
| w/o JS | `no_js` | Keep both branches and train with the fused classifier loss |
| LNC → Static | `static` | Feed the static band-relative log-covariance statistic into the residual projection |
| LNC → Sym. | `symmetric` | Use the symmetric component of the lagged covariance |
| AugCov | `augcov` | Augment each regional vector with a delayed copy; 608-dimensional fused embedding |

## Training and scoring

- S1 consists of nonoverlapping four-second segments. All methods share the archived stratified 80/20 S1 split for a given dataset and seed. COG-BCI preserves the split assignment and order inherited from the original 29-person cohort after exclusions.
- Adam uses a learning rate of 0.001, batch size 32 and a maximum of 200 epochs. Training stops after 10 epochs without a decrease in validation cross-entropy of the main identity classifier. The best checkpoint includes batch-normalization statistics. Use `--epochs 1` for an installation check.
- Evaluation averages all available S1 embeddings for each identity, L2-normalizes the resulting templates and compares each query by cosine similarity. Rank-1 is the fraction of queries whose highest-scoring identity matches the label. Each query contributes one genuine score and one impostor score for every other identity.
- The empirical ROC gives EER at the point where FAR and FRR are closest (their mean at that point). FRR at 1% FAR uses linear interpolation. Both verification metrics use labeled query scores. S2 and S3 are scored independently, and each seed contributes equally to a reported session mean.
