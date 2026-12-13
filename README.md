<h1 align="center">SyncLagNet</h1>

<p align="center">
  <strong>Cross-Session EEG Biometrics with Antisymmetric Time-Lag and Riemannian Representations</strong>
</p>

<p align="center">
  <a href="#structure">项目结构 / Structure</a> ·
  <a href="#quickstart">快速复现 / Quick start</a> ·
  <a href="#results">实验结果 / Results</a> ·
  <a href="#experiments">对比与消融 / Experiments</a>
</p>

SyncLagNet 从 **4 秒脑电信号**中提取 **208 维脑纹特征**。模型将脑区间的同步协方差和方向性时滞信息与电极图特征融合。注册时，模型对每位被试在第一会话（S1）的特征取均值，生成身份模板。后续会话使用冻结的编码器，通过余弦相似度识别身份。

SyncLagNet maps **four seconds of EEG** to a **208-dimensional brainprint**. It combines zero-lag covariance and directional time-lag features across learned regions with an electrode graph. Each participant enrolls with one template from session 1 (S1). For each later session, the frozen encoder embeds the query and the system selects the closest template by cosine similarity.

<a name="structure"></a>

## 项目结构 / Project structure

```text
SyncLagNet/
├── configs/
│   ├── datasets.json          # 数据规格与校验值 / Dataset specifications and checksums
│   ├── splits/                # 五组 S1 划分索引 / Five fixed S1 partitions
│   └── training.json          # 训练参数 / Training settings
├── synclagnet/
│   ├── data/                  # 数据读取与预处理 / Data loading and preprocessing
│   ├── models/
│   │   ├── network.py         # 双分支网络与消融 / Encoder and ablations
│   │   ├── covariance.py      # 多频带协方差与时滞 / Covariance and time lag
│   │   ├── graph.py           # 电极图聚合 / Electrode graph aggregation
│   │   └── spectral.py        # 矩阵对数 / Matrix logarithm
│   ├── baselines/             # 15 个对比模型 / 15 baselines
│   ├── protocol.py            # 输入检查与模型构建 / Input checks and model selection
│   └── metrics.py             # 模板匹配与指标 / Template matching and metrics
├── train.py                   # S1 训练与验证 / S1 training and validation
├── evaluate.py                # 跨会话评估 / Cross-session evaluation
└── requirements.txt
```

<a name="quickstart"></a>

## 快速复现 / Quick start

以下命令以 M3CV 为例，均在仓库根目录运行。<br>
Run the following commands from the repository root to reproduce the M3CV experiment.

### 1. 安装环境 / Installation

主实验环境 / Reference environment　**Python 3.12.3 · PyTorch 2.8.0 · CUDA 12.8 · RTX 5090**

```bash
python -m venv .venv
```

| 系统 / Platform | 激活环境 / Activate the environment |
|---|---|
| Linux / macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

下面第一行安装 CUDA 12.8 版 PyTorch。使用 CPU 时只需运行第二行，并在训练和评估时加上 `--device cpu`。<br>
The first command installs PyTorch for CUDA 12.8. For CPU runs, install only the [requirements](requirements.txt) and add `--device cpu` to training and evaluation.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 2. 准备数据 / Data preparation

原始 EEG 需单独获取。下表列出每个数据库实际纳入的被试数，以及各会话的 4 秒片段数。<br>
Obtain the recordings separately. Counts below refer to the study cohorts and the number of four-second windows per session.

| 数据集 / Dataset | `--dataset` | 人数 / Subjects | 通道 / Ch. | Hz | S1 | S2 | S3 |
|---|---|---:|---:|---:|---:|---:|---:|
| [M3CV](https://www.kaggle.com/competitions/eeg-biometric-competition/data) | `m3cv` | 20 | 64 | 250 | 12,227 | 6,070 | — |
| [COG-BCI](https://zenodo.org/records/7413650) | `cog` | 26 | 62 | 250 | 8,379 | 7,929 | 7,809 |
| [CMx7-MM](https://openneuro.org/datasets/ds007554/versions/1.0.0) | `cmx7` | 28 | 32 | 250 | 9,535 | 8,662 | 8,626 |
| ACAMS（自采 / in-house） | `acams` | 21 | 14 | 128 | 4,095 | 4,095 | — |

ACAMS 实验需要课题组采集的原始记录。各数据库的目录结构、被试筛选和滤波步骤见[数据准备说明](synclagnet/data/README.md)。<br>
ACAMS requires access to the authors’ recordings. See the [data guide](synclagnet/data/README.md) for file layouts, cohort selection and filtering.

将 M3CV 的 `Enrollment` 和 `Calibration` 解压到同一目录。示例使用以下路径，也可以将 `--raw-root` 改为本地数据目录。<br>
Extract both M3CV packages under one root. Keep the original CSV row order so that the archived splits select the intended windows.

```text
raw/M3CV/
├── Enrollment_Info.csv
├── Enrollment/             # S1 · epoch*.mat
├── Calibration_Info.csv
└── Calibration/            # S2 · epoch*.mat
```

```bash
python -m synclagnet.data.prepare --dataset m3cv --raw-root raw/M3CV --representation multiband --out prepared/m3cv/multiband
```

脚本选取 `sub001`–`sub020`。四频带数组约占 **17.5 GiB**，首次运行时由脚本创建输出目录。<br>
The script selects `sub001`–`sub020` and creates a new output directory. The four-band arrays require about **17.5 GiB**.

### 3. 训练与评估 / Training and evaluation

```bash
python train.py --dataset m3cv --model full --data-dir prepared/m3cv/multiband --seeds 42
python evaluate.py --data-dir prepared/m3cv/multiband --checkpoint runs/m3cv/full/seed-42/best.pt
```

训练目录中，`history.jsonl` 记录每轮损失，`best.pt` 保存验证交叉熵最低的模型。评估结果以 JSON 输出，`by_seed` 列出各次运行的结果，`mean_percent` 给出各会话的平均值。<br>
Each run saves its loss history and the checkpoint with the lowest validation cross-entropy. Evaluation prints per-seed metrics under `by_seed` and session means under `mean_percent`.

**参考结果 / Reference · M3CV S2 · seed 42**　Rank-1 **76.66%** · EER **8.91%** · FRR @ FAR = 1% **34.17%**

<details>
<summary><strong>复现论文的五种子均值 / Reproduce the five-seed mean</strong></summary>

完成上面的种子 42 后，补跑其余四个种子。如果要重跑已有实验，用 `--out` 指定新的训练输出目录。<br>
After the seed-42 run, train the remaining four seeds. Use a different `--out` root when repeating an existing run.

```bash
python train.py --dataset m3cv --model full --data-dir prepared/m3cv/multiband --seeds 7 2026 1024 987
```

将同一模型的五份权重一起传给评估脚本。<br>
Pass all five checkpoints for the same model and dataset to the evaluator.

**Bash**

```bash
python evaluate.py --data-dir prepared/m3cv/multiband --checkpoint runs/m3cv/full/seed-{42,7,2026,1024,987}/best.pt
```

**PowerShell**

```powershell
$checkpoints = 42, 7, 2026, 1024, 987 | ForEach-Object { "runs/m3cv/full/seed-$_/best.pt" }
python evaluate.py --data-dir prepared/m3cv/multiband --checkpoint $checkpoints
```

</details>

<a name="results"></a>

## 跨会话结果 / Cross-session results

每行是五个随机种子的均值。六个查询会话等权平均，Rank-1 为 **75.78%**。<br>
Each row averages five seeds. SyncLagNet achieves **75.78%** mean Rank-1 accuracy across the six equally weighted query sessions.

| 数据集 / Dataset | 注册 → 查询 / Enroll → Query | Rank-1 ↑ (%) | EER ↓ (%) | FRR ↓ @ FAR = 1% (%) |
|---|:---:|---:|---:|---:|
| ACAMS | S1 → S2 | 85.43 | 6.35 | 19.75 |
| M3CV | S1 → S2 | 77.94 | 9.68 | 34.34 |
| COG-BCI | S1 → S2 | 56.00 | 13.37 | 55.85 |
| COG-BCI | S1 → S3 | 55.21 | 14.36 | 55.59 |
| CMx7-MM | S1 → S2 | 90.44 | 2.49 | 12.23 |
| CMx7-MM | S1 → S3 | 89.63 | 2.86 | 13.37 |

<a name="experiments"></a>

## 对比与消融 / Baselines and ablations

### 对比模型 / Baselines (Table II)

根据模型选择 `--representation`。同一数据集的同一种输入只需预处理一次。<br>
Prepare each representation once per dataset. Use the matching directory for both training and evaluation.

| `--representation` | 频段 / Bands (Hz) | `--model` |
|---|---|---|
| `single` | 4–45 | `eegnet`, `deepconvnet`, `shallowconvnet`, `darnnet`, `drfnet`, `mcgpnet`, `conformer`, `deformer`, `msvtnet`, `ctnet`, `tcformer` |
| `multiband` | 4–8, 8–13, 13–30, 30–45 | `fbcnet`, `fbmsnet`, `spdcnn` |
| `ifnet2band` | 4–16, 16–40 | `ifnet` |

**示例 / Example · EEGNet on M3CV**

```bash
python -m synclagnet.data.prepare --dataset m3cv --raw-root raw/M3CV --representation single --out prepared/m3cv/single
python train.py --dataset m3cv --model eegnet --data-dir prepared/m3cv/single --seeds 42
python evaluate.py --data-dir prepared/m3cv/single --checkpoint runs/m3cv/eegnet/seed-42/best.pt
```

`darnnet`、`drfnet`、`deformer`、`msvtnet` 和 `ctnet` 需要先获取作者发布的模型定义。下方命令下载固定版本并校验 SHA-256。<br>
These five baselines require upstream model definitions. Run this command once, or replace `all` with one model ID. See [sources, training details and licenses](synclagnet/baselines/SOURCES.md).

```bash
python -m synclagnet.baselines.prepare all
```

### 消融实验 / Ablation studies (Table VI)

七种变体与完整模型共用 `multiband` 输入和相同的 S1 划分。以去除时滞残差为例，训练时指定 `--model no_lnc`。<br>
All seven variants reuse the full model’s four-band inputs and S1 partitions. The example removes the lag residual.

```bash
python train.py --dataset m3cv --model no_lnc --data-dir prepared/m3cv/multiband --seeds 42
python evaluate.py --data-dir prepared/m3cv/multiband --checkpoint runs/m3cv/no_lnc/seed-42/best.pt
```

| `--model` | 实验设置 | Experiment |
|---|---|---|
| `full` | 完整模型，208 维 | Full SyncLagNet, 208 dimensions |
| `no_brc` | 去除频带相对协方差，保留时滞特征 | Remove band-relative covariance (BRC) |
| `no_lnc` | 去除时滞非互易协方差残差 | Remove the lagged non-reciprocal covariance (LNC) residual |
| `no_efga` | 去除电极图分支，保留 144 维协方差特征 | Remove the electrode graph branch (EFGA) |
| `no_js` | 仅监督融合后的特征 | Remove both auxiliary classifiers |
| `static` | 用静态协方差替换时滞统计量 | Feed static band-relative log-covariance into the residual projection |
| `symmetric` | 用对称分量替换反对称分量 | Use the symmetric part of lagged covariance |
| `augcov` | 拼接延迟信号，得到 608 维特征 | Delay-augmented covariance, 608 dimensions |

## 实验设置 / Experimental protocol

| 环节 / Stage | 设置 | Protocol |
|---|---|---|
| 数据划分 / Split | S1 按身份分层划分，训练和验证约为 4∶1。COG-BCI 剔除被试后沿用原划分 | All models share the [80/20 S1 splits](configs/splits/) stratified by identity. COG-BCI retains the original assignments after exclusions. |
| 模型选择 / Selection | Adam 学习率 0.001，批量 32，最多 200 轮。主分类器验证交叉熵连续 10 轮未下降时早停 | [Adam](configs/training.json) uses a learning rate of 0.001 and batches of 32 for up to 200 epochs. Stop after 10 epochs without a decrease in validation cross-entropy of the main classifier. |
| 身份注册 / Enrollment | 冻结编码器，按身份对全部 S1 特征求均值并做 L2 归一化 | Average all S1 embeddings per identity and L2-normalize each template. |
| 跨会话评估 / Evaluation | 分别对 S2、S3 做余弦匹配，最高分对应预测身份 | Score S2 and S3 separately. Rank-1 measures how often the highest-scoring template matches the query identity. |

每个查询片段与本人的模板形成一个正样本，与其余模板分别形成负样本。EER 取 ROC 曲线上 FAR 和 FRR 最接近时两者的均值，FRR@FAR=1% 通过线性插值得到。<br>
Each query contributes one genuine score and one impostor score per other identity. The [evaluation code](synclagnet/metrics.py) averages FAR and FRR at their closest empirical ROC point for EER and interpolates FRR at 1% FAR.
