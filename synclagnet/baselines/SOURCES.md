# Table II baseline implementations

The identifiers below are the values accepted by the training and evaluation
entry points. A single input has shape `[batch, channels, time]` and a
filter-bank input has shape `[batch, bands, channels, time]`. All methods use
the same S1 identity split and compare query features with S1 prototypes.

| ID | Architecture source | Input or training adaptation |
|---|---|---|
| `eegnet` | [EEGNet](https://github.com/vlawhern/arl-eegmodels/tree/4a512e503198db2010848813ead9afbf8cd54c97) | PyTorch EEGNet-8,2 with a sampling-rate-dependent temporal kernel. |
| `deepconvnet`, `shallowconvnet` | [Schirrmeister et al.](https://doi.org/10.1002/hbm.23730) | Four-second waveform, features before the final class convolution. |
| `darnnet` | [DARN](https://github.com/Ultramua/DARN/tree/976df48afe66c946c60bead72159bf115efa9415) | SFRU/ICRU and the global encoder; 8 channels in the first convolution, multiplier 2, grouped refinement. |
| `drfnet` | [DRFNet](https://github.com/Ultramua/DRFNet/tree/07b46811db89180396a76f0a72293c8e2f0b7839) | Full feature extractor and global encoder; first width 64, one attention group, log-power floor. |
| `mcgpnet` | [MCGP](https://github.com/Ultramua/MCGP/tree/e1098644bf3f1499f74ed259bddff7976f17e600) | Waveform graph, persistent batch normalization, training CE plus 0.5 times the link loss and 1.0 times the entropy loss. |
| `conformer` | [EEG-Conformer](https://github.com/eeyhsong/EEG-Conformer/tree/9ae149ba62487ceae723277d13adac27837113d2) | Eight-segment same-identity recombination using S1 training windows only. |
| `ifnet` | [IFNet](https://github.com/Jiaheng-Wang/IFNet/tree/00ca53e29d2318a4cf7259878a4e42a7e00c6211) | V1, 4–16 and 16–40 Hz branches, five random-erasing views per example. |
| `fbcnet` | [FBCNet](https://github.com/ravikiran-mane/FBCNet/tree/de1bbdd8a54cb1e466830e3d47070e0e56761a37) | Four physiological bands and LogVar pooling. |
| `fbmsnet` | [FBMSNet](https://github.com/Want2Vanish/FBMSNet/tree/1c6b6593200ff1cdb35517559b7cdce1c0161ee0) | Four bands, training CE plus 0.0005 times center loss; separate SGD for centers at 0.1. |
| `spdcnn` | [SPD-CNN](https://github.com/sabinechen/SPD-CNN-Using-Meta-Transfer-Learing-EEG-Cross-Subject-learning/tree/36edc44fd4e886bf5dc435ca6621b7c144c2747f) | Four bandwise ridge covariance maps, convolutional backbone, S1 supervised training. |
| `deformer` | [EEG-Deformer](https://github.com/yi-ding-cs/EEG-Deformer/tree/47df1c4d8ce375ae21117f84e81e969041d907f6) | Four blocks, 0.1 s temporal kernel rounded to an odd length, log-power floor. |
| `msvtnet` | [MSVTNet](https://github.com/SheepTAO/MSVTNet/tree/c3fa7fd7e0acc13ebf85352fe583dd4e14f85d34) | Training uses 0.6 main CE + 0.4 times the sum of branch CEs and one recombined example per training example. |
| `ctnet` | [CTNet](https://github.com/snailpt/CTNet/tree/fb83814abc55bafaea6e71cc18475bf331c8d28b) | Class definitions from the authors' executable notebook, two heads and six layers; three recombined examples per training example. |
| `tcformer` | [TCFormer](https://github.com/Altaheri/TCFormer) | Released convolution/transformer/TCN backbone and model settings, with one recombined example per training example. |

## Preparing author code

Ten baselines are available immediately after installing the Python requirements.
For the other five, run this from the project root to download the original
model definitions into your local user cache.

```sh
python -m synclagnet.baselines.prepare all
```

Use a single ID or several space-separated IDs to fetch only what you need.
The supported choices are `darnnet`, `drfnet`, `deformer`, `msvtnet` and
`ctnet`. The command verifies each source against [sources.json](sources.json).
Set `SYNCLAGNET_SOURCE_CACHE` to change the cache location. For an offline
installation, provide local checkouts or exported files under
`<source-root>/<model ID>/<original path>` and use
`python -m synclagnet.baselines.prepare all --source-root <source-root>`.
Temporal log-power guards and CTNet's device/input adapters are applied in
memory to the verified sources.

## Attribution

Preserve the upstream notices with copies of the corresponding methods.
[EEGNet](licenses/EEGNet.txt), [EEG-Conformer](licenses/EEG-Conformer.txt),
[FBCNet](licenses/FBCNet.txt), [IFNet](licenses/IFNet.txt) and
[TCFormer](tcformer/LICENSE) have license texts in this folder. The linked
author repositories describe the terms for separately obtained sources,
including [EEG-Deformer's CBCR terms](https://github.com/yi-ding-cs/EEG-Deformer/tree/47df1c4d8ce375ae21117f84e81e969041d907f6#cbcr-license).
The Table II settings listed above are specific to the cross-session identity
experiment. Cite the respective architecture papers when using the baselines.
