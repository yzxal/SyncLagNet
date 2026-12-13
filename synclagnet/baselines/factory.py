"""Build the paper's comparison models with the correct input geometry."""

from .conformer import EEGConformer
from .darnnet import DARNNet
from .deepconvnet import DeepConvNet
from .drfnet import DRFNet
from .eegnet import EEGNet
from .fbcnet import FBCNet
from .fbmsnet import FBMSNet
from .ifnet import IFNet
from .mcgpnet import MCGPNet
from .recent import RecentModel
from .shallowconvnet import ShallowConvNet
from .spdcnn import SPDCNN


_MODELS = {
    "eegnet": EEGNet,
    "deepconvnet": DeepConvNet,
    "shallowconvnet": ShallowConvNet,
    "darnnet": DARNNet,
    "drfnet": DRFNet,
    "mcgpnet": MCGPNet,
    "conformer": EEGConformer,
    "ifnet": IFNet,
    "fbcnet": FBCNet,
    "fbmsnet": FBMSNet,
    "spdcnn": SPDCNN,
}
_RECENT = ("deformer", "msvtnet", "ctnet", "tcformer")
BASELINES = (*_MODELS, *_RECENT)


def input_view(name):
    if name not in BASELINES:
        raise ValueError(f"Unknown comparison method: {name}")
    if name == "ifnet":
        return "ifnet"
    if name in ("fbcnet", "fbmsnet", "spdcnn"):
        return "multiband"
    return "single"


def build_baseline(name, n_channels, n_times, n_classes, sampling_rate):
    """Return a classifier exposing both logits and pre-classifier features."""
    if name in _RECENT:
        return RecentModel(name, n_channels, n_times, n_classes, sampling_rate)
    if name not in _MODELS:
        raise ValueError(f"Unknown comparison method: {name}")
    options = {}
    if name in ("eegnet", "darnnet", "drfnet", "mcgpnet"):
        options["fs"] = sampling_rate
    if name == "mcgpnet":
        options["aux_loss_weight"] = 0.5
    if name == "ifnet":
        options["patch_size"] = sampling_rate // 2
    return _MODELS[name](n_channels, n_times, n_classes, **options)
