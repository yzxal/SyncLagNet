"""Pinned upstream model sources used by five of the comparison methods.

Fetch only the selected model sources with `python -m synclagnet.baselines.prepare`.
Training resolves files from the local cache and checks the recorded hashes.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from types import ModuleType


def manifest():
    return json.loads(
        Path(__file__).with_name("sources.json").read_text(encoding="utf-8")
    )


def cache_path(name, revision, role):
    default = Path.home() / ".cache" / "synclagnet" / "sources"
    return (
        Path(os.environ.get("SYNCLAGNET_SOURCE_CACHE", default)) / name / revision / role
    )


def validate(raw, spec):
    if sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {spec['path']}")


def ctnet_classes(source):
    cells = json.loads(source)["cells"]
    code = next(
        "".join(c["source"])
        for c in cells
        if c["cell_type"] == "code" and "class EEGTransformer" in "".join(c["source"])
    )
    classes = [
        ast.get_source_segment(code, node)
        for node in ast.parse(code).body
        if isinstance(node, ast.ClassDef) and node.name != "ExP"
    ]
    imports = """import math
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
def numberClassChannel(x): return x
"""
    return imports + "\n\n".join(classes).replace(
        "self.encoding[:, :x.shape[1], :].cuda()",
        "self.encoding[:, :x.shape[1], :].to(x.device)",
    )


@lru_cache(maxsize=None)
def backbone(name, role):
    model_spec = manifest()[name]
    file_spec = model_spec["files"][role]
    path = cache_path(name, model_spec["revision"], role)
    if not path.is_file():
        raise FileNotFoundError(
            f"Install the {name} source with: python -m synclagnet.baselines.prepare {name}"
        )
    raw = path.read_bytes()
    validate(raw, file_spec)
    source = raw.decode("utf-8-sig")
    module = ModuleType(f"synclagnet_upstream_{name}_{role}")
    module.__file__ = str(path)
    if name == "ctnet":
        source = ctnet_classes(source)
    elif name == "drfnet" and role == "extractor":
        source = source.replace("import Module as md", "")
        module.md = backbone("drfnet", "network")
    elif name == "drfnet":
        source = source.replace(
            "torch.log(self.pooling(x.pow(2)))",
            "torch.log(self.pooling(x.pow(2)).clamp_min(1e-8))",
        )
    elif name == "deformer":
        source = source.replace(
            "torch.log(torch.mean(x.pow(2), dim=-1))",
            "torch.log(torch.mean(x.pow(2), dim=-1).clamp_min(1e-8))",
        )
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module
