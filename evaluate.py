"""Register every S1 segment and score S2/S3 separately for each checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from synclagnet.metrics import evaluate_scores
from synclagnet.protocol import DATASETS, SETTINGS, load_session, make_model, model_spec, select_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, type=Path, help="Same representation used for training")
    p.add_argument("--checkpoint", type=Path, nargs="+", required=True,
                   help="One best.pt or a set of same-model checkpoints for different seeds")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    device = select_device(args.device)
    torch.set_num_threads(4)
    runs = {}
    cohort = None
    for path in args.checkpoint:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        dataset, name, seed = (payload[k] for k in ("dataset", "model", "seed"))
        if cohort is not None and (dataset, name) != cohort:
            p.error("Checkpoints must have the same dataset and model")
        if seed in runs:
            p.error(f"Duplicate seed {seed}")
        family, view = model_spec(name)
        model = make_model(name, dataset)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(device)
        if cohort is None:
            cohort = (dataset, name)
            gallery = load_session(args.data_dir, dataset, "s1", view)
            queries = {s: load_session(args.data_dir, dataset, s, view)
                       for s in DATASETS[dataset]["sessions"] if s != "s1"}
        runs[seed] = evaluate_scores(model, family, *gallery, queries, device,
                                     batch_size=SETTINGS["evaluation_batch_size"])
    means = {s: {k: float(np.mean([run[s][k] for run in runs.values()]))
                 for k in ("rank1_percent", "eer_percent", "frr_at_far_1_percent")}
             for s in queries}
    print(json.dumps(dict(dataset=dataset, model=name, by_seed=runs, mean_percent=means),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
