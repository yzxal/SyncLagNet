"""Train the main model, a baseline or an ablation on the frozen S1 split."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, Subset, TensorDataset

from synclagnet.protocol import DATASETS, SETTINGS, load_session, make_model, model_spec, select_device, split_indices


def run_epoch(model, loader, device, *, recipe=None, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = num_samples = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                if recipe is not None:
                    x, y = recipe.augment(x, y)
                    recipe.zero_grad()
                optimizer.zero_grad(set_to_none=True)
            if recipe is None:
                logits, embedding = model(x)
                loss = cross_entropy(logits, y)
                if training:
                    loss = loss + model.auxiliary_loss(embedding, y)
            else:
                output = model(x)
                loss = recipe.loss(output, y) if training else cross_entropy(output["logits"], y)
            if training:
                loss.backward()
                optimizer.step()
                if recipe is not None:
                    recipe.step()
            loss_sum += loss.item() * len(y)
            num_samples += len(y)
    value = loss_sum / num_samples
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite loss. Check input units and preprocessing.")
    return value


def train(dataset, name, seed, directory, output_dir, device, epochs):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    family, view = model_spec(name)
    x, y = load_session(directory, dataset, "s1", view)
    tr, va = split_indices(dataset, seed)
    model = make_model(name, dataset).to(device)
    recipe = None
    if family == "baseline":
        from synclagnet.baselines import make_training_recipe
        recipe = make_training_recipe(name, model, x, y, tr)
    windows = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    options = dict(batch_size=SETTINGS["batch_size"], pin_memory=device.type == "cuda")
    train_loader = DataLoader(Subset(windows, tr.tolist()), shuffle=True, **options,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(Subset(windows, va.tolist()), shuffle=False, **options)
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS["learning_rate"],
                                 weight_decay=SETTINGS["weight_decay"])
    run_dir = output_dir / dataset / name / f"seed-{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    best, best_epoch = float("inf"), 0
    with (run_dir / "history.jsonl").open("x", encoding="utf-8") as history:
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(model, train_loader, device, recipe=recipe, optimizer=optimizer)
            val_loss = run_epoch(model, val_loader, device, recipe=recipe)
            record = {"epoch": epoch, "train_loss": train_loss, "val_ce": val_loss}
            print(f"{dataset}/{name}/{seed} {json.dumps(record)}", flush=True)
            history.write(json.dumps(record) + "\n")
            history.flush()
            if val_loss < best:
                best, best_epoch = val_loss, epoch
                checkpoint = dict(dataset=dataset, model=name, seed=seed, best_epoch=epoch,
                                  val_ce=val_loss, state_dict=model.state_dict())
                torch.save(checkpoint, run_dir / "best.pt.tmp")
                os.replace(run_dir / "best.pt.tmp", run_dir / "best.pt")
            elif epoch - best_epoch >= SETTINGS["patience"]:
                break
    print(f"Best checkpoint: {run_dir / 'best.pt'} (epoch {best_epoch})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="Prepared directory for this model's representation")
    p.add_argument("--model", default="full", help="Paper model identifier (listed in README)")
    p.add_argument("--seeds", type=int, nargs="+", choices=SETTINGS["seeds"], default=[42])
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--epochs", type=int, default=SETTINGS["epochs"], help="Default 200; use 1 for a pipeline check")
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("--seeds contains a duplicate")
    device = select_device(args.device)
    torch.set_num_threads(4)
    for seed in args.seeds:
        train(args.dataset, args.model, seed, args.data_dir, args.out, device, args.epochs)


if __name__ == "__main__":
    main()
