"""Method-specific training losses and S1 training-window augmentations."""

import random

import numpy as np
import torch
import torch.nn.functional as F

from .center_loss import CenterLoss


class BaselineRecipe:
    def __init__(self, name, model, signals, labels, train_indices):
        self.name = name
        self.center = None
        self.center_optimizer = None
        self.repeats = {"conformer": 1, "ctnet": 3, "tcformer": 1, "msvtnet": 1}.get(
            name, 0
        )
        if self.repeats:
            self.signals = signals
            indices = np.asarray(train_indices, dtype=np.int64)
            train_labels = np.asarray(labels)[indices]
            self.classes = np.unique(train_labels)
            self.by_class = {
                label: indices[train_labels == label] for label in self.classes
            }
        if name == "fbmsnet":
            self.center = CenterLoss(model.n_classes, model.feature_dim).to(
                next(model.parameters()).device
            )
            self.center_optimizer = torch.optim.SGD(self.center.parameters(), lr=0.1)

    def augment(self, x, y):
        if self.name == "ifnet":
            views = []
            for _ in range(5):
                view = x.clone()
                for row in range(len(view)):
                    if random.random() > 0.5:
                        width = int(random.uniform(0.02, 1 / 3) * view.shape[-1])
                        start = random.randint(0, view.shape[-1] - width)
                        view[row, ..., start : start + width] = 0
                views.append(view)
            return torch.cat(views), y.repeat(5)
        if not self.repeats:
            return x, y

        views, targets = [x], [y]
        edges = np.linspace(0, x.shape[-1], 9, dtype=int)
        for _ in range(self.repeats):
            labels = np.resize(np.random.permutation(self.classes), len(x))
            np.random.shuffle(labels)
            rows = [
                np.random.choice(self.by_class[label], size=8, replace=True)
                for label in labels
            ]
            synthetic = np.empty(tuple(x.shape), dtype=np.float32)
            for row, sources in enumerate(rows):
                for source, a, b in zip(sources, edges[:-1], edges[1:]):
                    synthetic[row, ..., a:b] = self.signals[source, ..., a:b]
            views.append(torch.as_tensor(synthetic, device=x.device, dtype=x.dtype))
            targets.append(torch.as_tensor(labels, device=y.device, dtype=y.dtype))
        return torch.cat(views), torch.cat(targets)

    def loss(self, outputs, labels):
        loss = F.cross_entropy(outputs["logits"], labels)
        if self.name == "msvtnet":
            branches = sum(F.cross_entropy(z, labels) for z in outputs["branch_logits"])
            loss = 0.6 * loss + 0.4 * branches
        if "aux_loss" in outputs:
            loss = loss + outputs["aux_loss"]
        if self.center is not None:
            loss = loss + 0.0005 * self.center(labels, outputs["features"])
        return loss

    def zero_grad(self):
        if self.center_optimizer is not None:
            self.center_optimizer.zero_grad(set_to_none=True)

    def step(self):
        if self.center_optimizer is not None:
            self.center_optimizer.step()


def make_training_recipe(name, model, X_s1, y_s1, train_indices):
    """Create after model initialization and transfer to the training device."""
    return BaselineRecipe(name, model, X_s1, y_s1, train_indices)
