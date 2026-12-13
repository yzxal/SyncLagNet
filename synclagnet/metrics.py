"""S1 prototype enrollment and offline cross-session identification and verification."""

import numpy as np
import torch
from sklearn.metrics import roc_curve


def _normalize_rows(values):
    return values / (np.linalg.norm(values, axis=1, keepdims=True) + 1e-8)


@torch.no_grad()
def _features(model, family, samples, device, batch_size):
    if len(samples) == 0 or batch_size < 1:
        raise ValueError("Feature extraction requires nonempty samples and a positive batch size")
    features = []
    for start in range(0, len(samples), batch_size):
        batch = np.require(samples[start:start + batch_size], dtype=np.float32, requirements=["C", "W"])
        output = model(torch.from_numpy(batch).to(device, non_blocking=True))
        embedding = output[1] if family == "synclagnet" else output["features"]
        features.append(embedding.detach().cpu().numpy())
    matrix = np.concatenate(features, axis=0)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("The encoder produced invalid embeddings")
    return matrix.astype(np.float64, copy=False)


def evaluate_scores(model, family, gallery_x, gallery_y, query_sessions, device, batch_size=64):
    """Average all S1 embeddings by identity, then evaluate each query session separately.

    Inputs are already-preprocessed arrays. Query sessions map names to (X, identity)
    pairs. Each probe contributes one genuine score and one impostor score for every
    other enrolled identity. Reported values are percentages.
    """
    model.eval()
    gallery_y = np.asarray(gallery_y).ravel()
    identities, gallery_indices, counts = np.unique(gallery_y, return_inverse=True, return_counts=True)
    if len(gallery_y) != len(gallery_x) or len(identities) < 2:
        raise ValueError("Enrollment requires matching labels and samples for at least two identities")
    gallery_features = _features(model, family, gallery_x, device, batch_size)
    prototypes = np.zeros((len(identities), gallery_features.shape[1]), dtype=np.float64)
    np.add.at(prototypes, gallery_indices, gallery_features)
    prototypes = _normalize_rows(prototypes / counts[:, None])
    if np.any(np.linalg.norm(prototypes, axis=1) == 0):
        raise ValueError("At least one enrolled identity has a zero-norm prototype")

    # The frozen scoring code normalizes the stored prototypes again for cosine matching.
    prototypes = _normalize_rows(prototypes)
    results = {}
    for name, (samples, labels) in query_sessions.items():
        labels = np.asarray(labels).ravel()
        if len(labels) != len(samples) or not np.isin(labels, identities).all():
            raise ValueError(f"Query session {name} has missing or unenrolled identities")
        columns = np.searchsorted(identities, labels)
        features = _features(model, family, samples, device, batch_size)
        scores = _normalize_rows(features) @ prototypes.T
        correct = scores.argmax(axis=1) == columns
        genuine_mask = np.zeros(scores.shape, dtype=bool)
        genuine_mask[np.arange(len(columns)), columns] = True
        binary_scores = np.concatenate([scores[genuine_mask], scores[~genuine_mask]])
        truth = np.concatenate([np.ones(len(columns), dtype=np.int8),
                                np.zeros(scores.size - len(columns), dtype=np.int8)])
        fpr, tpr, _ = roc_curve(truth, binary_scores)
        fnr = 1.0 - tpr
        equal_index = np.nanargmin(np.abs(fnr - fpr))
        results[name] = {
            "rank1_percent": float(100 * correct.mean()),
            "eer_percent": float(100 * ((fpr[equal_index] + fnr[equal_index]) / 2.0)),
            "frr_at_far_1_percent": float(100 * np.interp(0.01, fpr, fnr)),
            "n_queries": len(columns),
        }
    return results
