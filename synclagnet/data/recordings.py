"""Locate the original recordings in paper order and read one recording at a time."""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat


COG_TASKS = ("zeroBACK", "oneBACK", "twoBACK", "RS_Beg_EC", "RS_Beg_EO",
             "RS_End_Ec", "RS_End_EO")
CMX7_TASKS = ("mentalarithmetic", "nback", "motorimagery", "passivemotor",
              "activemotor", "nbackarithmetic", "full")


@dataclass(frozen=True)
class Recording:
    path: Path
    label: int
    task: int
    segments: int


def m3cv_files(root, session, labels, expected):
    package, usage = {"s1": ("Enrollment", 1), "s2": ("Calibration", 2)}[session]
    records = []
    epoch_hash = hashlib.sha256()
    with (root / f"{package}_Info.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            subject = row["SubjectID"].strip()
            if int(row["Usage"]) != usage or subject not in labels:
                continue
            epoch = row["EpochID"].strip()
            epoch_hash.update((epoch + "\n").encode())
            records.append(Recording(root / package / f"{epoch}.mat", labels[subject],
                                     int(row["Task"]), 1))
    if epoch_hash.hexdigest() != expected["epoch_order_sha256"]:
        raise ValueError(f"The {package} metadata has a different selection or row order "
                         "from the paper release. Use the unmodified competition CSV.")
    return records


def acams_files(root, session, labels):
    folder = root / {"s1": "session1", "s2": "session2"}[session]
    counts = (30, 45, 45, 45, 30)
    records = [
        Recording(folder / f"s{int(subject[3:])}_{task+1}.mat", label, task, n)
        for subject, label in labels.items() for task, n in enumerate(counts)
    ]
    return sorted(records, key=lambda record: record.path.name)


def bids_files(root, dataset, session, labels):
    """Use the exact task recording list, including missing sessions and task blocks."""
    records = []
    with Path(__file__).with_name("recordings.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["dataset"] != dataset or row["session"] != session:
                continue
            subject, task = row["subject"], row["task"]
            number = int(subject[3:])
            if dataset == "cog":
                bids = f"sub-{number:02d}"
                folder = root / bids
                if (folder / bids).is_dir():
                    folder = folder / bids
                directory = folder / f"ses-{session.upper()}" / "eeg"
                # The dataset has both 'Ec' and 'EC' suffix spellings.
                matches = [p for p in directory.glob("*.set") if p.stem.lower() == task.lower()]
                if len(matches) != 1:
                    raise FileNotFoundError(f"Expected one {task}.set in {directory}")
                path = matches[0]
                task_id = COG_TASKS.index(task)
            else:
                bids = f"sub-{number:03d}"
                ses = f"ses-0{session[1:]}"
                path = root / bids / ses / "eeg" / f"{bids}_{ses}_task-{task}_eeg.edf"
                task_id = CMX7_TASKS.index(task)
            records.append(Recording(path, labels[subject], task_id, int(row["segments"])))
    return records


def session_files(dataset, root, session, cohort):
    labels = {subject: i for i, subject in enumerate(cohort["subjects"])}
    expected = cohort["sessions"][session]
    if dataset == "m3cv":
        records = m3cv_files(root, session, labels, expected)
    elif dataset == "acams":
        records = acams_files(root, session, labels)
    else:
        records = bids_files(root, dataset, session, labels)
    identity = np.repeat([r.label for r in records], [r.segments for r in records])
    tasks = np.repeat([r.task for r in records], [r.segments for r in records])
    pairs = np.stack((identity, tasks), axis=1).astype("<i8")
    if (len(pairs) != expected["segments"] or
            hashlib.sha256(pairs.tobytes()).hexdigest() != expected["label_order_sha256"]):
        raise ValueError(f"{dataset}/{session}: label or task order differs from the paper.")
    for record in records:
        if not record.path.is_file():
            raise FileNotFoundError(record.path)
    return records, identity.astype(np.int64), tasks.astype(np.int64)


def read_epochs(dataset, record, cohort):
    """Yield nonoverlapping four-second windows, dropping the tail of each recording."""
    path = record.path
    names = cohort["channel_names"]
    sfreq = cohort["sfreq"]
    samples = 4 * sfreq
    if dataset in {"m3cv", "acams"}:
        key = "epoch_data" if dataset == "m3cv" else "eeg"
        data = np.asarray(loadmat(path, variable_names=[key])[key], dtype=np.float32)
        if dataset == "m3cv":
            data = data[:64]
            if data.shape != (64, samples):
                raise ValueError(f"{path}: expected a 4-second M3CV epoch, got {data.shape}")
    else:
        reader = mne.io.read_raw_eeglab if dataset == "cog" else mne.io.read_raw_edf
        with reader(path, preload=True, verbose="ERROR") as raw:
            if raw.info["sfreq"] != sfreq:
                raw.resample(sfreq, verbose=False)
            matched = {name.upper(): i for i, name in enumerate(raw.ch_names)}
            picks = [matched[name.upper()] for name in names]
            data = raw.get_data(picks=picks).astype(np.float32)
    if data.ndim != 2 or data.shape[0] != len(names):
        raise ValueError(f"{path}: expected {len(names)} channels, got {data.shape}")
    count = data.shape[1] // samples
    if count != record.segments:
        raise ValueError(f"{path}: expected {record.segments} complete windows, found {count}")
    for i in range(count):
        yield data[:, i * samples:(i + 1) * samples]
