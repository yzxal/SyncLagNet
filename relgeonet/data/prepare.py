"""Build the paper inputs locally from separately acquired EEG recordings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare(dataset, raw_root, out, representation):
    import numpy as np
    from .recordings import read_epochs, session_files
    from .signal import BANDS, band_input, common_reference

    cohort = json.loads(Path(__file__).with_name("cohorts.json").read_text(encoding="utf-8"))[dataset]
    raw_root, out = Path(raw_root).resolve(), Path(out).resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory. {out} already exists.")
    bands = BANDS[representation]
    shape = (len(cohort["channel_names"]), 4 * cohort["sfreq"])
    if representation != "single":
        shape = (len(bands), *shape)
    sessions = {key: session_files(dataset, raw_root, key, cohort) for key in cohort["sessions"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish a completed directory together so a failed run leaves no usable partial cache.
    with TemporaryDirectory(prefix=".prepare-", dir=out.parent) as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        for key, (records, identity, tasks) in sessions.items():
            tag = "train" if key == "s1" else f"test_{key}"
            total = len(identity)
            array = np.lib.format.open_memmap(stage / f"X_{tag}.npy", mode="w+",
                                              dtype=np.float32, shape=(total, *shape))
            row = 0
            print(f"{dataset} {key}: {total} windows", flush=True)
            try:
                for record in records:
                    for epoch in read_epochs(dataset, record, cohort):
                        array[row] = band_input(common_reference(epoch), cohort["sfreq"], representation)
                        row += 1
                        if row % 500 == 0:
                            print(f"  {row}/{total}", flush=True)
                if row != total:
                    raise ValueError(f"{key}: wrote {row} windows, expected {total}.")
                array.flush()
            finally:
                del array
            np.save(stage / f"y_{tag}_identity.npy", identity)
            np.save(stage / f"y_{tag}_task.npy", tasks)
        meta = {
            "dataset": dataset,
            "representation": representation,
            "sfreq": cohort["sfreq"],
            "channel_names": cohort["channel_names"],
            "subject_to_label": {name: i for i, name in enumerate(cohort["subjects"])},
            "n_subjects": len(cohort["subjects"]),
            "frequency_bands_hz": bands,
            "sessions": cohort["sessions"],
        }
        (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    print(f"Saved {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["m3cv", "acams", "cog", "cmx7"])
    parser.add_argument("--representation", default="multiband", choices=["multiband", "single", "ifnet2band"])
    parser.add_argument("--raw-root", type=Path, required=True, help="Directory with the original recordings")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this representation")
    args = parser.parse_args()
    prepare(args.dataset, args.raw_root, args.out, args.representation)


if __name__ == "__main__":
    main()
