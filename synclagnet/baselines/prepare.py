"""Cache the original authors' source files for selected comparison methods."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .external import cache_path, manifest, validate


def main():
    sources = manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=[*sources, "all"])
    parser.add_argument(
        "--source-root",
        type=Path,
        help="Read existing clones from SOURCE_ROOT/<model>/<upstream path>.",
    )
    args = parser.parse_args()
    for name in sources if "all" in args.models else args.models:
        entry = sources[name]
        for role, spec in entry["files"].items():
            path = cache_path(name, entry["revision"], role)
            if path.exists():
                validate(path.read_bytes(), spec)
                print(f"{name}: {spec['path']} already verified")
                continue
            if args.source_root:
                raw = (args.source_root / name / spec["path"]).read_bytes()
            else:
                url = f"https://raw.githubusercontent.com/{entry['repository']}/{entry['revision']}/{spec['path']}"
                with urlopen(url, timeout=60) as response:
                    raw = response.read()
            validate(raw, spec)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                temporary = Path(f.name)
                try:
                    f.write(raw)
                except BaseException:
                    f.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"{name}: verified {spec['path']}")


if __name__ == "__main__":
    main()
