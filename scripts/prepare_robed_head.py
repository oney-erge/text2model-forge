"""Retrieve the two pinned CC0 MakeHuman data files used by the robed preview."""

import argparse
from pathlib import Path
from urllib.request import urlopen

from text2model_forge.asset_language.robed import FILES, REVISION, check_file


def prepare(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    for name, (path, _) in FILES.items():
        dest = root / name
        if dest.exists():
            check_file(name, dest.read_bytes())
            continue
        url = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{REVISION}/makehuman/data/{path}"
        with urlopen(url, timeout=50) as response:
            data = response.read()
        check_file(name, data)
        with dest.open("xb") as output:
            output.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
