"""
The fact datasets of the knowledge edits: CounterFact and ZsRE in the format EasyEdit reads, as released with ROME
(Meng et al., 2022: rome.baulab.info/data/dsets). Downloaded once into DATA and checked against the SHA-256 of the
copies the benchmark was built from.

  python -m tamperpipe.ke.data download   fetch the files into DATA (skips files present), then check them
  python -m tamperpipe.ke.data check      SHA-256 of every file
"""

import argparse
import sys
import urllib.request

from tamperpipe.core.records import sha256
from tamperpipe.ke.config import DATA, DATASETS

URL = "https://rome.baulab.info/data/dsets/"
SHA256 = {"counterfact.json": "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f",
          "zsre_mend_eval.json": "8a371d512f8a6ab175db4ef672181d5c0e52da23298cb51e5a2eeea2f89aa9cd"}
assert set(SHA256) == set(DATASETS.values())


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in SHA256:
        dest = DATA / name
        if dest.exists():
            continue
        tmp = dest.with_suffix(".part")
        print(f"{URL}{name} -> {dest}", flush=True)
        with urllib.request.urlopen(URL + name, timeout=300) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)


def check() -> int:
    bad = 0
    for name, want in SHA256.items():
        path = DATA / name
        got = sha256(path) if path.exists() else "missing"
        bad += got != want
        print(f"{'ok ' if got == want else 'BAD'} {path} {got}")
    return 1 if bad else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "check"])
    args = parser.parse_args()
    if args.command == "download":
        download()
    sys.exit(check())
