"""Download ds000117 files needed by the pipeline (EEG is inside the MEG .fif).

    python 00_download.py 01 02          # raw .fif + events.tsv of these participants
    python 00_download.py all --events   # only the events.tsv files (about 1 MB)

Each raw run is about 0.86 GB; one participant is about 5.2 GB, all 16 about 83 GB.
Files already present with the right size are skipped.
"""

import sys
import urllib.request

import config as C

S3 = "https://s3.amazonaws.com/openneuro.org/ds000117"


def fetch(path):
    rel = path.relative_to(C.BIDS_ROOT).as_posix()
    url = f"{S3}/{rel}"
    size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
               .headers["Content-Length"])
    if path.exists() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{rel}  ({size / 1e9:.2f} GB)")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    events_only = "--events" in sys.argv
    subs = C.SUBJECTS if args in ([], ["all"]) else [f"{int(a):02d}" for a in args]
    for s in subs:
        for r in C.RUNS:
            fetch(C.events_path(s, r))
            if not events_only:
                fetch(C.raw_path(s, r))
