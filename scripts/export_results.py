"""Archive / restore the raw run results (results/*.json, *.csv) so they can live in git without patient identifiers.

    python scripts/export_results.py export     results/*.json -> results_archive/*.json.gz  (the `assignment` lists, which hold
                                                 patient ids, are removed; nothing else is changed)
    python scripts/export_results.py restore    results_archive/*.json.gz -> results/*.json   (without the assignment lists)
Logs (*.log) are not archived. `.gitignore` excludes *.csv, so the small CSVs are copied into the archive as .csv.gz.
"""
import gzip
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "results", ROOT / "results_archive"


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "assignment"}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def export():
    DST.mkdir(exist_ok=True)
    n = 0
    for p in sorted(SRC.glob("*.json")):
        with gzip.open(DST / (p.name + ".gz"), "wt", compresslevel=9) as f:
            json.dump(strip(json.load(open(p))), f, separators=(",", ":"))
        n += 1
    for p in sorted(SRC.glob("*.csv")):
        with open(p, "rb") as a, gzip.open(DST / (p.name + ".gz"), "wb", compresslevel=9) as b:
            shutil.copyfileobj(a, b)
        n += 1
    print(f"archived {n} files to {DST} ({sum(f.stat().st_size for f in DST.glob('*')) / 1e6:.1f} MB)")


def restore():
    SRC.mkdir(exist_ok=True)
    for p in sorted(DST.glob("*.gz")):
        out = SRC / p.name[:-3]
        with gzip.open(p, "rb") as a, open(out, "wb") as b:
            shutil.copyfileobj(a, b)
    print(f"restored into {SRC}")


if __name__ == "__main__":
    {"export": export, "restore": restore}[sys.argv[1] if len(sys.argv) > 1 else "export"]()
