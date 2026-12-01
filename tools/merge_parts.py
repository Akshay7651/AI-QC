#!/usr/bin/env python3
"""Rebuild ONE merged, Excel-safe CSV from the finished part files of a --chunk-rows run.

  python tools/merge_parts.py --stem "results\\Output-110130"      (reads results\\Output-110130_part001.xlsx, _part002.xlsx ...)
                              [--out "results\\Output-110130_merged.csv"]

Long digit strings (PO ID, docket ...) are written as ="0401..." so Excel keeps them as text instead of showing 4.01E+16 and
dropping the leading 0 / the digits after the 15th. The part .xlsx files already hold real text cells; only CSV needs this.
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chunked  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True, help="output path used for the run, without _partNNN (a trailing .xlsx is fine)")
    ap.add_argument("--out", help="merged CSV to write (default <stem>_merged.csv)")
    a = ap.parse_args()
    stem = a.stem[:-5] if a.stem.lower().endswith(".xlsx") else a.stem
    parts = sorted(glob.glob(stem + "_part*.xlsx"))
    if not parts:
        sys.exit(f"no part files found for {stem}_part*.xlsx")
    out = a.out or stem + "_merged.csv"
    n = 0
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        for k, p in enumerate(parts):
            df = pd.read_excel(p, dtype=str, keep_default_na=False)
            chunked.excel_safe(df).to_csv(fh, header=(k == 0), index=False, lineterminator="\n")
            n += len(df)
            print(f"{os.path.basename(p)}: {len(df):,} rows")
    print(f"wrote {out} ({n:,} rows)")


if __name__ == "__main__":
    main()
