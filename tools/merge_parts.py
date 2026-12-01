#!/usr/bin/env python3
"""Rebuild ONE merged, Excel-safe CSV from the finished part files of a --chunk-rows run.

  python tools/merge_parts.py --stem "results\\Output-110130" --xlsx    one merged Excel file, SAME colours/format as the parts
  python tools/merge_parts.py --stem "results\\Output-110130"           one merged Excel-safe CSV (no colours: CSV cannot hold them)
                              [--out "results\\Output-110130_merged.xlsx"]  (reads results\\Output-110130_part001.xlsx, _part002.xlsx ...)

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
    ap.add_argument("--out", help="merged file to write (default <stem>_merged.xlsx or .csv)")
    ap.add_argument("--xlsx", action="store_true", help="write ONE merged .xlsx with the same colours, widths and filters as the part files")
    a = ap.parse_args()
    stem = a.stem[:-5] if a.stem.lower().endswith(".xlsx") else a.stem
    parts = sorted(glob.glob(stem + "_part*.xlsx"))
    if not parts:
        sys.exit(f"no part files found for {stem}_part*.xlsx")
    if a.xlsx:
        import report
        import run_qc
        out = a.out or stem + "_merged.xlsx"
        frames = []
        for p in parts:
            # no dtype: numbers stay numbers, text stays text (a PO ID is a text cell, so it keeps its leading 0 and all digits)
            frames.append(pd.read_excel(p, keep_default_na=False))
            print(f"{os.path.basename(p)}: {len(frames[-1]):,} rows")
        df = pd.concat(frames, ignore_index=True)
        # importing run_qc sets report.AI_COLS: the same column colour families as the part files (QC green, original blue)
        assert report.AI_COLS, "colour columns not set"
        who = report.write_xlsx(df, out)
        print(f"wrote {out} ({len(df):,} rows, writer: {who})")
        return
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
