#!/usr/bin/env python3
"""Check that the merged Excel holds exactly what the part files hold: same number of rows, and every cell equal.
Prints per file: data rows and how many cells are filled in a few key columns (no filter involved, unlike Excel's status bar).

  python tools\\compare_parts_merged.py --stem "results\\Output-110130" --merged "results\\Output-110130_final.xlsx"
"""
import argparse
import glob
import itertools
import sys

from openpyxl import load_workbook

KEY = ("QC Verdict", "Form No", "PO ID (Form)", "Date of survey (as per Geo Tagged Image)", "Farmer Photo (Yes/No)")


def rows_of(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    for r in ws.iter_rows(values_only=True):
        yield r
    wb.close()


def norm(v):
    if v is None or v == "":
        return ""
    if isinstance(v, float) and v == int(v):
        v = int(v)
    return str(v)


def summarize(path):
    it = rows_of(path)
    head = [str(h or "") for h in next(it)]
    idx = {k: head.index(k) for k in KEY if k in head}
    n, filled = 0, {k: 0 for k in idx}
    for r in it:
        n += 1
        for k, j in idx.items():
            if j < len(r) and norm(r[j]) != "":
                filled[k] += 1
    return head, n, filled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True, help="output path of the run without _partNNN, e.g. results\\Output-110130")
    ap.add_argument("--merged", required=True, help="the merged .xlsx to check")
    a = ap.parse_args()
    stem = a.stem[:-5] if a.stem.lower().endswith(".xlsx") else a.stem
    parts = sorted(glob.glob(stem + "_part[0-9][0-9][0-9].xlsx"))
    if not parts:
        sys.exit("no part files found")
    tot_n, tot_f, head0 = 0, {}, None
    print(f"{'file':44s} {'rows':>9s}  " + "  ".join(f"{k[:14]:>14s}" for k in KEY))
    for p in parts:
        head, n, f = summarize(p)
        head0 = head0 or head
        tot_n += n
        for k, v in f.items():
            tot_f[k] = tot_f.get(k, 0) + v
        print(f"{p.split(chr(92))[-1][:44]:44s} {n:9,d}  " + "  ".join(f"{f.get(k, 0):14,d}" for k in KEY))
    mh, mn, mf = summarize(a.merged)
    print(f"{'ALL PARTS TOGETHER':44s} {tot_n:9,d}  " + "  ".join(f"{tot_f.get(k, 0):14,d}" for k in KEY))
    print(f"{a.merged.split(chr(92))[-1][:44]:44s} {mn:9,d}  " + "  ".join(f"{mf.get(k, 0):14,d}" for k in KEY))
    ok = tot_n == mn and all(tot_f.get(k, 0) == mf.get(k, 0) for k in KEY) and head0 == mh
    print("\nrows and filled-cell counts equal:", ok, "| same column headers:", head0 == mh)
    # cell by cell
    pit = itertools.chain.from_iterable(itertools.islice(rows_of(p), 1, None) for p in parts)
    mit = itertools.islice(rows_of(a.merged), 1, None)
    bad, n = [], 0
    for pr, mr in itertools.zip_longest(pit, mit):
        n += 1
        if pr is None or mr is None:
            bad.append((n, "row missing in " + ("the parts" if pr is None else "the merged file")))
            break
        L = max(len(pr), len(mr))
        for j in range(L):
            x = norm(pr[j]) if j < len(pr) else ""
            y = norm(mr[j]) if j < len(mr) else ""
            if x != y:
                bad.append((n, f"column {mh[j] if j < len(mh) else j}: part {x[:40]!r} vs merged {y[:40]!r}"))
                break
        if len(bad) >= 5:
            break
    print(f"cell-by-cell: {n:,} rows compared, {'ALL CELLS IDENTICAL' if not bad else 'DIFFERENCES FOUND'}")
    for r, msg in bad:
        print("  row", r, msg)


if __name__ == "__main__":
    main()
