#!/usr/bin/env python3
"""Show how the docket / PO-ID style columns are really stored in Excel files: TEXT (safe) or NUMBER (Excel then shows
4.01063E+16, drops the leading 0 and keeps only 15 digits).

  python tools\\check_docket_cells.py "Input\\file.xlsx" "results\\Output-110130_part001.xlsx" "results\\Output-110130_merged.xlsx"
"""
import sys

from openpyxl import load_workbook

KEYS = ("docket", "application", "po id", "po_id")


def check(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = ws.iter_rows(min_row=1, max_row=4)
    head = [str(c.value or "") for c in next(rows)]
    body = [list(r) for r in rows]
    print(f"\n{path}   (sheet '{ws.title}')")
    found = False
    for j, name in enumerate(head):
        if any(k in name.lower() for k in KEYS):
            found = True
            for i, r in enumerate(body[:3], 2):
                c = r[j] if j < len(r) else None
                if c is None or c.value is None:
                    continue
                kind = "TEXT (safe)" if c.data_type == "s" else f"NUMBER <-- Excel shows it as 4.01E+16 ({type(c.value).__name__})"
                print(f"  {name:28s} row {i}: {kind:70s} value {c.value!r}")
    if not found:
        print("  no docket / application / PO ID column found")
    wb.close()


for p in sys.argv[1:]:
    try:
        check(p)
    except Exception as e:     # noqa: BLE001
        print(f"\n{p}: could not read ({type(e).__name__}: {e})")
