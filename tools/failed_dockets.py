#!/usr/bin/env python3
"""List the dockets whose form or photo part FAILED (not just "no link"), from the saved results of a run - and optionally
make exactly those dockets be processed again by the next `--resume`.

  python tools/failed_dockets.py                                   list only (read-only, safe while the run is going)
  python tools/failed_dockets.py --out results\\failed_dockets.csv  also write the list to a CSV

  # redo them (stop the run first - Ctrl+C - then run the same QC command again with --resume):
  python tools/failed_dockets.py --retry --input "Input\\file.xlsx" --output "results\\Output-110130.xlsx" --chunk-rows 20000

What counts as failed (the part's saved state):
  error      the program could not process it: the agent crashed / timed out twice on that docket, or the analysis raised an error
  not_found  the form/photo link exists in the Excel but the file could not be downloaded (portal error, or the photo was removed)
Not listed: "no_link" (the Excel simply has no link - nothing to retry).
The first crash/timeout of a docket is already retried automatically once; a docket is only listed here when that retry failed too.
"""
import argparse
import csv
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def load_failed(db_path, kinds):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=60)
    rows = []
    n = 0
    for key, js in con.execute("SELECT key, js FROM results WHERE done=1"):
        n += 1
        try:
            r = json.loads(js)
        except ValueError:
            continue
        for part in ("form", "photo"):
            d = r.get(part)
            if isinstance(d, dict) and d.get("_state") in kinds:
                rows.append({"docket": key, "part": part, "state": d.get("_state"), "detail": str(d.get("_error", ""))[:160],
                             "verdict": r.get("verdict", "")})
    con.close()
    return rows, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="output/checkpoint.sqlite", help="the run's result store (default output/checkpoint.sqlite)")
    ap.add_argument("--kinds", default="error,not_found", help="which failed states to list/retry (default error,not_found)")
    ap.add_argument("--out", help="also write the list to this CSV")
    ap.add_argument("--retry", action="store_true", help="mark the listed dockets to be redone by the next --resume (needs --input --output --chunk-rows)")
    ap.add_argument("--input")
    ap.add_argument("--output", help="the --output of the QC run, exactly as written there")
    ap.add_argument("--chunk-rows", type=int, default=0)
    ap.add_argument("--progress", default="output/progress.json")
    a = ap.parse_args()
    kinds = {k.strip() for k in a.kinds.split(",") if k.strip()}
    if not os.path.exists(a.checkpoint):
        sys.exit(f"result store not found: {a.checkpoint}  (run this from the project folder, or pass --checkpoint)")
    rows, n = load_failed(a.checkpoint, kinds)
    dockets = sorted({r["docket"] for r in rows})
    print(f"{n:,} finished rows in the store; {len(dockets):,} docket(s) with a failed form/photo part "
          f"({sum(r['state'] == 'error' for r in rows)} error, {sum(r['state'] == 'not_found' for r in rows)} not_found)")
    for r in rows[:30]:
        print(f"  {r['docket']}  {r['part']:5}  {r['state']:9}  {r['detail'][:90]}")
    if len(rows) > 30:
        print(f"  ... and {len(rows) - 30:,} more (use --out to get the full list)")
    if a.out and rows:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["docket", "part", "state", "detail", "verdict"])
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.out}")
    if not a.retry:
        return
    if not (a.input and a.output and a.chunk_rows):
        sys.exit("--retry needs --input, --output and --chunk-rows (the same values as the QC run)")
    if not dockets:
        print("nothing to retry")
        return
    try:                                   # never edit the store while a run is writing to it
        age = time.time() - os.path.getmtime(a.progress)
        if age < 20 and json.load(open(a.progress, encoding="utf-8")).get("status") == "Running":
            sys.exit("the QC run is still active - stop it first (Ctrl+C once, wait for the prompt), then run this again")
    except (OSError, ValueError):
        pass
    import ingestion
    import run_qc
    df = ingestion.load(a.input).reset_index(drop=True)
    keys = run_qc.make_keys(df)
    pos = {k: i for i, k in enumerate(keys)}
    out = str(a.output)
    stem = out[:-5] if out.lower().endswith(".xlsx") else out
    con = sqlite3.connect(a.checkpoint, timeout=60, isolation_level=None)
    parts = set()
    gone = 0
    for d in dockets:
        if d not in pos:
            print(f"  skipped {d}: not in the input file")
            continue
        con.execute("DELETE FROM results WHERE key=?", (d,))
        con.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, '1')", (f"redo:{d}",))    # the redone row is labelled "(Redone)"
        parts.add(pos[d] // a.chunk_rows)
        gone += 1
    for p in parts:                          # a finished part is never rewritten unless its 'done' marker is removed
        con.execute("DELETE FROM meta WHERE k=?", (f"part:{stem}:{p}",))
    con.close()
    print(f"{gone} docket(s) removed from the finished results; parts to rewrite: {sorted(p + 1 for p in parts)}")
    print("Now run the SAME QC command again with --resume: only these dockets are processed again.")


if __name__ == "__main__":
    main()
