"""IMS: file count and timestamp span of each test against the deposit's readme.

IMS file names are timestamps (`2004.03.04.09.27.46`), so the recorded span of each test is
read from the names alone, without opening a file. The readme shipped with the deposit
("Readme Document for IMS Bearing Data.pdf") states for each test a recording duration, a file
count and a 10-minute recording interval:

  test 1  October 22, 2003 12:06:24 to November 25, 2003 23:39:56   2,156 files
  test 2  February 12, 2004 10:32:39 to February 19, 2004 06:22:39    984 files
  test 3  March 4, 2004 09:27:46 to April 4, 2004 19:01:57          4,448 files

Those values are fixed below. With `--readme PDF` (needs the optional package `pypdf`) the
dates are parsed from the readme instead, per test section, as a cross-check. As in the
analysis behind the paper, the documented end is taken at day resolution and inclusive of the
stated last day, so a file counts as past the end only if it was written after midnight
following that day. Tests 1 and 2 act as controls.

    python -m checks.ims_filecount DIR [--readme PDF] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from extraction.ims import TESTS, test_dir

DOCUMENTED_FILES = {"1st_test": 2156, "2nd_test": 984, "3rd_test": 4448}
DOCUMENTED_SPAN = {"1st_test": ("2003-10-22", "2003-11-25"),
                   "2nd_test": ("2004-02-12", "2004-02-19"),
                   "3rd_test": ("2004-03-04", "2004-04-04")}
TS_RE = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})\.(\d{2})\.(\d{2})\.(\d{2})$")
MONTHS = ("January February March April May June July August September October "
          "November December").split()


def spans_from_readme(pdf):
    """Per-test (first date, last date) parsed from the readme text, or {} if unreadable."""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("  pypdf is not installed; using the documented dates fixed in this script")
        return {}
    text = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(pdf)).pages)
    date_pat = re.compile(r"(" + "|".join(MONTHS) + r")\s+(\d{1,2})\s*,?\s*(20\d\d)", re.I)
    section, found = None, {k: [] for k in DOCUMENTED_SPAN}
    for line in text.split("\n"):
        m_sec = re.search(r"set\s*(?:no\.?\s*)?([123])|([123])(?:st|nd|rd)[_\s]*test", line, re.I)
        if m_sec:
            n = m_sec.group(1) or m_sec.group(2)
            section = {"1": "1st_test", "2": "2nd_test", "3": "3rd_test"}[n]
        for m in date_pat.finditer(line):
            mo = MONTHS.index(m.group(1).capitalize()) + 1
            if section:
                found[section].append(pd.Timestamp(int(m.group(3)), mo, int(m.group(2))))
    return {k: (str(min(v).date()), str(max(v).date())) for k, v in found.items() if v}


def forensics(root, spans, source):
    rows = []
    for name in TESTS:
        d = test_dir(root, name)
        if d is None:
            print(f"  {name}: not found under {root}")
            continue
        ts = pd.Series(sorted(pd.Timestamp(*(int(x) for x in TS_RE.match(f.name).groups()))
                              for f in d.iterdir() if f.is_file() and TS_RE.match(f.name)))
        gaps = ts.diff().dropna().dt.total_seconds() / 60.0
        lo_s, hi_s = spans[name]
        end = pd.Timestamp(hi_s) + pd.Timedelta(days=1)     # inclusive of the stated last day
        start = pd.Timestamp(lo_s)
        rows.append({
            "test": name, "path": str(d.relative_to(root)),
            "n_files": len(ts), "documented_files": DOCUMENTED_FILES[name],
            "first": ts.iloc[0], "last": ts.iloc[-1],
            "span_days": round((ts.iloc[-1] - ts.iloc[0]).total_seconds() / 86400, 2),
            "median_gap_min": round(float(gaps.median()), 2),
            "gap_p95_min": round(float(gaps.quantile(0.95)), 2),
            "n_gaps_over_1h": int((gaps > 60).sum()),
            "doc_start": lo_s, "doc_end": hi_s, "doc_source": source.get(name, "fixed"),
            "n_before_doc_start": int((ts < start).sum()),
            "n_after_doc_end": int((ts > end).sum()),
            "n_within_doc_span": int(((ts >= start) & (ts <= end)).sum()),
            "days_past_doc_end": round(float((ts.iloc[-1] - end).total_seconds() / 86400), 2)})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description="IMS: file counts and timestamp spans per test")
    p.add_argument("directory", help="local folder holding 1st_test, 2nd_test, 3rd_test")
    p.add_argument("--readme", default=None, help="the deposit's readme PDF (optional)")
    p.add_argument("--csv", default=None, help="optional CSV file for the per-test table")
    a = p.parse_args(argv)
    root = Path(a.directory)
    spans, source = dict(DOCUMENTED_SPAN), {}
    if a.readme:
        parsed = spans_from_readme(a.readme)
        for k, v in parsed.items():
            if v != spans[k]:
                print(f"  {k}: readme gives {v}, fixed value is {spans[k]}; using the readme")
            spans[k], source[k] = v, "readme"
    fx = forensics(root, spans, source)
    if a.csv:
        fx.to_csv(a.csv, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(fx.to_string(index=False))
    for _, r in fx.iterrows():
        print(f"\n{r.test}: documented {r.documented_files:,} files, {r.doc_start} to "
              f"{r.doc_end}; measured {r.n_files:,} files, {r['first']} to {r['last']} "
              f"({r.span_days:.2f} days, median interval {r.median_gap_min:.1f} min)")
        if r.n_files == r.documented_files:
            print("   file count matches the documentation (control)")
            continue
        print(f"   {r.n_files - r.documented_files:+,} files; before the documented start "
              f"{r.n_before_doc_start:,}, after the documented end {r.n_after_doc_end:,}, "
              f"within {r.n_within_doc_span:,}")
        if r.n_after_doc_end > 0 and r.n_before_doc_start == 0:
            print(f"   the record runs {r.days_past_doc_end:.1f} days past the documented end "
                  f"at a median interval of {r.median_gap_min:.1f} min")
        elif r.n_within_doc_span == r.n_files:
            print("   every file lies inside the documented span; the documented count is "
                  "what disagrees")
        else:
            print("   files fall outside the documented span at both ends, or the interval "
                  "is irregular; inspect the table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
