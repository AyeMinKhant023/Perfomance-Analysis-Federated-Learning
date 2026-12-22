#!/usr/bin/env python3
"""Keeps the result tables of the paper equal to the generated ones.

    python benchmarks/sync_paper.py PAPER.tex            # copy the generated rows into the paper
    python benchmarks/sync_paper.py PAPER.tex --check    # change nothing; list every difference

make_paper_outputs.py writes the rows of each table to results/paper/rows/<label>.tex. In the paper, the rows of the
table with that \\label (everything between its first \\midrule and its \\bottomrule) are replaced by them. Captions,
headers and the text stay as they are.

--check also looks up every value in results/paper/numbers.json, the numbers the text quotes, and lists those
that do not occur in the paper: values with a unit exactly as written, others by their digits. Not every value there is quoted, so read that list rather than count it.
"""
import argparse
import glob
import json
import os
import re
import sys

from run_experiments import OUT_DIR


def norm(line):
    """Compare rows without layout: whitespace, \\rev{} wrappers."""
    line = re.sub(r"\\rev\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", r"\1", line)
    return re.sub(r"\s+", " ", line).strip()


def table_span(tex, label):
    """Start and end of the rows of the table with this label."""
    i = tex.find("\\label{%s}" % label)
    if i < 0:
        return None
    end = tex.find("\\end{table}", i)
    a = tex.find("\\midrule", i)
    b = tex.find("\\bottomrule", i)
    if min(a, b) < 0 or b > end:
        return None
    a = tex.index("\n", a) + 1
    b = tex.rindex("\n", 0, b) + 1
    return a, b


def main():
    p = argparse.ArgumentParser(description="Copy the generated table rows into the paper, or check that they match.")
    p.add_argument("paper")
    p.add_argument("--check", action="store_true", help="change nothing; list the differences")
    p.add_argument("--folder", default=os.path.join(OUT_DIR, "paper"), help="output folder of make_paper_outputs.py")
    a = p.parse_args()
    with open(a.paper, encoding="utf-8", newline="") as fp:
        tex = fp.read()
    differ, absent = [], []
    for f in sorted(glob.glob(os.path.join(a.folder, "rows", "*.tex"))):
        lines = [x for x in open(f, encoding="utf-8").read().splitlines() if x and not x.startswith("%")]
        label = re.search(r"\\label\{([^}]+)\}", open(f, encoding="utf-8").readline()).group(1)
        span = table_span(tex, label)
        if not span:
            absent.append(label)
            continue
        old = [x for x in tex[span[0]:span[1]].splitlines() if x.strip()]
        if [norm(x) for x in old] == [norm(x) for x in lines]:
            continue
        changed = sum(1 for x, y in zip(old, lines) if norm(x) != norm(y)) + abs(len(old) - len(lines))
        differ.append(f"{label}: {changed} row(s) differ")
        if a.check:
            for x, y in zip(old + [""] * len(lines), lines + [""] * len(old)):
                if norm(x) != norm(y) and (x or y):
                    differ.append(f"    paper:     {norm(x)}\n    generated: {norm(y)}")
        else:
            indent = re.match(r"\s*", tex[tex.rindex("\n", 0, span[0] - 1) + 1:span[0]]).group()
            tex = tex[:span[0]] + "".join(indent + x + "\n" for x in lines) + tex[span[1]:]
    if not a.check:
        with open(a.paper, "w", encoding="utf-8", newline="") as fp:
            fp.write(tex)
    body = re.sub(r"(?m)^\s*%.*$", "", tex)
    missing = []
    numbers = os.path.join(a.folder, "numbers.json")
    if a.check and os.path.exists(numbers):
        for z in json.load(open(numbers, encoding="utf-8")):
            if "~" in z["value"]:           # with its unit: must occur exactly like this
                lost = [] if z["value"] in body else [z["value"]]
            else:
                lost = [v for v in re.findall(r"\d[\d,]*\.?\d*", z["value"]) if v not in body]
            if lost:
                missing.append(f"{z['key']} = {z['value']} ({z['where']}): {', '.join(lost)} not found")
    print(("Differences" if a.check else "Updated") + f" ({len([x for x in differ if not x.startswith(' ')])} table(s)):")
    print("\n".join(differ) if differ else "  none")
    if absent:
        print("Tables without a matching \\label in the paper: " + ", ".join(absent))
    if a.check:
        print(f"Values from numbers.json not found in the text ({len(missing)}):")
        print("\n".join("  " + x for x in missing) if missing else "  none")
    sys.exit(1 if a.check and differ else 0)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
