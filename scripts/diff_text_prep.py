#!/usr/bin/env python3
"""What did a change to text preparation do to the corpus?

Takes two runs of ``audit_text_prep.py`` over the same lines and reports every
word that came out differently, grouped by the kind of change, so a fix can be
read as "these forms, this many lines" and anything outside the intended kind
stands out as a regression:

``mark-added``    the word had no stress mark and now has one
``mark-removed``  it had a mark and now has none
``mark-moved``    the mark sits on another vowel
``mark-single``   several marks became one
``mark-multi``    one mark became several
``case``          only the capitalisation changed
``text``          the letters changed (number expansion, apostrophes)

``--weights`` names JSONL files of ``{"id", "count"}``: how many takes share the
line, so the counts read in takes and not only in unique lines.

    python scripts/diff_text_prep.py before.jsonl.gz after.jsonl.gz --out report/
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import IO

ACUTE = "́"
KINDS = ("mark-added", "mark-removed", "mark-moved", "mark-single", "mark-multi", "case", "text")


def _open(path: str) -> IO[str]:
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def load_run(path: str) -> dict[object, dict]:
    with _open(path) as handle:
        return {row["id"]: row for row in map(json.loads, filter(str.strip, handle))}


def load_weights(paths: list[str]) -> Counter:
    weights: Counter = Counter()
    for path in paths:
        with _open(path) as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    weights[row["id"]] += int(row.get("count", 1))
    return weights


def classify(before: str, after: str) -> str:
    """The kind of change between two versions of one word."""
    plain_before, plain_after = before.replace(ACUTE, ""), after.replace(ACUTE, "")
    if plain_before != plain_after:
        return "case" if plain_before.casefold() == plain_after.casefold() else "text"
    marks_before, marks_after = before.count(ACUTE), after.count(ACUTE)
    if marks_before == 0:
        return "mark-added"
    if marks_after == 0:
        return "mark-removed"
    if marks_before > 1 and marks_after == 1:
        return "mark-single"
    if marks_before == 1 and marks_after > 1:
        return "mark-multi"
    return "mark-moved"


def word_changes(before: str, after: str) -> list[tuple[str, str, str]]:
    """``(kind, before, after)`` for every differing word of a line.

    Words pair up one to one when a stretch kept its length; a stretch that grew
    or shrank (a number read differently) is reported whole as ``text``.
    """
    old, new = before.split(), after.split()
    changes: list[tuple[str, str, str]] = []
    for tag, a0, a1, b0, b1 in SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if a1 - a0 == b1 - b0:
            for was, now in zip(old[a0:a1], new[b0:b1], strict=True):
                changes.append((classify(was, now), was, now))
        else:
            changes.append(("text", " ".join(old[a0:a1]), " ".join(new[b0:b1])))
    return changes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--weights", nargs="*", default=[], help="JSONL of {id, count}")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    before, after = load_run(args.before), load_run(args.after)
    weights = load_weights(args.weights)
    shared = [key for key in before if key in after]

    def takes(key: object) -> int:
        return weights.get(key, 1) if weights else 1

    lines: dict[str, set] = defaultdict(set)
    pair_takes: Counter = Counter()
    pair_lines: Counter = Counter()
    example: dict[tuple[str, str, str], object] = {}
    changed = errors = 0
    for key in shared:
        was, now = before[key], after[key]
        if "err" in now:
            errors += 1
        if was.get("s") == now.get("s"):
            continue
        changed += 1
        seen: set[tuple[str, str, str]] = set()
        for change in word_changes(was.get("s") or "", now.get("s") or ""):
            lines[change[0]].add(key)
            pair_takes[change] += takes(key)
            if change not in seen:
                seen.add(change)
                pair_lines[change] += 1
                example.setdefault(change, key)

    args.out.mkdir(parents=True, exist_ok=True)
    total_takes = sum(takes(key) for key in shared)
    changed_takes = sum(takes(key) for key in shared if before[key].get("s") != after[key].get("s"))
    with open(args.out / "summary.txt", "w", encoding="utf-8") as out:
        out.write(f"lines compared: {len(shared)} unique, {total_takes} takes\n")
        out.write(f"only in before: {len(before) - len(shared)}, only in after: ")
        out.write(f"{len(after) - len(shared)}, errors after: {errors}\n")
        out.write(f"lines changed: {changed} unique, {changed_takes} takes\n\n")
        out.write("kind\tlines\ttakes\tword pairs\toccurrences in takes\n")
        for kind in KINDS:
            keys = lines.get(kind, set())
            pairs = [pair for pair in pair_takes if pair[0] == kind]
            out.write(
                f"{kind}\t{len(keys)}\t{sum(takes(key) for key in keys)}\t{len(pairs)}\t"
                f"{sum(pair_takes[pair] for pair in pairs)}\n"
            )
    with open(args.out / "changes.tsv", "w", encoding="utf-8") as out:
        out.write("kind\tbefore\tafter\ttakes\tlines\texample id\texample\n")
        for change, count in pair_takes.most_common():
            key = example[change]
            text = (after[key].get("s") or "").replace("\t", " ").replace("\n", " ")
            out.write(
                "\t".join([*change, str(count), str(pair_lines[change]), str(key), text[:240]])
                + "\n"
            )
    print(f"[done] {changed} of {len(shared)} lines changed; report in {args.out}")


if __name__ == "__main__":
    main()
