"""Export licensed Eval marks privately for scoring after predictions are frozen."""

import argparse
import csv
import io
import math
from pathlib import Path

from .prepare import official_reader, table, write_private
from .prompts import PARTS


def read_marks(read):
    parts = {}
    for part in PARTS:
        values = table(read(f"sla-marks/eval-sla-{part}.tsv"))
        parts[part] = {sid: float(value) for sid, value in values.items()}
        if not values or not all(map(math.isfinite, parts[part].values())):
            raise ValueError("Missing or nonfinite part score")
    complete = set.intersection(*(set(scores) for scores in parts.values()))
    if not complete:
        raise ValueError("No complete four-part submissions")
    overall = {sid: sum(parts[part][sid] for part in PARTS) / 4 for sid in complete}
    try:
        official = table(read("sla-marks/eval-sla-overall.tsv"))
    except FileNotFoundError:
        pass
    else:
        if not all(sid in official and float(official[sid]) == score for sid, score in overall.items()):
            raise ValueError("Official overall disagrees with the four-part mean")
    return {**parts, "Overall": overall}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Private scoring CSV")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or args.output.resolve().is_relative_to(args.corpus.resolve()):
        parser.error("Choose a CSV path outside the corpus")
    with official_reader(args.corpus) as read:
        marks = read_marks(read)
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(("submission_id", "part", "gold"))
    for part, values in marks.items():
        writer.writerows((sid, part, value) for sid, value in sorted(values.items()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_private(args.output, [data.getvalue().rstrip("\n")])


if __name__ == "__main__":
    main()
