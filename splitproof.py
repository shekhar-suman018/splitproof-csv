"""Find exact cross-split overlap in CSV data without printing record values."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path


@dataclass
class _Index:
    rows: int = 0
    ids: Counter = field(default_factory=Counter)
    features: Counter = field(default_factory=Counter)
    labels: dict = field(default_factory=lambda: defaultdict(set))


def _index(path, key, features, label, trim, delimiter):
    result = _Index()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next(reader, [])
        if not header or any(not col.strip() for col in header):
            raise ValueError("expected a header with nonempty names")
        if len(set(header)) != len(header):
            raise ValueError("duplicate column names")
        positions = {name: i for i, name in enumerate(header)}
        required = key + features + ((label,) if label else ())
        for name in required:
            if name not in positions:
                raise ValueError(f"missing requested column {name!r}")
        key_idx = [positions[c] for c in key]
        feat_idx = [positions[c] for c in features]
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"wrong field count at line {reader.line_num}")
            if trim:
                row = [cell.strip() for cell in row]
            if key:
                identity = tuple(row[i] for i in key_idx)
                if any(not part.strip() for part in identity):
                    raise ValueError(f"blank key at line {reader.line_num}")
                result.ids[identity] += 1
            if features:
                vector = tuple(row[i] for i in feat_idx)
                result.features[vector] += 1
                if label:
                    value = row[positions[label]]
                    if not value.strip():
                        raise ValueError(f"blank label at line {reader.line_num}")
                    result.labels[vector].add(value)
            result.rows += 1
    if not result.rows:
        raise ValueError("no data rows")
    return result


def _overlap(left, right):
    shared = left.keys() & right.keys()
    return {
        "distinct": len(shared),
        "left_rows": sum(left[x] for x in shared),
        "right_rows": sum(right[x] for x in shared),
    }


def audit(paths, *, key=(), features=(), label=None, trim=False, delimiter=","):
    """Return JSON-ready pairwise counts. Column groups are sequences of names."""
    paths = list(paths)
    if len(paths) < 2:
        raise ValueError("provide at least two splits")
    if isinstance(key, str) or isinstance(features, str):
        raise ValueError("pass a list of column names, even for one column")
    key, features = tuple(key), tuple(features)
    if not key and not features:
        raise ValueError("specify --key or --feature")
    if label is not None and (not features or not label):
        raise ValueError("--label requires features and a nonempty label name")
    names = key + features + ((label,) if label else ())
    if len(set(names)) != len(names):
        raise ValueError("each column must appear once, in only one role")
    if len(delimiter) != 1 or delimiter in '\r\n"\0':
        raise ValueError("use a single delimiter other than quote, newline or NUL")

    indexes = []
    for number, path in enumerate(paths, 1):
        try:
            indexes.append(_index(path, key, features, label, trim, delimiter))
        except UnicodeError:
            raise ValueError(f"split {number}: expected UTF-8") from None
        except OSError:
            raise ValueError(f"split {number}: cannot read file") from None
        except (csv.Error, ValueError) as exc:
            raise ValueError(f"split {number}: {exc}") from None

    pairs = []
    for (i, left), (j, right) in combinations(enumerate(indexes, 1), 2):
        pair = {"left": i, "right": j}
        if key:
            pair["keys"] = _overlap(left.ids, right.ids)
        if features:
            pair["features"] = _overlap(left.features, right.features)
        if label:
            pair["conflicting_vectors"] = sum(
                len(left.labels[x] | right.labels[x]) > 1
                for x in left.labels.keys() & right.labels.keys()
            )
        pairs.append(pair)
    return {"rows": [s.rows for s in indexes], "pairs": pairs}


def _render(report):
    print("Rows by split: " + ", ".join(map(str, report["rows"])))
    for pair in report["pairs"]:
        print(f"Split {pair['left']} vs {pair['right']}")
        for check in ("keys", "features"):
            if check in pair:
                counts = pair[check]
                print(f"  Shared {check}: {counts['distinct']} distinct "
                      f"({counts['left_rows']} left rows, {counts['right_rows']} right rows)")
        if "conflicting_vectors" in pair:
            print(f"  Shared feature vectors with differing labels: {pair['conflicting_vectors']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="CSV paths in split order")
    parser.add_argument("--key", action="append", default=[], help="repeat for a composite ID")
    parser.add_argument("--feature", action="append", default=[], help="repeat for each predictor")
    parser.add_argument("--label", help="compare labels of identical feature vectors")
    parser.add_argument("--trim", action="store_true", help="strip outer whitespace in values")
    parser.add_argument("--delimiter", default=",", help="one field separator")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    parser.add_argument("--fail-on", choices=("any", "keys", "features", "none"), default="any",
                        help="which overlap returns exit code 1 (default: any)")
    args = parser.parse_args(argv)
    if args.fail_on == "keys" and not args.key:
        parser.error("--fail-on keys requires --key")
    if args.fail_on == "features" and not args.feature:
        parser.error("--fail-on features requires --feature")
    try:
        report = audit(args.files, key=args.key, features=args.feature, label=args.label,
                       trim=args.trim, delimiter=args.delimiter)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _render(report)
    checks = ("keys", "features") if args.fail_on == "any" else (args.fail_on,)
    return int(any(pair[c]["distinct"] for pair in report["pairs"] for c in checks if c in pair))


if __name__ == "__main__":
    sys.exit(main())
