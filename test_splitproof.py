import csv
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from splitproof import audit, main


class SplitTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.a = self.write("a", "id,x,y\n001,a,yes\n002,b,no\n003,b,no\n")
        self.b = self.write("b", "y,id,x\nno,001,b\nyes,004,b\n")

    def write(self, name, data):
        path = self.root / name
        path.write_text(data, encoding="utf-8")
        return path

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = main([str(self.a), str(self.b), *args])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_reordered_columns_and_differing_labels(self):
        report = audit([self.a, self.b], key=["id"], features=["x"], label="y")
        self.assertEqual(report["rows"], [3, 2])
        pair = report["pairs"][0]
        self.assertEqual(pair["keys"], dict(distinct=1, left_rows=1, right_rows=1))
        self.assertEqual(pair["features"], dict(distinct=1, left_rows=2, right_rows=2))
        self.assertEqual(pair["conflicting_vectors"], 1)

    def test_many_to_many_does_not_multiply_rows(self):
        file = self.write("dup", "id\na\na\na\n")
        pair = audit([file, file], key=["id"])["pairs"][0]
        self.assertEqual(pair["keys"], dict(distinct=1, left_rows=3, right_rows=3))

    def test_all_pairs_include_validation_vs_test(self):
        c = self.write("c", "id\n004\n")
        pairs = audit([self.a, self.b, c], key=["id"])["pairs"]
        self.assertEqual([(p["left"], p["right"], p["keys"]["distinct"]) for p in pairs],
                         [(1, 2, 1), (1, 3, 0), (2, 3, 1)])

    def test_composite_identity(self):
        pair = audit([self.a, self.b], key=["id", "x"])["pairs"][0]
        self.assertEqual(pair["keys"]["distinct"], 0)

    def test_bom_multiline_quotes_and_delimiter(self):
        path = self.write("tsv", '\ufeffid\tx\n"hello\nworld"\t"a""b"\n')
        report = audit([path, path], key=["id"], features=["x"], delimiter="\t")
        self.assertEqual(report["rows"], [1, 1])

    def test_preserves_leading_zero_and_whitespace(self):
        path = self.write("c", "id\n1\n 002 \n")
        for trim, expected in [(True, 1), (False, 0)]:
            pair = audit([self.a, path], key=["id"], trim=trim)["pairs"][0]
            self.assertEqual(pair["keys"]["distinct"], expected)

    def test_invalid_and_empty_inputs(self):
        for data in ("", "id\n", "id,id\n1,1\n", "id,\n1,2\n", "id\n1,2\n",
                     "id,z\n1\n", "id\n  \n", 'id\n"open', "name\nx\n"):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "split 2"):
                audit([self.a, self.write("bad", data)], key=["id"])

    def test_missing_features_allowed_missing_label_rejected(self):
        c = self.write("c", "x,y\n,yes\n")
        self.assertEqual(audit([c, c], features=["x"], label="y")["rows"], [1, 1])
        with self.assertRaisesRegex(ValueError, "blank label"):
            audit([c, self.write("d", "x,y\na,\n")], features=["x"], label="y")

    def test_bad_options(self):
        for kwargs in ({}, {"key": "id"}, {"key": ["id"], "label": "y"},
                       {"key": ["x"], "features": ["x"]}, {"features": ["x", "x"]},
                       {"features": ["y"], "label": "y"}, {"key": ["id"], "delimiter": "::"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                audit([self.a, self.b], **kwargs)
        with self.assertRaises(ValueError):
            audit([self.a], key=["id"])

    def test_json_is_aggregate_only(self):
        code, out, err = self.cli("--json", "--key", "id")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out), audit([self.a, self.b], key=["id"]))
        self.assertNotIn("001", out)
        self.assertNotIn(str(self.a), out)
        self.assertFalse(err)

    def test_exit_policy(self):
        self.b = self.write("other", "id,x\n004,b\n")
        for policy, expected in [("keys", 0), ("features", 1), ("any", 1), ("none", 0)]:
            code, out, _ = self.cli("--key", "id", "--feature", "x", "--fail-on", policy)
            self.assertEqual(code, expected)
            self.assertIn("Shared features: 1", out)
        self.assertEqual(self.cli("--key", "id")[0], 0)
        self.assertEqual(self.cli("--key", "id", "--fail-on", "features")[0], 2)

    def test_input_errors_go_to_stderr(self):
        self.b = self.root / "missing"
        for content in (None, b"id\n\xff", b"id\nprivate,value"):
            if content:
                self.b.write_bytes(content)
            code, out, err = self.cli("--key", "id", "--json")
            self.assertEqual((code, out), (2, ""))
            self.assertIn("split 2", err)
            self.assertNotIn("private", err)

    def test_against_exhaustive_row_pairs(self):
        rng = random.Random(422)
        for _ in range(80):
            files, splits = [], []
            for name in ("first", "second"):
                rows = [(rng.randrange(5), rng.randrange(2)) for _ in range(rng.randint(1, 12))]
                splits.append(rows)
                path = self.root / name
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["x", "y"])
                    writer.writerows(rows)
                files.append(path)
            left, right = splits
            matches = [(i, j) for i, a in enumerate(left) for j, b in enumerate(right)
                       if a[0] == b[0]]
            pair = audit(files, features=["x"], label="y")["pairs"][0]
            self.assertEqual(pair["features"], {
                "distinct": len({left[i][0] for i, _ in matches}),
                "left_rows": len({i for i, _ in matches}),
                "right_rows": len({j for _, j in matches}),
            })
            conflicts = {left[i][0] for i, j in matches if left[i][1] != right[j][1]}
            self.assertEqual(pair["conflicting_vectors"], len(conflicts))
