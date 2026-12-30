# Splitproof CSV

Check whether the same customer, patient or device appears in more than one machine learning split. Separately count **different records with identical predictor values** and see how often their labels disagree.

Splitproof runs locally with Python 3.10+ and the standard library. It compares every pair of input files, including validation against test. Reports contain aggregate counts, with no file paths, identifiers or sample values.

## Try it in a checkout

```sh
python splitproof.py train.csv test.csv --key customer --feature plan --feature months --label churn
```

```text
Rows by split: 3, 2
Split 1 vs 2
  Shared keys: 1 distinct (1 left rows, 1 right rows)
  Shared features: 1 distinct (1 left rows, 1 right rows)
  Shared feature vectors with differing labels: 1
```

This example intentionally exits **1**. Customer B appears in both synthetic files even though their tenure changed. Customers A and D have the same plan and tenure but different outcomes. For a new-customer evaluation, split by customer before training. A matching profile alone can be entirely legitimate.

To install the command in a virtual environment, run `python -m pip install .` and replace `python splitproof.py` with `splitproof`.

## Use in a pipeline

```sh
splitproof train.csv valid.csv test.csv --key clinic --key patient --feature age --feature group --fail-on keys --json > audit.json
```

- Repeat `--key` to define **one composite identity**. Use separate runs for independent identifiers. Repeat `--feature` to define a single feature vector. Keep IDs and the target out of the predictors.
- Split numbers follow input order, starting at 1. For each pair, `distinct` counts shared values. `left_rows` and `right_rows` count affected rows on each side once, even with repeated matches. A row can appear in multiple pair reports.
- With `--label`, a shared vector is conflicting if at least one cross-split pair has different labels. This can reflect natural variation.
- Exit **0** means the chosen policy passed. Exit **1** means overlap matched `--fail-on any` (default), `keys` or `features`. Use `--fail-on none` for reporting only. Exit **2** signals invalid input or arguments regardless of policy. Errors go to stderr.

## Python API

```python
from splitproof import audit

report = audit(["train.csv", "test.csv"], key=["customer"],
               features=["plan", "months"], label="churn")
assert report["pairs"][0]["keys"]["right_rows"] == 1
```

## Why check both?

In the [telecom churn example](CHURN.md), all 1,761 test customers had new IDs, but 70 matched a training profile on the eight selected predictors. Blocking every feature match would reject this split even though the customer sets were disjoint.

## Input and limits

Use UTF-8 CSV with unique, nonempty headers. A BOM is accepted. Column order and extra columns may differ. Use `--delimiter ";"` for semicolon-separated files. Values are case-sensitive strings, so `007` differs from `7` and `2.0` differs from `2`. Use `--trim` to strip outer whitespace from values. Empty physical lines are ignored. Empty feature fields compare as strings. Blank IDs and labels, uneven rows and empty splits are errors.

Rows are read once per input. Memory grows with unique keys, vectors and vector-label combinations. The number of comparisons grows quadratically with the number of splits. Python's CSV field size limit applies. This checks exact matches only. It cannot rule out temporal leakage, target proxies, near duplicates or preprocessing fitted on test data.

## Contributing

Run `python -m unittest -v` from the checkout. For a bug report, include the command, Python version, expected counts and a tiny synthetic CSV pair. Keep private data out of issues. For changes to counting rules, include a regression test with repeated rows and describe the effect on JSON output.

[MIT license](LICENSE)
