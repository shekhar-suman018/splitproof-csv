# Do new customers have new feature profiles?

This example reproduces the split in [telecom-customer-churn](https://github.com/shekhar-suman018/telecom-customer-churn/tree/2634530d8c4226014cf734489d1fbbd24b5caddd). The question is whether a test customer matches a training customer on the predictors available to a model.

| Predictors | Shared IDs | Shared profiles | Training rows matched | Test rows matched | Profiles with differing labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 19 | 0 | 13 | 14 | 15 | 7 |
| Reduced 8 | 0 | 65 | 81 | 70 | 19 |

Dropping predictors makes more customers look alike. Of the 1,761 test rows, 15 matched on all 19 predictors (0.85%) and 70 matched on eight (3.98%). The split contains 5,282 training rows. A conflicting profile has at least one example with a different churn label across the split. This comparison takes place before imputation and encoding. It does not measure model accuracy.

## Reproduce locally

Download the [IBM sample CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) as `Telco-Customer-Churn.csv` outside the repository. In a Python 3.12 environment with the [churn dependencies](https://github.com/shekhar-suman018/telecom-customer-churn/blob/2634530d8c4226014cf734489d1fbbd24b5caddd/requirements.txt), run this from the Splitproof checkout. Adjust the input path as needed. Only the reproduction uses pandas and scikit-learn.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from sklearn.model_selection import train_test_split
from splitproof import audit

data = pd.read_csv("../Telco-Customer-Churn.csv")
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
train, test = train_test_split(
    data, test_size=0.25, random_state=42,
    stratify=data["Churn"].map({"Yes": 1, "No": 0}),
)
full = list(data.drop(columns=["customerID", "Churn"]))
reduced = ["tenure", "Contract", "MonthlyCharges", "InternetService",
           "TechSupport", "OnlineSecurity", "PaymentMethod", "PaperlessBilling"]
with TemporaryDirectory() as folder:
    paths = [Path(folder) / name for name in ("train.csv", "test.csv")]
    for frame, path in zip((train, test), paths):
        frame.to_csv(path, index=False)
    for columns in (full, reduced):
        print(audit(paths, key=["customerID"], features=columns, label="Churn"))
```

For a separate check, join the training and test frames on each predictor list. Count unique matched customer IDs on each side and count unique predictor combinations where the two labels differ. Counting all joined rows would overstate matches for repeated profiles.
