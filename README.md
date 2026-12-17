# Feature Selection for Credit Default Classification

Which repayment-history fields carry the signal for next-month credit-card default, and does a selected subset do as well as all fields once selection is kept away from the test data? This started in October 2023 as a statistics exercise: forward selection and backward elimination on a public dataset of 30,000 card clients. The December 2026 re-evaluation keeps that exercise and adds a fair logistic baseline, judged on an untouched test set.

**Educational study only.** It is not a lending decision system and must not be used to approve, price or decline credit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/precision-recall-dark.svg">
  <img alt="Precision-recall curve on 6,000 held-out clients. Precision stays near 70% until about a third of defaulters are flagged, falls to 51% at half of them and approaches the 22% base rate as recall nears 100%." src="assets/precision-recall-light.svg" width="720">
</picture>

| Share of defaulters flagged (recall) | Of those flagged, share who defaulted (precision) |
|---|---|
| 25% | 70% |
| 33% | 67% |
| 50% | 51% |
| 75% | 27% |
| No model (base rate) | 22% |

## Result on the untouched test set

[`evaluate.py`](evaluate.py) holds out a stratified 20% (6,000 clients, 22.1% defaulted) before fitting anything. Scaling, one-hot encoding of the education and marriage codes, and forward selection all sit inside one pipeline fitted on the training rows. The `ID` column is dropped.

| Model | Average precision | ROC AUC | Brier score |
|---|---|---|---|
| Base rate, no model | 0.221 | 0.500 | 0.172 |
| Logistic regression, all 23 fields | 0.495 | 0.710 | 0.147 |
| Logistic regression, forward selection inside training folds | 0.491 | 0.701 | 0.148 |
| Same, with sex, education, marriage and age removed | 0.491 | 0.701 | 0.148 |

Forward selection kept four fields: credit limit (`LIMIT_BAL`), last month's repayment status (`PAY_0`), the status three months earlier (`PAY_4`) and the second-latest payment amount (`PAY_AMT2`). It matched the full model within 0.004 average precision. Across five training folds the subset always had four fields: `LIMIT_BAL` and `PAY_0` were chosen every time, `PAY_AMT2` four times, and `PAY_4` three times. No demographic field was ever selected, so removing them changed nothing here. That says nothing about whether other models would treat applicants fairly.

**Calibration is weak at the low end.** In the tenth of clients with the lowest scores, the model predicted 4% default against 14.5% observed. In the top tenth it predicted 58% against 68.5% observed. Repayment-status codes (-2 to 8) are treated as numbers, which is one likely cause. Encoding them as categories, or checking calibration on a later period, could change these conclusions.

## Historical results (October 2023)

The original notebook's two selection lists **replay exactly**:

- forward selection by linear-regression MSE kept 17 fields;
- backward elimination by OLS p-values kept 11, including `SEX`, `MARRIAGE` and `AGE`.

Both steps have caveats. Forward selection used the test rows to pick features. Backward elimination fitted OLS without an intercept, so `LIMIT_BAL` was never tested. Both treat a 0/1 outcome as continuous. Details: [docs/historical-results.md](docs/historical-results.md).

The notebook [`22i-2862 Default of Credit Card Client.ipynb`](22i-2862%20Default%20of%20Credit%20Card%20Client.ipynb) is otherwise as it was. Its first data cell had a stray `aa` after `read_csv(...)`, a syntax error; that typo was removed in a separate, documented commit.

## Data

[`default_of_credit_card_clients.csv`](default_of_credit_card_clients.csv): the [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) dataset by I-Cheng Yeh, from the UCI Machine Learning Repository. It covers 30,000 clients of a bank in Taiwan, April to September 2005. The first line holds codes (`X1 ... X23, Y`); the real header is on line 2. Fields: credit limit, sex, education, marital status and age; repayment status for six months (`PAY_0`, `PAY_2` to `PAY_6`); bill amounts and payment amounts for the same six months; and `default payment next month` (6,636 defaults). The education and marriage columns contain codes (0, 5, 6 and 0) that the published description does not define.

Limitations: one bank, one six-month window in 2005, a random rather than time-based split, and a label defined by the dataset authors. Sex, marital status and age are present in the data; using such fields in real credit decisions raises legal and fairness questions this study does not address.

## Reproduce

```bash
python -m pip install -r requirements.txt
python evaluate.py              # writes results/metrics.json (about 1 minute)
python -m pytest -q             # 5 checks, including the historical selection lists
python scripts/make_chart.py    # redraws assets/
```

Tested with Python 3.14.6, scikit-learn 1.9.0, statsmodels 0.14.6 and pandas 3.0.3.

Coursework by Hafiz Zain Waheed, re-evaluated in 2026. More work: [zainwaheed.com](https://zainwaheed.com/).
