# Historical results (original notebook, October 2023)

Source: stored outputs of [`22i-2862 Default of Credit Card Client.ipynb`](../22i-2862%20Default%20of%20Credit%20Card%20Client.ipynb).

| Step (cell) | Method as written | Printed result |
|---|---|---|
| Forward selection (7) | Linear regression; add the feature that most lowers MSE **on the test rows**; stop when MSE stops falling | 17 features, starting `PAY_0, BILL_AMT1, PAY_2, PAY_AMT1, MARRIAGE, PAY_3, ...` |
| Backward elimination (8) | OLS on all 30,000 rows, no intercept; drop the largest p-value above 0.05 | `SEX, MARRIAGE, AGE, PAY_0, PAY_2, PAY_3, PAY_5, BILL_AMT1, PAY_AMT1, PAY_AMT2, PAY_AMT5` |

Status in December 2026: both lists **replay exactly** with `python evaluate.py`
(`historical_replay` in `results/metrics.json`, checked by `tests/test_evaluate.py`).

Review notes, kept here rather than changing the exercise:

- **Repair:** cell 1 ended with a stray `aa` after `read_csv(...)`, which is a syntax error. That two-character typo was removed on branch `fix/reproducibility`; no other cell or output was changed.
- The CSV's first line holds the codes `X1 ... X23, Y`; the real header is the second line. The notebook promoted that row with `data.columns = data.iloc[0]`. `evaluate.py` reads it directly with `header=1`.
- Forward selection used the test rows to choose features, so its final test MSE is optimistic.
- Backward elimination fitted OLS without `sm.add_constant`. `pvalues[1:]` therefore skipped `LIMIT_BAL` rather than an intercept, and the printed list leaves out whatever sits in the first remaining column.
- Both methods treat a 0/1 default label as a continuous outcome. `evaluate.py` adds a logistic baseline for that reason.
