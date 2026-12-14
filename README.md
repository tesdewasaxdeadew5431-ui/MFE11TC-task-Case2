# MFE411TC | Polarizer Attachment Defect Review

## Install

Python 3.12 (tested: 3.12.10, Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run.py --data "../private/input.csv" --out "../private/run01"
.\.venv\Scripts\python.exe verify.py "../private/run01"
```

On Unix, use `.venv/bin/python`.

## Input

Provide an authorised UTF-8 CSV with original order and header: 24 numeric fields, including binary `Y` (`1` = defect), four counters from `src/design.py`, a constant candidate and 18 measurements.

## Evaluation

Five-fold stratified grouping (seed 42) and a final-20% file-order holdout use original predictors. Training purges shared inputs. Models: prior, balanced logistic regression, depth-four tree and 300-tree forest. Threshold: `score >= 0.5`; metrics: AP, ROC-AUC, workload matching.

## Outputs and Supplement

Outputs cover audits, splits, metrics, rules, importance and errors. `verify.py` checks reproducibility. Generate figure and supplementary inputs:

```text
python figure_data.py ../private/run01 ../private/summary.json
python supplement.py --data ../private/input.csv --out ../private/extra01
python crosscheck.py ../private/run01 ../private/extra01
python capacity_data.py ../private/extra01 ../private/panel.json
```

Uses [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/) and [NumPy](https://numpy.org/).
