"""Simple linear reading of age, sex and report findings from frozen features. One scan per person.

python read_labels.py FEATURE_FOLDER labels.csv

labels.csv has one row per scan: name, person, age, male, and one 0/1 column per finding.
Ridge regression, 5-fold cross-validation repeated 3 times, strength chosen inside the training folds only.
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def cross_validated(X, y, classes, repeats=3):
    p = np.zeros((repeats, len(y)))
    for t in range(repeats):
        folds = (StratifiedKFold if classes else KFold)(5, shuffle=True, random_state=t)
        for a, b in folds.split(X, y):
            p[t, b] = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 5, 11))).fit(X[a], y[a]).predict(X[b])
    return p.mean(0)


if __name__ == "__main__":
    folder, labels = sys.argv[1:3]
    table = pd.read_csv(labels).set_index("name")
    findings = [c for c in table.columns if c not in ("person", "age", "male")]
    print("model, people, age R2, sex AUC, mean AUC of the findings")
    for path in sorted(glob.glob(folder + "/*.npz")):
        z = np.load(path)
        d = table.loc[z["name"]].copy()
        d["row"] = range(len(d))
        d = d.sort_values("person").drop_duplicates("person")
        X, age = z["X"][d.row], d.age.values.astype(float)
        p = cross_validated(X, age, False)
        auc = {}
        for c in ["male"] + findings:
            y = d[c].values.astype(int)
            if min(y.sum(), len(y) - y.sum()) >= 8:
                auc[c] = roc_auc_score(y, cross_validated(X, y, True))
        r2 = 1 - ((age - p) ** 2).sum() / ((age - age.mean()) ** 2).sum()
        print(os.path.basename(path)[:-4], len(d), round(r2, 3), round(auc.get("male", np.nan), 3),
              round(float(np.mean([v for k, v in auc.items() if k != "male"])), 3))
