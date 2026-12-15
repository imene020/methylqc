"""Case/control classification with leakage-free cross-validation.

`cv_auc(..., leaky=True)` selects the top CpGs on ALL samples before cross-validation,
a common mistake. `leaky=False` selects them inside each training fold.
"""
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def _top_k(m, y, k):
    t, _ = stats.ttest_ind(m[y == 1], m[y == 0], axis=0, equal_var=False)
    return np.argsort(-np.abs(np.nan_to_num(t)))[:k]


def cv_auc(m, y, k=50, leaky=False, seed=0, folds=5):
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    sel_all = _top_k(m, y, k) if leaky else None
    for tr, te in skf.split(m, y):
        sel = sel_all if leaky else _top_k(m[tr], y[tr], k)
        mu, sd = m[tr][:, sel].mean(0), m[tr][:, sel].std(0) + 1e-8
        clf = LogisticRegression(C=0.5, max_iter=2000)
        clf.fit((m[tr][:, sel] - mu) / sd, y[tr])
        pred[te] = clf.predict_proba((m[te][:, sel] - mu) / sd)[:, 1]
    return roc_auc_score(y, pred)
