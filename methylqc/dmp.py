"""Differential methylation per CpG on M-values, with Benjamini-Hochberg FDR."""
import numpy as np
from scipy import stats


def bh(p):
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * p.size / (np.arange(p.size) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def dmp_ttest(m, group):
    t, p = stats.ttest_ind(m[group == 1], m[group == 0], axis=0, equal_var=False)
    return t, p, bh(p)


def dmp_linear(m, group, batch):
    """OLS per CpG with batch as a covariate; t-test on the group coefficient."""
    batches = np.unique(batch)
    X = np.column_stack([np.ones(len(group)), group] + [(batch == b).astype(float) for b in batches[1:]])
    coef, *_ = np.linalg.lstsq(X, m, rcond=None)
    resid = m - X @ coef
    dof = X.shape[0] - X.shape[1]
    s2 = (resid ** 2).sum(0) / dof
    cov = np.linalg.inv(X.T @ X)[1, 1]
    t = coef[1] / np.sqrt(s2 * cov)
    p = 2 * stats.t.sf(np.abs(t), dof)
    return t, p, bh(p)


def score(q, truth, alpha=0.05):
    called = q < alpha
    tp = int((called & truth).sum()); fp = int((called & ~truth).sum())
    fn = int((~called & truth).sum())
    return dict(called=int(called.sum()), tp=tp, fp=fp,
                recall=tp / max(truth.sum(), 1), fdr=fp / max(called.sum(), 1))
