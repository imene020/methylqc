"""Normalisation and batch correction.

* `probe_type_match`: per sample, maps the quantiles of Infinium II probes onto the
  distribution of Infinium I probes of the same sample (a simplified, BMIQ-style step;
  BMIQ itself fits a 3-state beta mixture, which is not done here).
* `combat_ls`: ComBat-style location/scale batch correction on M-values with
  empirical-Bayes shrinkage of the batch means, keeping the biological covariate
  in the model so that group differences are protected.
"""
import numpy as np
from .simulate import to_m, to_beta


def probe_type_match(beta, probe_type):
    out = beta.copy()
    t1, t2 = probe_type == 1, probe_type == 2
    q = np.linspace(0, 1, 201)
    for i in range(beta.shape[0]):
        x2 = beta[i, t2]
        ranks = (np.argsort(np.argsort(x2)) + 0.5) / x2.size
        ref = np.quantile(beta[i, t1], q)
        out[i, t2] = np.interp(ranks, q, ref)
    return out


def combat_ls(m, batch, covariate=None, shrink=True):
    """Remove additive and multiplicative batch effects from M-values (samples x cpgs).

    If `covariate` (e.g. case/control) is given it is kept in the design, so the
    correction does not remove the biological difference even when batch and group
    are partly confounded.
    """
    n = m.shape[0]
    batches = np.unique(batch)
    B = (batch[:, None] == batches[None, :]).astype(float)
    X = B if covariate is None else np.column_stack([B, covariate.astype(float)])
    coef, *_ = np.linalg.lstsq(X, m, rcond=None)
    weights = B.mean(axis=0)
    grand = weights @ coef[: len(batches)]
    cov_part = 0 if covariate is None else covariate[:, None] * coef[len(batches):]
    resid = m - X @ coef
    sigma = np.sqrt((resid ** 2).sum(0) / max(n - X.shape[1], 1)) + 1e-8
    z = (m - grand - cov_part) / sigma
    out = np.empty_like(m)
    for j, b in enumerate(batches):
        s = batch == b
        gam = z[s].mean(0)
        dl2 = z[s].var(0, ddof=1) + 1e-8
        if shrink:  # parametric empirical Bayes on the location (ComBat)
            gbar, tau2 = gam.mean(), gam.var(ddof=1)
            nb = s.sum()
            gam = (nb * tau2 * gam + dl2 * gbar) / (nb * tau2 + dl2)
        out[s] = (z[s] - gam) / np.sqrt(dl2)
    return out * sigma + grand + cov_part


def normalize(beta, probe_type, batch, group=None):
    b = probe_type_match(beta, probe_type)
    m = combat_ls(to_m(b), batch, group)
    return m, to_beta(m)
