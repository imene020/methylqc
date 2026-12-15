"""Simulate Illumina-450k-like methylation data with known ground truth.

Beta values are generated on the logit (M-value) scale. The simulation includes:
* bimodal baseline methylation (most CpGs mostly unmethylated or mostly methylated),
* two probe chemistries (Infinium I / II); type II has compressed beta range,
* differentially methylated positions (DMPs) between two groups,
* a batch effect (per-batch, per-probe location and scale shifts),
* failed probes (high detection p-values) and one degraded outlier sample,
* a gene / genomic-region annotation for every CpG.
"""
from dataclasses import dataclass
import numpy as np

REGIONS = np.array(["TSS1500", "TSS200", "5'UTR", "1stExon", "Body", "3'UTR", "IGR"])


@dataclass
class MethylData:
    beta: np.ndarray          # samples x cpgs, may contain NaN
    detp: np.ndarray          # detection p-values, samples x cpgs
    group: np.ndarray         # 0 = control, 1 = case
    batch: np.ndarray         # batch id per sample
    probe_type: np.ndarray    # 1 or 2 per cpg
    cpg_ids: np.ndarray
    gene: np.ndarray
    region: np.ndarray
    true_dmp: np.ndarray      # bool per cpg
    true_delta: np.ndarray    # true mean beta difference (case - control)
    outlier: np.ndarray       # bool per sample


def to_m(beta, eps=1e-3):
    b = np.clip(beta, eps, 1 - eps)
    return np.log2(b / (1 - b))


def to_beta(m):
    return 2.0 ** m / (1.0 + 2.0 ** m)


def simulate(n_per_group=40, n_cpg=5000, frac_dmp=0.04, n_batch=2,
             batch_shift=0.6, confound=0.25, effect_range=(0.8, 2.0), seed=0):
    """`confound` in [0, 0.5]: extra probability that cases land in the last batch.
    `effect_range`: range of the absolute M-value shift at true DMPs."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    group = np.repeat([0, 1], n_per_group)
    p_last = np.where(group == 1, 1 / n_batch + confound, 1 / n_batch - confound)
    batch = np.where(rng.random(n) < p_last, n_batch - 1, rng.integers(0, max(1, n_batch - 1), n))

    probe_type = np.where(rng.random(n_cpg) < 0.7, 2, 1)
    state = rng.random(n_cpg)
    mu = np.where(state < 0.55, rng.normal(-3.2, 0.7, n_cpg),
                  np.where(state < 0.9, rng.normal(2.8, 0.7, n_cpg), rng.normal(0.0, 1.0, n_cpg)))
    sd = rng.uniform(0.25, 0.6, n_cpg)

    true_dmp = np.zeros(n_cpg, bool)
    idx = rng.choice(n_cpg, int(frac_dmp * n_cpg), replace=False)
    true_dmp[idx] = True
    effect = np.zeros(n_cpg)
    effect[idx] = rng.choice([-1, 1], idx.size) * rng.uniform(*effect_range, idx.size)

    m = mu + rng.normal(0, 1, (n, n_cpg)) * sd + group[:, None] * effect
    # batch effects: location and scale per batch and probe
    for b in range(n_batch):
        s = batch == b
        loc = rng.normal(0, batch_shift, n_cpg) * (b > 0)
        scl = np.exp(rng.normal(0, 0.15, n_cpg)) if b > 0 else np.ones(n_cpg)
        m[s] = mu + (m[s] - mu) * scl + loc
    # type II probes have a compressed dynamic range
    m[:, probe_type == 2] *= 0.75
    beta = to_beta(m)

    detp = rng.uniform(0, 0.005, (n, n_cpg))
    failed = rng.random((n, n_cpg)) < 0.004
    detp[failed] = rng.uniform(0.02, 0.5, failed.sum())
    outlier = np.zeros(n, bool)
    o = rng.integers(n)
    outlier[o] = True
    detp[o, rng.random(n_cpg) < 0.15] = rng.uniform(0.02, 0.5)
    beta[o] = np.clip(beta[o] * 0.5 + 0.25 + rng.normal(0, 0.08, n_cpg), 0.01, 0.99)
    beta[detp > 0.01] = np.where(rng.random((detp > 0.01).sum()) < 0.5, np.nan, beta[detp > 0.01])

    true_delta = to_beta(mu * np.where(probe_type == 2, .75, 1) + effect * np.where(probe_type == 2, .75, 1)) \
        - to_beta(mu * np.where(probe_type == 2, .75, 1))
    gene = np.array([f"GENE{rng.integers(1, 800):04d}" for _ in range(n_cpg)])
    region = REGIONS[rng.integers(0, len(REGIONS), n_cpg)]
    gene[region == "IGR"] = ""
    cpg_ids = np.array([f"cg{10_000_000 + 37 * i:08d}" for i in range(n_cpg)])
    return MethylData(beta, detp, group, batch, probe_type, cpg_ids, gene, region,
                      true_dmp, true_delta, outlier)
