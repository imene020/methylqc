import numpy as np
from methylqc.simulate import simulate, to_m, to_beta
from methylqc.qc import run_qc
from methylqc.normalize import probe_type_match, combat_ls
from methylqc.dmp import bh, dmp_ttest, dmp_linear, score
from methylqc.classify import cv_auc
from methylqc.annotation_check import check_summary


def small(seed=0, **kw):
    return simulate(n_per_group=20, n_cpg=1500, seed=seed, **kw)


def test_m_beta_roundtrip():
    b = np.array([0.01, 0.2, 0.5, 0.9, 0.99])
    assert np.allclose(to_beta(to_m(b)), b, atol=1e-9)


def test_bh_is_monotone_and_bounded():
    p = np.random.default_rng(0).random(200)
    q = bh(p)
    assert np.all(q >= p - 1e-12) and np.all(q <= 1)
    o = np.argsort(p)
    assert np.all(np.diff(q[o]) >= -1e-12)


def test_qc_removes_degraded_sample_and_fills_missing():
    d = small()
    b, ks, kp, rep = run_qc(d.beta, d.detp)
    assert not ks[d.outlier].any()
    assert not np.isnan(b).any()
    assert rep["samples_kept"] == d.beta.shape[0] - 1


def test_probe_type_match_aligns_distributions():
    d = small()
    b, ks, kp, _ = run_qc(d.beta, d.detp)
    pt = d.probe_type[kp]
    before = abs(np.quantile(b[:, pt == 2], .9) - np.quantile(b[:, pt == 1], .9))
    nb = probe_type_match(b, pt)
    after = abs(np.quantile(nb[:, pt == 2], .9) - np.quantile(nb[:, pt == 1], .9))
    assert after < before / 3


def test_combat_removes_batch_mean_difference():
    rng = np.random.default_rng(1)
    batch = np.repeat([0, 1], 30)
    m = rng.normal(0, 1, (60, 300)) + batch[:, None] * 2.0
    c = combat_ls(m, batch)
    gap = np.abs(c[batch == 1].mean(0) - c[batch == 0].mean(0)).mean()
    assert gap < 0.3  # was 2.0; what remains is sampling noise kept by EB shrinkage


def test_linear_model_controls_fdr_under_confounding():
    d = small(confound=0.35, seed=3)
    b, ks, kp, _ = run_qc(d.beta, d.detp)
    m = to_m(probe_type_match(b, d.probe_type[kp]))
    s_lin = score(dmp_linear(m, d.group[ks], d.batch[ks])[2], d.true_dmp[kp])
    s_raw = score(dmp_ttest(m, d.group[ks])[2], d.true_dmp[kp])
    assert s_lin["fdr"] < 0.15 and s_raw["fdr"] > 0.5
    assert s_lin["recall"] > 0.8


def test_leaky_selection_inflates_auc_on_random_labels():
    d = small(seed=4)
    b, ks, kp, _ = run_qc(d.beta, d.detp)
    m = to_m(b)
    y = np.random.default_rng(0).permutation(d.group[ks])
    honest = cv_auc(m, y, leaky=False)
    leaky = cv_auc(m, y, leaky=True)
    assert leaky > 0.85 and honest < 0.75


def test_summary_checker_catches_injected_errors():
    table = {"GENE0001": 0.25, "GENE0002": -0.30}
    ok = check_summary("GENE0001 is hypermethylated (Δβ = 0.25). GENE0002 is hypomethylated (Δβ = 0.30).", table)
    assert ok["ok"] and ok["claims"] == 2
    bad = check_summary("GENE0001 is hypomethylated (Δβ = 0.25). GENE0002 is hypomethylated (Δβ = 0.50). "
                        "GENE0999 is hypermethylated (Δβ = 0.10).", table)
    assert len(bad["issues"]) == 3 and not bad["ok"]
