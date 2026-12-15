"""Reproduce every number in the README:  python run_all.py"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from methylqc.simulate import simulate, to_m, to_beta
from methylqc.qc import run_qc
from methylqc.normalize import probe_type_match, combat_ls
from methylqc.dmp import dmp_ttest, dmp_linear, score
from methylqc.classify import cv_auc
from methylqc.annotation_check import gene_table, check_summary

os.makedirs("results", exist_ok=True)
R = {}
d = simulate(seed=0)
b, ks, kp, rep = run_qc(d.beta, d.detp)
rep["true_outlier_removed"] = bool(not ks[d.outlier].any())
R["qc"] = rep
grp, bat, pt = d.group[ks], d.batch[ks], d.probe_type[kp]
truth = d.true_dmp[kp]

m_raw = to_m(b)
m_pt = to_m(probe_type_match(b, pt))
m_cb = combat_ls(m_pt, bat, grp)
m_cb_naive = combat_ls(m_pt, bat, None)
R["dmp"] = {
    "raw, t-test": score(dmp_ttest(m_raw, grp)[2], truth),
    "normalised, batch ignored, t-test": score(dmp_ttest(m_pt, grp)[2], truth),
    "ComBat without group (naive), t-test": score(dmp_ttest(m_cb_naive, grp)[2], truth),
    "ComBat with group protected, t-test": score(dmp_ttest(m_cb, grp)[2], truth),
    "normalised, linear model with batch": score(dmp_linear(m_pt, grp, bat)[2], truth),
}

# stronger confounding: where naive correction hurts most
d2 = simulate(seed=1, confound=0.4)
b2, ks2, kp2, _ = run_qc(d2.beta, d2.detp)
g2, bt2, t2 = d2.group[ks2], d2.batch[ks2], d2.true_dmp[kp2]
m2 = to_m(probe_type_match(b2, d2.probe_type[kp2]))
R["dmp_strong_confounding"] = {
    "batch ignored": score(dmp_ttest(m2, g2)[2], t2),
    "ComBat without group (naive)": score(dmp_ttest(combat_ls(m2, bt2, None), g2)[2], t2),
    "ComBat with group protected": score(dmp_ttest(combat_ls(m2, bt2, g2), g2)[2], t2),
    "linear model with batch": score(dmp_linear(m2, g2, bt2)[2], t2),
}

# classification: in-fold vs leaky feature selection, real and permuted labels
rng = np.random.default_rng(0)
perm = rng.permutation(grp)
R["classification_auc"] = {
    "real labels, selection inside folds": round(cv_auc(m_pt, grp, leaky=False), 3),
    "real labels, selection on all data (leaky)": round(cv_auc(m_pt, grp, leaky=True), 3),
    "random labels, selection inside folds": round(np.mean([cv_auc(m_pt, rng.permutation(grp), leaky=False, seed=s) for s in range(5)]), 3),
    "random labels, selection on all data (leaky)": round(np.mean([cv_auc(m_pt, rng.permutation(grp), leaky=True, seed=s) for s in range(5)]), 3),
}

# checking a written summary against the data
_, _, q = dmp_linear(m_pt, grp, bat)
bb = to_beta(m_pt)
delta = bb[grp == 1].mean(0) - bb[grp == 0].mean(0)
tab = gene_table(d.gene[kp], delta, q)
top = sorted(tab, key=lambda g: -abs(tab[g]))[:3]
good = " ".join(f"{g} is {'hyper' if tab[g] > 0 else 'hypo'}methylated in cases (Δβ = {abs(tab[g]):.2f})." for g in top)
not_sig = next(g for g in sorted(set(d.gene[kp])) if g and g not in tab)
bad = (f"{top[0]} is {'hypo' if tab[top[0]] > 0 else 'hyper'}methylated in cases (Δβ = {abs(tab[top[0]]):.2f}). "
       f"{top[1]} is {'hyper' if tab[top[1]] > 0 else 'hypo'}methylated in cases (Δβ = {abs(tab[top[1]]) + 0.12:.2f}). "
       f"{not_sig} is hypermethylated in cases (Δβ = 0.18).")
R["summary_check"] = {"correct_summary": check_summary(good, tab), "summary_with_3_injected_errors": check_summary(bad, tab),
                      "correct_text": good, "faulty_text": bad}

# stability over seeds: the same analyses on 10 independent simulated datasets
SEEDS = range(10)


def analyse(seed, **sim):
    d = simulate(seed=seed, **sim)
    b, ks, kp, _ = run_qc(d.beta, d.detp)
    g, bt, t = d.group[ks], d.batch[ks], d.true_dmp[kp]
    m = to_m(probe_type_match(b, d.probe_type[kp]))
    dmp = {
        "batch ignored": score(dmp_ttest(m, g)[2], t),
        "ComBat without group (naive)": score(dmp_ttest(combat_ls(m, bt, None), g)[2], t),
        "ComBat with group protected": score(dmp_ttest(combat_ls(m, bt, g), g)[2], t),
        "linear model with batch": score(dmp_linear(m, g, bt)[2], t),
    }
    r = np.random.default_rng(seed).permutation(g)
    auc = {
        "real labels, selection inside folds": cv_auc(m, g, leaky=False, seed=seed),
        "real labels, selection on all data (leaky)": cv_auc(m, g, leaky=True, seed=seed),
        "random labels, selection inside folds": cv_auc(m, r, leaky=False, seed=seed),
        "random labels, selection on all data (leaky)": cv_auc(m, r, leaky=True, seed=seed),
    }
    return dmp, auc


def summarise(runs):
    out = {"dmp": {}, "classification_auc": {}}
    for k in runs[0][0]:
        for metric in ("recall", "fdr"):
            v = [run[0][k][metric] for run in runs]
            out["dmp"].setdefault(k, {})[metric] = [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
    for k in runs[0][1]:
        v = [run[1][k] for run in runs]
        out["classification_auc"][k] = [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
    return out


# values are [mean, standard deviation] over the 10 seeds
R["over_seeds"] = {
    "default": summarise([analyse(s) for s in SEEDS]),
    "strong_confounding": summarise([analyse(s, confound=0.4) for s in SEEDS]),
    # weak signal: 25 true DMPs with small effects, closer to an underpowered real study
    "weak_signal": summarise([analyse(s, frac_dmp=0.005, effect_range=(0.15, 0.35)) for s in SEEDS]),
}

# figure: PCA by batch before / after correction
def pc(m):
    x = m - m.mean(0); u, s, vt = np.linalg.svd(x, full_matrices=False); return u[:, :2] * s[:2]
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, mm, t in [(ax[0], m_pt, "Before batch correction"), (ax[1], m_cb, "After ComBat-style correction")]:
    p = pc(mm)
    for bb_, mk in [(0, "o"), (1, "s")]:
        for gg, c in [(0, "#2b6cb0"), (1, "#d97706")]:
            s = (bat == bb_) & (grp == gg)
            a.scatter(p[s, 0], p[s, 1], marker=mk, c=c, s=22, alpha=.8, label=f"batch {bb_}, {'case' if gg else 'control'}")
    a.set_title(t); a.set_xlabel("PC1"); a.set_ylabel("PC2")
ax[1].legend(fontsize=7, loc="best")
plt.tight_layout(); plt.savefig("results/pca_batch.png", dpi=130)
json.dump(R, open("results/results.json", "w"), indent=2)
print(json.dumps({k: v for k, v in R.items() if k != "summary_check"}, indent=1))
print(json.dumps({k: R["summary_check"][k] for k in ["correct_summary", "summary_with_3_injected_errors"]}, indent=1))
