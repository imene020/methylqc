# methylqc

A small, tested Python pipeline for DNA-methylation array data (Illumina 450k/EPIC style):
quality control, probe-type normalisation, batch correction, differential methylation,
leakage-free classification, and an automatic check of AI-written result summaries.

> **Data:** everything here runs on **simulated** data with known ground truth
> (which CpGs truly differ, which sample is degraded), so each step can be scored.
> The next step is to run the same pipeline on a public GEO dataset.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| Simulation | `simulate.py` | Bimodal beta values, Infinium I/II probes, case/control DMPs, batch effects (location + scale), failed probes, one degraded sample, gene/region annotation |
| QC | `qc.py` | Detection p-value masking, sample and probe call rates, robust (MAD) outlier detection, median imputation |
| Normalisation | `normalize.py` | Per-sample quantile matching of type II onto type I probes (a simplified BMIQ-style step) |
| Batch correction | `normalize.py` | ComBat-style location/scale correction on M-values with empirical-Bayes shrinkage, optional biological covariate |
| Differential methylation | `dmp.py` | Welch t-test or per-CpG linear model with batch as covariate, Benjamini–Hochberg FDR |
| Classification | `classify.py` | L2 logistic regression with feature selection **inside** each CV fold (and a deliberately leaky variant for comparison) |
| Summary check | `annotation_check.py` | Parses claims like "GENE0123 is hypermethylated (Δβ = 0.21)" and verifies gene, direction and value against the results |

Statistics are done on **M-values** (logit of beta), which are closer to normal; effect sizes are reported as **Δβ**.

## Results (seed 0, 80 samples × 5,000 CpGs, 200 true DMPs, batch partly confounded with group)

**QC:** the degraded sample is detected and removed (79/80 kept), 4,999/5,000 probes kept.

**Differential methylation (FDR < 0.05)**

| Method | Called | True | False | Recall | FDR |
|---|---|---|---|---|---|
| Raw, t-test | 2,672 | 198 | 2,474 | 0.99 | **0.93** |
| Normalised, batch ignored | 2,643 | 198 | 2,445 | 0.99 | 0.93 |
| ComBat without group, t-test | 201 | 200 | 1 | 1.00 | 0.005 |
| ComBat with group kept, t-test | 259 | 200 | 59 | 1.00 | 0.23 |
| **Linear model with batch covariate** | 214 | 200 | 14 | **1.00** | **0.07** |

**With strong confounding** (cases mostly in one batch):

| Method | Recall | FDR |
|---|---|---|
| Batch ignored | 0.96 | 0.95 |
| ComBat without group | **0.24** | 0.00 |
| ComBat with group kept, then t-test | 1.00 | **0.83** |
| **Linear model with batch covariate** | **0.96** | **0.03** |

The tables show three things:
1. Ignoring batch turns batch differences into thousands of false "findings".
2. Correcting batch **without** the biological group removes real signal when the two are confounded (recall 0.24 on this dataset, 0.67 ± 0.25 across ten datasets).
3. Correcting batch **with** the group and then testing the corrected data overstates significance (FDR 0.83), as described by Nygaard et al. (2016). Modelling batch as a covariate in the test avoids both problems.

**Across ten simulated datasets** (seeds 0–9, strong confounding; mean ± standard deviation):

| Method | Recall | FDR |
|---|---|---|
| Batch ignored | 0.97 ± 0.01 | 0.94 ± 0.00 |
| ComBat without group | 0.67 ± 0.25 | 0.00 ± 0.00 |
| ComBat with group kept, then t-test | 1.00 ± 0.00 | 0.70 ± 0.13 |
| **Linear model with batch covariate** | **0.98 ± 0.01** | **0.05 ± 0.01** |

On all ten datasets the linear model keeps recall at 0.96 or above and FDR at 0.07 or below. Naive ComBat never produces a false positive, but its recall ranges from 0.24 to 0.98 depending on how the batches fall. The other two methods always have an FDR of 0.45 or more.

**Classification (5-fold CV AUC)**

| Labels | Selection inside folds | Selection on all data (leaky) |
|---|---|---|
| Real case/control | 1.00 | 1.00 |
| **Random** (no signal) | **0.44** | **0.98** |

With random labels there is nothing to learn, yet selecting CpGs on all samples before cross-validation gives AUC 0.98 (0.96 ± 0.05 across ten datasets, against 0.54 ± 0.07 with selection inside folds). Selection must happen inside each fold.

**Weak signal.** The real-label AUC of 1.00 above reflects a strong simulated signal (200 DMPs). With 25 DMPs and small effects (M-value shifts of 0.15–0.35), closer to an underpowered study, ten datasets give:

| | Mean ± SD |
|---|---|
| AUC, selection inside folds | 0.80 ± 0.08 |
| AUC, selection on all data (leaky) | 0.93 ± 0.06 |
| AUC, random labels, inside folds | 0.51 ± 0.06 |
| DMP recall, linear model with batch | 0.08 ± 0.09 |
| DMP FDR, linear model with batch | 0.12 ± 0.30 |

The classifier still separates cases from controls, but leaky selection inflates the AUC by about 0.12, and very few individual CpGs reach FDR < 0.05. With so few calls, a single false positive moves the FDR a lot, hence its large spread.

**Checking a written summary against the data**

A correct three-gene summary passes. A summary with three injected errors (wrong direction, wrong Δβ, a gene with no significant CpG) is rejected with all three errors named. Any claim the analysis does not support is flagged before the summary is used.

![PCA before and after batch correction](results/pca_batch.png)

## Limitations
- Simulated data; real arrays have probe cross-reactivity, SNP-affected probes, sex chromosomes and cell-type composition, which are not modelled.
- The normalisation is a simplified BMIQ-style quantile match, not BMIQ, SWAN or Noob.
- The ComBat implementation shrinks batch means only (not variances).

## Reproducing the results

```bash
pip install -e . pytest
pytest -q
python run_all.py
```

`run_all.py` reproduces every number above in about 10 seconds and writes `results/results.json` (ten-seed results under `over_seeds`) and the PCA figure.

## References
Du et al. (2010), *Comparison of Beta-value and M-value methods*. Johnson, Li & Rabinovic (2007), *ComBat*. Teschendorff et al. (2013), *BMIQ*. Nygaard, Rødland & Hovig (2016), *Methods that remove batch effects while retaining group differences may lead to exaggerated confidence in downstream analyses*. Benjamini & Hochberg (1995).
