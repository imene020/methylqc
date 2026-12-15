"""Quality control: detection p-values, sample call rate, outlier samples."""
import numpy as np


def mask_failed(beta, detp, threshold=0.01):
    b = beta.copy()
    b[detp > threshold] = np.nan
    return b


def sample_call_rate(beta):
    return 1.0 - np.isnan(beta).mean(axis=1)


def probe_call_rate(beta):
    return 1.0 - np.isnan(beta).mean(axis=0)


def outlier_samples(beta, z=3.5):
    """Robust outliers: median absolute deviation of each sample from the
    per-CpG median profile, flagged with a MAD-based z-score."""
    med = np.nanmedian(beta, axis=0)
    dist = np.nanmedian(np.abs(beta - med), axis=1)
    mad = np.median(np.abs(dist - np.median(dist))) * 1.4826
    score = (dist - np.median(dist)) / (mad + 1e-12)
    return score > z, score


def run_qc(beta, detp, det_thr=0.01, min_sample_rate=0.95, min_probe_rate=0.95):
    """Return (clean beta, kept sample mask, kept probe mask, report dict)."""
    b = mask_failed(beta, detp, det_thr)
    keep_s = sample_call_rate(b) >= min_sample_rate
    out, score = outlier_samples(b)
    keep_s &= ~out
    keep_p = probe_call_rate(b[keep_s]) >= min_probe_rate
    b = b[keep_s][:, keep_p]
    # impute remaining missing values with the probe median (documented choice)
    med = np.nanmedian(b, axis=0)
    r, c = np.where(np.isnan(b))
    b[r, c] = med[c]
    report = dict(samples_in=int(beta.shape[0]), samples_kept=int(keep_s.sum()),
                  probes_in=int(beta.shape[1]), probes_kept=int(keep_p.sum()),
                  outliers=int(out.sum()), imputed_values=int(len(r)))
    return b, keep_s, keep_p, report
