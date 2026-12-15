"""Check an AI-written (or human-written) summary of results against the data.

Every claim of the form `GENE0123 ... hypermethylated|hypomethylated (Δβ = 0.21)` is
checked: the gene must have a significant CpG, the direction must match, and the
stated Δβ must be within tolerance of the measured value. Unsupported genes,
wrong directions and wrong numbers are reported, so a language model may draft the
text but cannot introduce facts the analysis does not support.
"""
import re
import numpy as np

CLAIM = re.compile(r"(GENE\d{4})[^.;]*?\b(hyper|hypo)methylat\w*[^.;]*?(?:Δβ|delta beta)\s*=\s*([-+]?\d*\.?\d+)", re.I)


def gene_table(gene, delta_beta, q, alpha=0.05):
    """Per gene: the most significant CpG's Δβ, if any CpG is significant."""
    table = {}
    for g in np.unique(gene[(q < alpha) & (gene != "")]):
        s = (gene == g) & (q < alpha)
        j = np.flatnonzero(s)[np.argmin(q[s])]
        table[g] = float(delta_beta[j])
    return table


def check_summary(text, table, tol=0.03):
    issues, checked = [], 0
    for g, direction, val in CLAIM.findall(text):
        checked += 1
        g = g.upper(); val = float(val)
        if g not in table:
            issues.append(f"{g}: no significant CpG supports this gene")
            continue
        obs = table[g]
        if (direction.lower() == "hyper") != (obs > 0):
            issues.append(f"{g}: says {direction}methylated but measured Δβ = {obs:+.3f}")
        if abs(abs(val) - abs(obs)) > tol:
            issues.append(f"{g}: says Δβ = {val} but measured {obs:+.3f}")
    return dict(claims=checked, issues=issues, ok=not issues and checked > 0)
