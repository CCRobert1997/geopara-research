# GeoPaRa — Closed-Form Optimal Merging of Projection Adapters on the Grassmannian

Research code and measured results for the AAAI-27 paper *GeoPaRa: Closed-Form
Optimal Merging of Projection Adapters on the Grassmannian*.

**GeoMerge**, the merge rule the paper studies, is one eigendecomposition:
given per-concept orthonormal bases `Q_i` and weights `w_i`,

```
P* = top-r'(  sum_i w_i Q_i Q_i^T  )
```

It is the global optimum of the weighted projection-distance objective (Ky Fan),
is invariant to the order of the adapters, and coincides with PaRa's
concatenate-and-QR at the no-truncation boundary `r' = sum_i r_i`.

## Contents

| path | what it is |
|---|---|
| `GeoPaRa_extended_arxiv.pdf` | Extended version of the paper: main text **plus** the technical appendix and the reproducibility checklist. The proceedings version carries the main text and references only, so the `App. X` pointers in the published paper resolve here. |
| `APPENDIX.md` | The measured appendix results in markdown, with the protocol for each. |
| `ablations/` | The experiment code (71 Python + 11 shell scripts): merge rules, baselines, metric evaluation, ablations, SDXL port. |
| `experiments/` | One write-up per experimental round (`p1`, `p2`, `r1`–`r6`) recording what was run and what came out. |
| `_dl_sd15.py` | Helper for fetching the SD 1.5 base model. |

This is the research code as it was run, not a packaged library: scripts are
grouped by experiment rather than behind a single entry point.

## Two things to get right when reproducing

**1. Use independently initialised concept adapters.** Train each concept's
`Q_i` from its own initialisation. Independently initialised reductive subspaces
are near-orthogonal — mean pairwise overlap `||Q_i^T Q_j||_F^2 / r = 0.014`,
essentially the random floor `r/d`. An earlier shared-initialisation run gave
`~0.93` and that number is an artifact, not a property of the adapters; merge
comparisons run on such a batch do not reproduce the paper. Before any merge
experiment, compute the pairwise overlap over all concept pairs and check that
the off-diagonal mean is below `0.02`.

**2. Compare merge rules on the same trained `Q_i`.** GeoMerge, the
concatenate-and-cap baseline and the balanced allocation baselines must all
consume the same adapters; otherwise the comparison measures adapter quality
rather than the merge rule.

## What the paper does and does not claim

The subspace-level result is unconditional: no rank-`r'` projector captures more
weighted energy, for any ordering. The image-level effect is a redistribution
toward the worst concept rather than a uniform gain — it is modest in breadth,
reverses at higher concept counts, is bounded by the base model's generative
floor, and is comparable rather than dominant against additive-family merges.
The paper's claims are scoped to the rank-budgeted regime. See the extended
version for the full set of controls, including the ones that do not favour us.
