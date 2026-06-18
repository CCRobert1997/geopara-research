# P-1 (training / C1) — MEASURED: GeoPaRa(Stiefel) vs vanilla PaRa

**Date:** 2026-06-08. **System:** GeoPaRa. **GPU:** A100-40G, isolated. **MEASURED; no fabrication.**
**Claim under test (P3):** C1 does NOT change the hypothesis class → expect **quality parity**; the
benefit is **optimization geometry** (conditioning / stability / seed variance). Reproduce:
`ablations/run_p1.py` (base) + `ablations/run_p1_lr.py` (lr robustness).

## Base (dog, rank 4, lr 1e-4, 600 steps, 3 seeds)

| | final loss (mean±std) | cond(B) | steps-to-target | 
|---|---|---:|---:|
| vanilla PaRa | 0.1265 ± 0.0295 | 1.026 | 109.3 |
| **GeoPaRa (Stiefel)** | 0.1304 ± 0.0292 | **1.000** | 109.7 |

- **Quality parity (P3) confirmed:** loss curves essentially identical (0.127 vs 0.130, within seed
  noise); seed-std identical (0.029); steps-to-target identical (110). GeoPaRa does not hurt.
- **Conditioning:** vanilla B **drifts** (cond 1.000→1.026 monotonically over training,
  `fig_p1_train.png`); GeoPaRa stays **exactly 1.000** (orthonormal by construction). The mechanism
  is real and visible — but the magnitude at standard settings is small.

## lr-robustness (the decisive C1 stress test) — `p1_lr_robust.csv`

| lr | vanilla cond(B) | GeoPaRa cond(B) | vanilla loss | geo loss | either diverged? |
|---:|---:|---:|---:|---:|---|
| 1e-3 | 1.209 | **1.000** | 0.184 | 0.194 | no |
| 3e-3 | 1.374 | **1.000** | 0.182 | 0.193 | no |
| 1e-2 | 1.378 | **1.000** | 0.182 | 0.190 | no |
| 3e-2 | 1.416 | **1.000** | 0.183 | 0.186 | no |

- **The conditioning gap GROWS with lr** (vanilla 1.21→1.42; GeoPaRa flat at 1.000) — GeoPaRa's
  guaranteed conditioning is increasingly distinct under aggressive optimization. C1 mechanism: real.
- **But there is no practical payoff at these settings:** vanilla never **diverges** (stable to lr=3e-2),
  and its loss is comparable-or-slightly-lower than GeoPaRa. So perfect conditioning does not rescue
  stability or improve quality here — because vanilla simply doesn't break.

## Verdict for C1 (honest)
- **Strengths (real):** P3 quality parity confirmed; GeoPaRa guarantees `cond(B)=1` exactly and removes
  the GL(r) gauge; the conditioning advantage over vanilla **widens with lr** (mechanism demonstrated).
- **Weakness:** at pilot scale the conditioning benefit has **no clear practical payoff** — vanilla's B
  drifts only mildly (cond ≤1.42) and never diverges, so GeoPaRa's perfect conditioning doesn't translate
  into better loss / faster convergence / averted divergence. **No empirical win, only parity + a cleaner
  geometry.**
- Could still matter at: much longer training, far higher lr where vanilla truly diverges, or larger
  rank where B's gauge freedom is larger — untested. The robustness argument (guaranteed conditioning)
  is qualitative.

## Honesty notes
All MEASURED (real SD1.5 training, 3 seeds base + 4 lr points). Anonymized (GeoPaRa). Quality parity is
a genuine positive (C1 costs nothing); the conditioning/stability *advantage* is real-but-marginal at
tested scales — consistent with the C2 finding.
