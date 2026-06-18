# Round 5 · E4 — C1 (training geometry) decide-its-fate STRESS test (SDXL)

**Question:** reviewers said (3 rounds) cond(B)≈1.42 is benign and C1 shows parity → no payoff. Last chance:
under SDXL + high rank {16,32} × aggressive LR {2e-4, 1e-3} × 2 seeds, does **vanilla PaRa (free B,
orthonormalized in forward)** actually DEGRADE (cond explodes / slower / higher seed-var / worse final), and
does **GeoPaRa (Stiefel Q, geoopt RiemannianAdam, cond(B)≡1 by construction)** MEASURABLY rescue it?
dog concept, 500 steps, target loss 0.09. MEASURED; `results/e4_c1stress.json`.

**Pre-registered:** some regime where GeoPaRa measurably beats vanilla on optimization/quality → cement C1;
full parity → cut C1 to a remark, headline only C2.

## Result (mean over 2 seeds)
| regime | cond(B) van / geo | final loss van / geo | steps-to-target van / geo |
|---|---|---|---|
| R16 lr2e-4 | 1.09 / 1.0 | 0.098 ± .005 / 0.104 ± .005 | 421 / 422 |
| R16 lr1e-3 | **1.67** / 1.0 | 0.096 ± .005 / 0.103 ± .005 | **267** / 421 |
| R32 lr2e-4 | 1.13 / 1.0 | 0.098 ± .005 / 0.105 ± .005 | 421 / 421 |
| R32 lr1e-3 | **1.90** / 1.0 | 0.096 ± .005 / 0.105 ± .005 | 421 / 421 |

## Findings
1. **The conditioning claim is REAL and scales with stress:** vanilla cond(B) drifts 1.09 → 1.67 (lr1e-3,r16)
   → **1.90** (lr1e-3, r32); GeoPaRa stays 1.0 by construction.
2. **But it buys NOTHING measurable:** in **every** regime vanilla reaches **slightly LOWER final loss**,
   **converges as-fast-or-faster** (R16 lr1e-3: vanilla 267 steps vs geo 421), and has **identical seed
   variance** (±0.005). Vanilla **never diverges or degrades** — cond ~1.9 is still well-conditioned and it
   trains fine, even marginally better. GeoPaRa's cond=1 guarantee produces **no optimization or quality
   payoff** at any rank/LR tested.

## VERDICT — **C1 = CUT** (pre-registered: full parity → remark)
Across the most aggressive regimes the result is **parity (vanilla marginally favored on optimization)**, the
4th consistent finding (3× SD1.5 + now SDXL stress). **Per the locked rule, cut C1 to a one-paragraph remark:**

> *"Training Q directly on the Stiefel manifold guarantees cond(B)=1, whereas free-B PaRa's cond(B) drifts
> with rank and learning rate (up to ~1.9 at rank 32, lr 1e-3). However this conditioning guarantee yields no
> measurable benefit: across rank {16,32} × LR {2e-4,1e-3}, free-B reaches equal-or-lower loss with
> equal-or-faster convergence and identical seed variance. We therefore report the Stiefel formulation as a
> clean, cost-free alternative with guaranteed conditioning, not as a source of empirical gain."*

**Headline keeps only C2** (the provably-optimal merge). The paper title's training half should be weakened
accordingly. This is the honest, decisive close on C1.
