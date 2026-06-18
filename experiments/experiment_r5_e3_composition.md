# Round 5 · E3 — composition breadth & robustness

**Goal:** turn the "+0.38 on one triple" into a distribution — does GeoMerge's worst-case composition edge
hold across many combos with an aggregate CI that excludes 0? **Pre-registered, locked criterion** (no
post-hoc moving): **E3 GO = GeoMerge wins worst-case all-present on >60% of combos AND aggregate 95% CI
excludes 0.**

**Protocol:** reuse independent-init Qᵢ (no retrain), same Qᵢ for GeoMerge & γ-cap, SD1.5 + HQ DPM++.
**24 pre-registered combos** (10 obj+obj, 8 content+style, 4 k=3, 2 k=4), **tight budget r'=4**, **24 seeds**,
paired per-seed Δ (geo all-present − γcap all-present) + seed-bootstrap 95% CI; aggregate = mean over combos
+ combo-bootstrap CI. `results/r5_e3_composition.json` (every Δ + CI). MEASURED; counterexamples reported.

## Aggregate result
| metric | aggregate Δ | 95% CI | verdict |
|---|---:|---|---|
| all-present | **+0.082** | **[+0.016, +0.148]** | **significant (excludes 0)** |
| worst-concept CLIP-I | **+0.021** | **[+0.009, +0.034]** | **significant (excludes 0)** |
| combos GeoMerge wins (all-present) | **14/24 = 58%** | — | **below 60% bar** |
| sig-positive / sig-negative combos | 2 / **1** | — | — |

**Locked criterion: CI conjunct PASSES, win-fraction conjunct FAILS (58% < 60%) → compound criterion fails
→ E3 = NO-GO.** The 60% bar was NOT relaxed to 58% (that would be post-hoc goalpost-moving).

## Honest interpretation
This is **not "effect absent / unstable"** — the aggregate is **statistically significant positive on both
metrics**. It is a **real but small effect, present in a bare majority (58%) of combos, not a clear-majority
sweep**, with a significant counterexample. Honest claim it supports:

> "Across 24 combos × 24 seeds at tight budget, GeoMerge shows a small but statistically-significant aggregate
> advantage in worst-case composition (all-present Δ+0.08, 95% CI [+0.02,+0.15]; worst-concept CLIP-I Δ+0.02,
> CI [+0.01,+0.03]), winning 58% of combos — measurable but modest, not a robust clear-majority win, with a
> significant counterexample (dog+candle)."

## Per-combo (all-present Δ = geo − γcap, 24 seeds; SIG = seed-bootstrap CI excludes 0)
| combo | k | Δ all-present | CI95 | worst-CLIP-I Δ |
|---|--:|--:|---|--:|
| dog+sunglasses | 2 | +0.000 | [+0.00,+0.00] | +0.027 |
| dog+backpack | 2 | +0.083 | [+0.00,+0.21] | +0.020 |
| dog+teapot | 2 | +0.083 | [−0.13,+0.29] | +0.067 |
| **dog+candle** | 2 | **−0.292** | [−0.50,−0.08] **SIG−** | +0.029 |
| sunglasses+backpack | 2 | +0.000 | [−0.21,+0.21] | +0.000 |
| sunglasses+teapot | 2 | +0.167 | [−0.13,+0.42] | +0.000 |
| backpack+teapot | 2 | +0.167 | [−0.04,+0.38] | +0.010 |
| teapot+candle | 2 | +0.000 | [−0.13,+0.13] | +0.003 |
| rc_car+backpack | 2 | +0.208 | [+0.00,+0.42] | +0.052 |
| rc_car+sunglasses | 2 | +0.167 | [+0.00,+0.38] | −0.017 |
| dog+watercolor | 2 | +0.000 | [+0.00,+0.00] | −0.015 |
| dog+sketch | 2 | +0.000 | [+0.00,+0.00] | −0.003 |
| teapot+watercolor | 2 | +0.000 | [+0.00,+0.00] | −0.002 |
| teapot+sketch | 2 | +0.083 | [+0.00,+0.21] | +0.015 |
| backpack+watercolor | 2 | +0.042 | [+0.00,+0.13] | +0.030 |
| **sunglasses+watercolor** | 2 | **+0.500** | [+0.29,+0.71] **SIG+** | +0.106 |
| candle+sketch | 2 | +0.125 | [−0.04,+0.29] | +0.006 |
| rc_car+watercolor | 2 | +0.000 | [+0.00,+0.00] | −0.024 |
| dog+sunglasses+backpack | 3 | +0.125 | [−0.13,+0.38] | +0.011 |
| **dog+sunglasses+teapot** | 3 | **+0.375** | [+0.17,+0.63] **SIG+** | +0.065 |
| dog+teapot+candle | 3 | −0.208 | [−0.42,+0.00] | +0.003 |
| sunglasses+backpack+teapot | 3 | −0.042 | [−0.33,+0.25] | +0.050 |
| dog+sunglasses+backpack+teapot | 4 | +0.208 | [−0.04,+0.46] | +0.063 |
| dog+teapot+candle+sunglasses | 4 | +0.167 | [−0.04,+0.42] | +0.006 |

## Decision-tree placement
E3 is **borderline-not-clean**: it fails the strict robustness bar (58% < 60%) but the aggregate effect is
**significant** (CI excludes 0). So it is neither "E3 稳" (clean GO) nor "E3 不稳" (effect absent). Whether the
paper survives now hinges harder on **E1 (does it replicate on SDXL — is the effect SD1.5-specific?)** and
**E2 (vs additive competitors ZipLoRA / Orthogonal Adaptation)**. (E1/E2/E4 not yet run.)
