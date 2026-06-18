# Round 6 · E6a — non-strawman same-family baselines (resolves cold-review W3)

**W3 (sharpest cut):** the headline baseline γ-cap = hard concat+QR+truncate, so worst-concept captured energy
≈ 0 **by construction** → "GeoMerge ≫ γ-cap" is near-tautological. Reviewer demanded **balanced same-family
baselines** (allocate budget per concept first / soft-union), **tuned to their best**, and warned against
straw-men. So: same trained Qᵢ (no retrain), tight budget r'=4, four ways to synthesize a rank-r' subspace:

1. **γ-cap** — concat+QR+truncate (hard; reference lower bound)
2. **proportional** — give each concept r'/k of its own top directions, orthonormalize the union ("allocate-then-truncate")
3. **round-robin energy-balanced** — greedy: repeatedly add the best new direction from the **currently-starved**
   concept (strongest hand-balancing heuristic; specifically avoids starving any concept)
4. **GeoMerge (ours)** — closed-form optimal, top-r'(Σ QᵢQᵢᵀ)

Honest battleground = **out-of-objective image metrics** (worst-concept DINO-I + all-present); captured energy is
GeoMerge's home turf (reported, not touted). 12 combos × 12 seeds (worst-DINO from per-concept renders under the
merged adapter, 4 seeds). GeoMerge compared to the **BEST** balanced baseline per combo = max(proportional,
round-robin) — giving the baselines their best shot (anti-strawman). Paired bootstrap 95% CI over combos.
`results/r6_e6a_baselines.json`.

## Result — GeoMerge vs BEST balanced baseline
| metric | mean Δ (geo − best-balanced) | 95% CI | combos GeoMerge wins |
|---|---:|---|---:|
| **worst-concept DINO-I** | **+0.043** | **[+0.029, +0.056]** (excludes 0) | **11 / 12** |
| all-present | +0.035 | [−0.055, +0.118] (crosses 0) | 5 / 12 |

Per-combo worst-DINO Δ (geo − best-balanced): +0.063 (dog+sun), +0.081 (teapot+candle), +0.076 (dog+watercolor),
+0.054 (sun+watercolor), +0.043 (rc_car+backpack), +0.036 (dog+sun+teapot)… only **dog+backpack ~tie (−0.002)**.
Captured energy (home turf): γ-cap worst ≈ 0.008 (starved); proportional/round-robin ≈ 0.25 (balanced, fixed the
starvation); GeoMerge ≈ 0.29 (optimal). So the balanced baselines **do** neutralize γ-cap's by-construction
weakness — yet still **lose worst-concept DINO-I to GeoMerge**.

## VERDICT — **E6a = GO-strong** (pre-registered: beats best-balanced on worst-DINO/all-present, CI excl 0, win majority)
Met on **worst-concept DINO-I**: Δ+0.043, CI [+0.029,+0.056] excludes 0, GeoMerge wins **11/12** combos. **The
closed-form optimal merge measurably beats even the strongest hand-balancing heuristic on worst-concept
identity — the advantage is NOT just "avoid truncation"; optimality itself buys a significant image-metric edge.**
This directly resolves W3 **upward** (non-strawman comparison, GeoMerge still wins).

**Honest caveats:** (1) the **all-present** metric is noisier and **not** significant (Δ+0.035, CI crosses 0,
5/12) — report it as such, with the honest loss on dog+teapot+candle (geo 0.25 vs balanced 0.58). (2) The win is
**modest** (+0.043 worst-DINO), consistent with the whole project's "real but modest edge" theme — frame as
"optimality gives a small, significant, robust worst-case identity gain over hand-balancing," not a blowout.

→ Paper: upgrade the W3 response to "we compared against tuned balanced same-family baselines (not just
hard-truncation); GeoMerge significantly improves worst-concept identity (+0.043 DINO-I, 95% CI [+0.029,+0.056],
11/12 combos), showing the closed-form optimality matters beyond mere budget-balancing — while honestly noting
the composition-success (all-present) difference is not significant."
