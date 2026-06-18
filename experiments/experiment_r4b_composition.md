# Round 4b — EXPANDED composition battery (29 tasks, 8 seeds, extreme r'=2)

Follow-up to R4 to (a) produce many composite grids to pick paper figures from, (b) tighten the noise band
(8 seeds → ±0.125), (c) probe extreme compression (r'=2). Same guardrails: reuse indep Qᵢ (NO retrain),
**same Qᵢ for GeoMerge / γ-cap / naive**, SD1.5 + HQ DPM++, measured, honest, negatives reported.
29 tasks × {2–3 budgets} × 3 methods × 8 seeds → **87 task×budget cells, 87 labeled grids**
(`samples/r4b_*.png`, `results/r4b_composition.json`).

## Headline — the larger sample changes R4's read

| | R4 (4 pairs, 5 seeds) | **R4b (29 tasks, 8 seeds)** |
|---|---|---|
| mean Δ all-present (geo − γcap) | −0.032 | **+0.068** (≈3.5σ > 0) |
| cells: win(≥.125) / tie / loss(≤.125) | 3 / 17 / 5 | **41 / 28 / 18** |
| per group mean Δ | — | A obj+obj **+0.037** · B content+style **+0.122** · C k=3 −0.058 · D k=4 **+0.208** |

R4's "no difference" was **underpowered**. With more concepts + seeds, a **modest, real positive tilt**
emerges — and it is **concept-dependent and noisy**, not a clean sweep. The effect concentrates exactly
where the theory predicts **starvation pressure**: content+style (B), high concept count (D, k=4), and
tight budgets — while object+object at loose budget stays floored (both render both concepts).

## Visible wins — verified by eye (γ-cap drops a concept, GeoMerge keeps all)
- **k=3, tight r'=4 — `dog+sunglasses+teapot` (Δ +0.625):** γ-cap tiles frequently miss the dog OR the
  teapot; GeoMerge keeps all three. **The clearest visible starvation win → main-text Figure 1 candidate.**
  (`samples/r4b_C_dog+sunglasses+teapot_r4.png`; also r'=8 Δ +0.500.)
- **content+style — `sunglasses+watercolor` (Δ +0.625 @ r'=8, +0.500 @ r'=4):** GeoMerge keeps the
  **watercolor style strong**; γ-cap renders the sunglasses more photographically (style weakened).
  (`samples/r4b_B_sunglasses+watercolor_r8.png`; `sunglasses+sketch`, `candle+sketch` similar +.25–.375.)
- **k=4 — `dog+sunglasses+backpack+teapot` (Δ +0.375 @ r'=4 and r'=16):** GeoMerge retains more of the four.
- **extreme r'=2 — `sunglasses+teapot`: γ-cap all-present → 0.000, GeoMerge 0.500.** Hard compression is
  where concat+QR truncation visibly fails.

## Honest counterexamples (reported, not hidden)
- **`dog+candle` r'=8 (Δ −0.750):** GeoMerge **drops the candle**, γ-cap keeps both. A real loss.
- **`dog+teapot+candle` (k=3): GeoMerge loses across budgets** (−0.25 / −0.25 / −0.50).
- **`rc_car+backpack` r'=8 (−0.50)**, `sunglasses+backpack+teapot` r'=12 (−0.25), `rc_car+sunglasses` (−0.25).

So the claim is **not** "GeoMerge always wins composition." It is: **under starvation pressure (k≥3, tight
budget, content+style) GeoMerge keeps multiple concepts in-frame more often than γ-cap (41 vs 18 cells,
several visible), but the per-concept outcome is noisy with genuine counterexamples** — consistent with the
generative floor still dominating the easy regime (object+object, loose budget = floored ties).

## Tight-budget nail-down (24 seeds, paired bootstrap 95% CI) — `results/nail_tight_kge3.json`

R4b's per-cell counts (41 wins / 18 losses) come from a coarse 8-seed metric. To test whether the **claimed
tight-budget regime** stands on its own, all 7 k=3/k=4 tasks were re-run at the tight budgets (r'=4 primary,
+ r'=6/8) with **24 seeds** and **paired per-seed Δ + bootstrap CI**. Result:

**r'=4 subset (7 tasks): mean Δ = +0.095, 95% CI [−0.036, +0.220] → crosses 0 (not significant).**
5/7 tasks lean positive; **1 significant-positive** (`dog+sunglasses+teapot` Δ+0.375, CI [+0.167,+0.583]),
**0 significant-negative** at r'=4. Secondary budgets: `k4 dog+teapot+candle+sunglasses` r'=8 **SIG +**
(Δ+0.333); `dog+teapot+candle` r'=6 **SIG −** (Δ−0.375, a real counterexample).

**This means the tight-budget edge is concept-dependent, NOT a subset-level statistical win.** Do not claim
"GeoMerge wins composition under tight budget" generally — the subset CI includes 0 and a significant
counterexample exists.

## VERDICT (updates R4; refined by nail-down)
**Concept-dependent composition edge — significant for some compositions, not a general win.** Honest claim:
*"Under tight budget GeoMerge significantly improves concept retention for some compositions (Fig 1
`dog+sunglasses+teapot` Δ+0.38 all-present, 95% CI [+0.17,+0.58], 24 seeds; k=4 Δ+0.33 sig), preventing the
concept-dropout concat+QR exhibits; the effect is concept-dependent — the tight-subset average leans
positive (+0.10) but is not significant, and some sets (`dog+teapot+candle`) favor concat+QR."*
→ **Fig 1 is a valid *qualitative* illustration ("GeoMerge *can* prevent dropout"), NOT the basis for a
general quantitative claim.** High-res Fig 1: `samples/fig1_dog_sun_teapot_r4_highres.png` +
full-res panels `samples/fig1/` (GeoMerge all-present 0.92 vs γ-cap 0.33, 12 seeds @ 50 steps).

## Figure recommendations (for local picking)
- **Main-text Figure 1 (composition) candidate:** `samples/r4b_C_dog+sunglasses+teapot_r4.png` — k=3 tight
  budget, γ-cap drops a concept / GeoMerge keeps three. (Alt: keep the §O subspace curve as Fig 1 and put
  this grid first in the appendix — your call; both are defensible.)
- **Content+style appendix figures:** `r4b_B_sunglasses+watercolor_r8`, `r4b_B_sunglasses+sketch_r8`,
  `r4b_B_candle+sketch_r4`.
- **Scale / extreme-budget appendix:** `r4b_D_dog+sunglasses+backpack+teapot_r4`, `r4b_A_sunglasses+teapot_r2`.
- **Honesty/limitations figure:** `r4b_A_dog+candle_r8` (the counterexample) — include to show the edge is
  not universal.
- **Floored "both work" baseline:** `r4b_A_dog+sunglasses_r8`, `r4b_B_dog+watercolor_r8`.

## Caveats
- "all-present" is a coarse CLIP-presence proxy (±0.125 at 8 seeds); **hybrid-artifact rate and N≈20 human
  eval remain a local human follow-up — not auto-fabricated here.** Per-concept presence / CLIP-I / DINO-I
  for every cell are in `results/r4b_composition.json`.
