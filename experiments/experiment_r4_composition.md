# Round 4 — synthetic multi-concept COMPOSITION (real same-frame composites)

**Goal (per brief):** supply the composite (two/three concepts in ONE frame) qualitative evidence a merge
paper must have — which the prior Figure 1 (`merge_gallery_geo_vs_gcap`, concepts drawn *separately*)
lacked — and honestly probe whether tighter budget / more concepts / content+style make a composition
difference *visible*.

**Setup (guardrails honored):** reuse already-trained **independent-init Qᵢ** (rank 8, NO retrain) — only
re-merge + re-render with composition prompts. **Same Qᵢ fed to all three methods.** SD1.5 + HQ DPM++
(matches main text), 5 render seeds/cell. **Measured; nothing cherry-picked; negatives reported.**
Methods: **GeoMerge** (Ky-Fan optimal) vs **γ-cap** (concat+QR+truncate) vs **naive** (stack both, full
span, no compression). Metric: per-concept CLIP **presence** (softmax vs "plain background" > 0.5) →
**all-present rate** over 5 seeds; per-concept CLIP-I / (DINO-I for objects). Budgets: A/B r'∈{4,8,12},
C r'∈{8,12} (k=2 ⇒ Σrᵢ=16; k=3 ⇒ Σ=24). `results/r4_composition.json`, `samples/r4_*.png`.

**Pre-registered "visible composition win":** some budget with GeoMerge all-present ≥ γ-cap **+0.20** AND
**visibly so** (γ-cap drops/distorts a concept while GeoMerge keeps both, no hybrid).

## Result — all-present rate, GeoMerge vs γ-cap (Δ = geo − γcap)

### A. object+object
| task | naive(full) | r'=4 geo/γ (Δ) | r'=8 geo/γ (Δ) | r'=12 geo/γ (Δ) |
|---|---|---|---|---|
| dog+sunglasses | 1.0 | 1.0/1.0 (0) | 1.0/1.0 (0) | 1.0/1.0 (0) |
| dog+backpack | 1.0 | 1.0/1.0 (0) | 1.0/1.0 (0) | 1.0/1.0 (0) |
| teapot+sunglasses | 0.4 | 0.4/0.6 (−.2) | 0.4/0.6 (−.2) | 0.4/0.4 (0) |
| rc_car+backpack | 1.0 | 0.6/0.4 (+.2) | 0.4/0.8 (**−.4**) | 0.6/0.4 (+.2) |

### B. content+style (the most-legible case; ZipLoRA/Orthogonal-Adaptation territory)
| task | r'=4 | r'=8 | r'=12 |
|---|---|---|---|
| dog+watercolor | 1.0/1.0 (0) | 1.0/1.0 (0) | 1.0/1.0 (0) |
| teapot+sketch | 1.0/1.0 (0) | 1.0/1.0 (0) | 1.0/1.0 (0) |
| backpack+watercolor | 1.0/1.0 (0) | 1.0/1.0 (0) | 1.0/1.0 (0) |

**Both methods compose content+style flawlessly at every budget (9/9 tied at 1.0).** Visual grids confirm:
GeoMerge, γ-cap and naive all render a watercolor-style dog / sketch teapot with content identity AND
style both present — no method drops either. (`samples/r4_B_*.png`.)

### C. k=3 (starvation most likely)
| task | r'=8 geo/γ (Δ) | r'=12 geo/γ (Δ) |
|---|---|---|
| dog+sunglasses+backpack | 0.8/1.0 (−.2) | 0.6/1.0 (**−.4**) | 
| dog+teapot+candle | 0.6/0.6 (0) | 0.8/0.6 (+.2) |

Visual grids: both GeoMerge and γ-cap render all three concepts; on dog+sunglasses+backpack γ-cap is if
anything *steadier*. No GeoMerge starvation advantage appears.

## Aggregate (25 task×budget cells)
- **mean Δ all-present (geo − γcap) = −0.032** (GeoMerge marginally *worse* on average).
- **17/25 cells tied (Δ=0)**; Δ>0 in **3**, Δ<0 in **5**; |Δ|≥0.20 wins **3** vs losses **5**.

## VERDICT — **no significant composition difference (generative floor)**
The automated flag tripped "+0.20 in 2 tasks", but those fail the pre-registered criterion's **"且肉眼可见"**
conjunct and are **not robust**: rc_car+backpack swings +0.2 / **−0.4** / +0.2 across adjacent budgets
(seed noise on a coarse 5-seed, ±0.2-granular metric), and every +0.20 is offset by an equal-or-larger
loss elsewhere (net mean Δ ≈ 0, slightly negative). The grids show **no concept actually dropped** by
either method in those cells. **Same-frame composition is limited by the generative floor exactly as the
single-frame analysis (§D) and the earlier composition probe (§G) found: the frozen base model renders all
prompted concepts, so the optimal merge and the naive concat+QR baseline yield comparable composites.**
This is the honest, consistent conclusion — *not* an empirical composition win.

## Deliverables / what this buys the paper
- **9 real same-frame composite grids** (`samples/r4_{A,B,C}_*.png`) — the composite evidence the paper was
  missing. These **ship to the appendix** regardless of verdict.
- **Figure 1 (main text) recommendation = plan B:** since no visible composition win, keep the **subspace
  trade-off curve** (`fig_captured_vs_budget.png`, §O — the clean, dramatic, *unconditional* GeoMerge
  dominance) as the main figure; move the composite grids to an appendix "real composition" section, with
  the honest one-liner "composition differences are subtle, bounded by the generative floor (cf. §D/§G)".
- **Best appendix composite figure:** `samples/r4_B_dog+watercolor.png` — cleanest, most legible "GeoMerge
  composes content ⊕ style" demonstration (both present, high quality); pair with the dog+sunglasses and
  k=3 grids as supporting.

## Honesty caveats
- **Hybrid-artifact rate and the N≈20 human eval are NOT performed here** (an automated agent only computed
  CLIP-presence + CLIP-I/DINO-I). They are a **local human follow-up**; no human/hybrid numbers are
  fabricated. The "all-present" rate is a coarse CLIP proxy with ±0.20 granularity at 5 seeds.
