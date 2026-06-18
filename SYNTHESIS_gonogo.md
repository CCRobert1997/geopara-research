# GeoPaRa — pilot synthesis & go/no-go (2026-06-08, measured)

**Scope:** full pilot for both contributions on real SD1.5 personalization, isolated `geopara_research/`,
built from scratch (no PaRa repo/SD on server). **Everything MEASURED; honest, no fabrication.**
Reproduction gates passed (single-concept personalization works). HQ sampler (DPM++2M Karras/50/neg)
fixed the earlier quality issue.

## The two contributions — what's real vs what's marginal

### C2 (merge — the intended headline)  → `experiments/experiment_p2_merge.md`, `figures/fig_c2_*.png`
- **Real (theory):** `geo_merge` is the Ky-Fan global optimum (numeric 200/200); strictly generalizes
  concat+QR (P5); **order-invariant** (γ-cap is not — γ-cap starves whichever concept is concat'd last,
  std~0.03; GeoMerge std=0). These are clean, defensible.
- **Marginal (empirical):** on real trained Qᵢ, GeoMerge's min per-concept captured energy beats γ-cap
  by only **~3–7%**, and the gap **shrinks with rank** (rank4 +0.07 → rank16 +0.03); at HQ the two are
  **visually indistinguishable** (both render all concepts cleanly even at 48→16 compression).
  Cause: real per-concept reductive subspaces **overlap** (shared W₀) → γ-cap retains concepts well →
  the baseline is strong. The dramatic synthetic starvation (γ-cap→0.12) needs orthogonal subspaces.

### C1 (training)  → `experiments/experiment_p1_train.md`, `figures/fig_p1_*.png`
- **Real:** P3 quality parity confirmed (loss/seed-var/steps-to-target identical to vanilla); GeoPaRa
  guarantees `cond(B)=1`; vanilla B drifts (cond 1.00→1.03 std-lr, growing to **1.42 at high lr** while
  GeoPaRa stays 1.000 — the conditioning advantage **widens under stress**).
- **Marginal:** no practical payoff — vanilla never **diverges** (stable to lr=3e-2) and its loss is
  comparable-or-lower, so perfect conditioning rescues nothing measurable at pilot scale.

## Go/no-go read (against the proposal's own rule)
Proposal: *"P-2 跑出肉眼+指标都明显的赢 → 硬冲 AAAI; 两者都不显著 → 不硬冲, 转 focused/CVPR."*
**Measured outcome: neither C2 nor C1 shows a clear "肉眼+指标都明显的赢" at pilot scale.** Both are
**theoretically clean but empirically marginal** — the PaRa baselines (γ-cap merge, free-B training) are
stronger in practice than the synthetic intuition assumed.

⇒ **Leans NO-GO for an AAAI submission headlined on empirical superiority.** Honest recommendation:
1. **Reframe as a theory + robustness contribution** — provably-optimal, order-invariant merge +
   guaranteed-conditioning training, *with* the honest finding that on real overlapping adapters the
   practical gap to the naive baseline is small. This is a *clean, correct, and useful* result (it tells
   the field the simple baseline is near-optimal when subspaces overlap) but is a **focused/workshop or
   CVPR** story, not an AAAI "we beat everything" headline.
2. **OR** invest in the regimes that *could* surface a win before committing (all untested):
   - merge with **near-orthogonal** concepts (very different domains) where overlap is low → γ-cap should
     visibly starve; — **higher concept counts (5–8)**; — **much longer/aggressive training** where vanilla
     B truly diverges and GeoPaRa's stability rescues it. If any of these gives a clear win, GO.

## Genuine positives to keep regardless of venue
- C2 optimality + P5 generalization (proven + numerically confirmed).
- **Order-invariance** of GeoMerge (γ-cap's order-dependence is a real, demonstrable flaw).
- C1 P3 **quality parity** (GeoPaRa costs nothing) + guaranteed conditioning (gap grows with lr).

## Deliverables (all isolated, measured)
- experiments/: `experiment_p2_merge.md`, `experiment_p1_train.md` (this synthesis on top).
- ablations/: para_sd15, train_para/train_all_missing/run_p1/run_p1_lr, merge_p2/merge_p2_3concept/
  merge_hq_3concept, e_order, e_rank_sweep, p2_geomerge_numeric, sample_hq, make_figs.
- results/: e_rank_sweep.json, e_order_metrics.json, p2_*_metrics.json, p1/*.csv, p1_summary.json, p1_lr_robust.csv.
- figures/: fig_c2_ranksweep, fig_c2_order, fig_p1_train, fig_p1_lr.
- samples/: gate grids + HQ merge grids (p2_3concept_r16_rp16_HQ.png etc.).
- ckpts/: per-concept Qᵢ at rank 4/8/16 (+ p1 ckpts).

---

# FINAL BOUNDED ROUND (2026-06-08) — pre-registered GO/NO-GO → **NO-GO**

Ran the one agreed round (R1 content+style separation + R2 many-concept) against pre-registered
criteria. **No regime-fishing; this is the decision.** (`experiments/experiment_r1_contentstyle.md`,
`experiment_r2_manyconcept.md`, `figures/fig_r1_overlap.png`.)

- **R1 (decisive):** the predicted "separation regime" **does not exist** — content+style reductive
  subspaces overlap ~**0.90**, the same as object+object (no low-overlap pairs; reductive adapters
  intrinsically pick dominant-W₀ directions regardless of semantics). R1 image **Δmin-CLIP-I ∈
  {−0.010, +0.013, −0.006, 0.000}** (γ-cap marginally better/tied) — **far below the +0.05 GO bar.**
  ⇒ R1 **NO-GO**.
- **R2:** worst-concept captured-energy rescue marginally clears 0.05 at aggressive compression, **but
  γ-cap order-std is negligible (0.002–0.004)** (overlap → order doesn't matter) and the captured gap
  doesn't reach images. ⇒ R2 **NO-GO**.
- **Tier 2 (cross-method) NOT built** — gated on Tier 1 GO, which did not occur.

## DECISION: **NO-GO for an AAAI empirical headline.** Reframe (per the agreed rule, no further fishing).
Recommended framing — a **principled-method / theory + robustness** paper:
1. **Provably-optimal, order-invariant multi-concept merge** (Ky-Fan; strictly generalizes concat+QR / P5).
2. **C1 free + guaranteed conditioning** (P3 quality parity; cond(B)≡1, gap grows with lr).
3. **The honest, credible negative as a contribution:** reductive personalization subspaces *intrinsically
   overlap (~0.9) across all concept types* (measured, `fig_r1_overlap.png`), which is **why** the naive
   concat+QR baseline is near-optimal and bounds any optimal-merge gain — a useful, generalizable insight.
Target: AAAI principled-method track *or* a focused venue. Do **not** claim empirical superiority over
γ-cap / ZipLoRA / OrthAdapt (untested for the latter, gated out; the former is matched, not beaten).

---

# ROUND 3 (2026-06-08) — orthogonalized training (engineer separation) → **NO-GO (final)**

Method change, not regime-fishing: orthogonalize reductive subspaces during training to create the
separation that (we thought) didn't exist, giving the optimal merge headroom.
(`experiments/experiment_r3_ortho.md`, `figures/fig_r3_ortho.png`.)

- **Correction:** Round 1-2's "~0.9 intrinsic overlap" was a **shared-init-seed artifact**. Independent
  init ⇒ overlap **0.014**; the penalty drives it to **0.000** cheaply (loss 0.125→0.128). Separation is
  the default. (Bankable finding.)
- **Criterion (i):** but orthogonal/joint training **costs per-concept fidelity** — min CLIP-I
  0.787→**0.722** (−0.065), persisting at a fair 800-steps/concept budget → **fails the −0.03 bar.**
- **Criterion (ii):** even with orthogonal concepts, rank-budget merge Δmin-CLIP-I = **−0.014 (r'=16),
  +0.046 (r'=24)** — below the +0.05 bar and **not visually distinguishable**. **Structural reason
  (bankable):** γ-cap's *starved* concept doesn't collapse in image space — the frozen base model + the
  prompt produce a generic version (CLIP-I **floor** ~0.7), so the optimal-merge gain is floored ~+0.04.
- **(iii)** not reached (gated on Tier-1 GO).

## FINAL DECISION: **NO-GO.** Stop and bank (per the agreed discipline — no further rounds).
The project yields **clean, honest findings worth banking / a focused-venue / principled-method note**,
not an empirical-superiority headline:
1. Provably-optimal, order-invariant restriction-merge (Ky-Fan; generalizes concat+QR).
2. C1 free + guaranteed conditioning (P3 parity).
3. The init-seed overlap correction + the orthogonalization Pareto (separation is cheap but costs fidelity).
4. The **CLIP-I floor** insight: restriction-merge methods are near-tied in image space because the base
   model fills in starved concepts generically — explains why optimal ≈ naive in practice.
These are correct and useful (they tell the field *why* the simple baseline is hard to beat here), but
do **not** support an empirical "we win" claim. **Decision: bank; do not invest further.**


---

# APPENDIX BATTERY (2026-06-08, ~12h autonomous block) — supports the NO-GO, adds one nuance

Built a large measured supplementary (`APPENDIX.md`, 28 sections A–X + 18 figures, all isolated/measured,
no fabrication) at the user's request for 8+ appendix pages. It **confirms and enriches** the NO-GO read
above — it does **not** overturn it. Highlights:

- **Subspace contribution is now bulletproof** (independent init): worst-concept captured-energy Δ
  **+0.53…+0.70** (§C/§E/§O); GeoMerge beats even the **oracle-best γ-cap ordering** by +0.55–0.57 (§X) —
  the win is fundamental to truncation, not a weak/unlucky baseline.
- **Theory at scale** (§H): GeoMerge = Ky-Fan optimum, **100% win over 66 compressive configs** (d≤1024),
  closed form exact to 7×10⁻³.
- **NEW NUANCE (the one thing Round 3's CLIP-I-only view missed):** at **rank 16**, worst-case **DINO-I
  (identity)** is consistently positive — **mean Δ +0.099, 8/9 configs** (§D′), up to **+0.152** in
  specific k=4 cases, seed-robust (§Q). The CLIP-I floor (Round 3) still holds, but **identity is the
  metric where the optimal merge measurably helps**, and the help **grows with rank** (more subspace per
  concept ⇒ floor easier to exceed). This is a *modest* win (+0.10), not a "明显的赢", so the headline
  decision is unchanged — but it's the regime a reframed paper should foreground.
- **Breadth for the appendix:** weighted control k=2/3 (§F/§R), data-efficiency (2 imgs suffice, §Y),
  per-layer uniformity (§U), all-pairs orthogonality heatmap (§T), sampler-robustness (§S, spread 0.007),
  training ablations (§J), full 8-concept×rank fidelity (§K2), qualitative galleries (§L/§V/§P).

**Decision: still NO-GO for an empirical-superiority headline; the material strongly supports the
*principled-method + honest-analysis* framing.** The DINO-I/rank-16 nuance is the strongest positive to
lead the reframed empirical section with. No decision flipped without user sign-off.

## Correction to the appendix-battery "nuance" (after objects-only re-test, §Z)
The rank-16 DINO-I positive was initially read as "+0.099, 8/9 configs" from `benchmark_indep_r16.json`.
A clean **objects-only** re-test with error bars (`merge_seedvar_r16.json`, §Z) shows that number was
**inflated by including style concepts** (whose object-identity DINO-I is low/noisy and often the "worst
concept"). Honest corrected reading: worst-case DINO-I advantage is **real and seed-robust only at k≤4
(+0.05–0.08)** and **reverses at k=6** (objects-only). So the image-metric win is **weaker and more
regime-bound** than the first pass suggested — it does **not** strengthen the case toward GO. The
**subspace-level** superiority (§C/§H/§X) remains unconditional and bulletproof; that, plus the honest
generative-floor explanation, is the contribution. **NO-GO stands, on even firmer honest footing.**
