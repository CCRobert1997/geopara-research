# R3 — orthogonalized reductive training (engineer the separation) — MEASURED → NO-GO

**Date:** 2026-06-08. **System:** GeoPaRa. **GPU:** A100-40G, isolated. **MEASURED; pre-registered
criteria; negative result reported in full (Pareto both ends).** Reproduce: `ablations/{ortho_soft,
train_ortho,eval_ortho,merge_ortho}.py`.

## Method
Joint training of k=4 concepts (dog, sunglasses, backpack, watercolor), each a per-layer reductive
adapter `(I−QᵢQᵢᵀ)W₀`, with a coupling penalty: `L = Σᵢ L_diff,i + λ·Σ_{i<j}‖QᵢᵀQⱼ‖²_F` (push
subspaces orthogonal). Sweep λ. Merge under a **rank budget** r' < Σrᵢ (the regime where GeoMerge's
energy-optimal, order-invariant selection should beat γ-cap's order-truncation).

## ⚠ Correction to Round 1-2 (important, real finding)
Round 1-2 measured overlap **~0.9** and concluded reductive subspaces "intrinsically overlap." That
was an **init-seed artifact**: every single-concept adapter was trained from the *same* `manual_seed(0)`
init, so they stayed correlated. With **independent init** (joint training, λ=0) the overlap is **0.014**
— random r-dim subspaces overlap ≈ r/d naturally. **Separation is the default, not the exception.**

## λ–overlap–fidelity Pareto (`results/ortho_lambda_sweep.json`)

| λ | overlap | per-concept loss (mean) |
|---:|---:|---:|
| 0 (independent init) | 0.014 | 0.125 |
| 0.3 | **0.000** | 0.128 |
| 1–10 | 0.000 | 0.128 |

Separation is **cheap to drive to exactly 0** (λ≥0.3) at negligible *training-loss* cost.

## Criterion (i) — per-concept fidelity (CLIP-I), fair budget (800 steps/concept)

| | dog | sunglasses | backpack | watercolor | **min** | mean |
|---|---:|---:|---:|---:|---:|---:|
| vanilla (separate) | 0.923 | 0.890 | 0.882 | 0.787 | **0.787** | 0.871 |
| ortho λ=1.0 | 0.824 | 0.765 | 0.800 | 0.722 | **0.722** | 0.778 |

**ortho min 0.722 vs vanilla−0.03 = 0.757 → FAIL by 0.035.** The drop (−0.065) persists at the fair
budget — it is the **orthogonality/joint-training cost**, not under-training. (i) **FAIL** as measured
at the orthogonal setting; separation is real but it *does* cost per-concept fidelity.

## Criterion (ii) — rank-budget merge GeoMerge vs γ-cap (orthogonal concepts, fair budget)

| budget r' (Σ=32) | GeoMerge min | γ-cap min | **Δmin-CLIP-I** |
|---|---:|---:|---:|
| 16 | 0.691 | 0.705 | **−0.014** |
| 24 | 0.730 | 0.684 | **+0.046** |

Best Δmin = **+0.046 < the +0.05 GO bar**, and the grid (`samples/r3_merge_lam1.0_rp24.png`) shows
**no visually distinguishable difference** (both methods render comparable concepts; the worst concept,
watercolor, looks the same in both). (ii) **FAIL**.

### Why (ii) caps out — the structural insight (bankable)
Even when γ-cap *fully drops* a concept's subspace (orthogonal ⇒ captured energy → 0), its CLIP-I does
**not** collapse: the frozen base SD model + the text prompt still produce a *generic* version of the
concept (a CLIP-I **floor** ~0.68–0.71). So GeoMerge's balanced retention only buys back the gap between
"personalized" and "generic" on the worst concept — structurally **~+0.04 CLIP-I**, below a visible/GO
threshold. The optimal-merge advantage is real in *captured energy* but **floored in image space**.

## Pre-registered verdict
(i) FAIL (fidelity −0.065), (ii) FAIL (Δmin +0.046 < +0.05, not visible). (iii) not reached (gated).
⇒ **NO-GO.** Per the agreed discipline, this is the final round — stop and bank.

## Bankable assets (clean findings)
1. Provably-optimal, order-invariant restriction-merge (Ky-Fan; generalizes concat+QR / P5).
2. **Init-seed correction:** reductive-adapter overlap is an init artifact; independent init ⇒ natural
   near-orthogonality. Orthogonalization training drives overlap→0 cheaply but at a per-concept fidelity cost (Pareto).
3. **CLIP-I floor:** restriction-merge methods are near-tied in image space because the base model fills
   in starved concepts generically — explains why optimal merge ≈ naive in practice.

## Honesty notes
MEASURED (real renders, real CLIP, real eigh/SVD). Fair training budget (800/concept). Negative result,
both Pareto ends reported. Anonymized (GeoPaRa). No regime-fishing beyond this pre-registered round.
