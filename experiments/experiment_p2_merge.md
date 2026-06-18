# P-2 (merge / C2) — full MEASURED study on real SD1.5 adapters

**Date:** 2026-06-08. **System:** GeoPaRa. **GPU:** A100-40G, isolated geopara_research/ (the_offer / any
existing data untouched). Built from scratch (no PaRa repo / SD base on server). **MEASURED; no fabrication.**
Reproduce: `ablations/{para_sd15,train_all_missing,merge_p2,merge_p2_3concept,merge_hq_3concept,e_order,e_rank_sweep,p2_geomerge_numeric}.py`.

## Pipeline + reproduction gate (PASSED)
SD1.5 + reductive adapter `y=h−Q(Qᵀh)` on 128 attn Linears (clean reimplement from PaRa spec; PaRa's
best subset is ExCA — comparison shares the same Qᵢ so it is robust to the subset). HQ sampler:
DPM++ 2M Karras, 50 steps, negative prompt. **Single-concept gate PASSED** (measured, qualitative):
`sks dog`→ the specific corgi, `sks sunglasses`→ the specific pink sunglasses, both with prompt control
⇒ Qᵢ valid ⇒ merge comparison legitimate. (`samples/dog_HQ.png`, `sunglasses_r4_grid.png`.)

## C2 theory — numerically validated (model-independent)
`geo_merge` = the Ky-Fan optimum `P*=top-r'(Σ wᵢ QᵢQᵢᵀ)`: minimizes Σwᵢ‖P−Pᵢ‖²_F in **200/200**
random trials; closed-form == measured; P5 generalization (ws=1,r'=Σrᵢ ⇒ span = concat+QR), SVD
fast-path == eigh, uniqueness iff λ_{r'}>λ_{r'+1}. (`p2_geomerge_numeric.py`.)

## Captured-energy on REAL trained Qᵢ (min per-concept ‖Q*ᵀQᵢ‖²/rᵢ; same Qᵢ both methods)

| setting | GeoMerge (min) | γ-cap (min) | Δ |
|---|---:|---:|---:|
| 2-concept, rank4, r'=4 | **0.971** | 0.895 | +0.076 |
| 3-concept, rank4, r'=8 | **0.994** | 0.931 | +0.063 |

**Rank sweep** (3-concept; does the advantage grow with rank?) — `e_rank_sweep.json`:

| rank | compress Σrᵢ→r' | GeoMerge min | γ-cap min | Δ(Geo−γ) |
|---:|---|---:|---:|---:|
| 4 | 12→4 | 0.960 | 0.890 | **+0.070** |
| 8 | 24→8 | 0.973 | 0.923 | +0.049 |
| 16 | 48→16 | 0.981 | 0.946 | **+0.035** |
| any | →Σrᵢ (full union) | 1.000 | 1.000 | +0.000 (P5) |

**The advantage is small (~3–7%) and SHRINKS with rank** — it is not a small-rank artifact; it is
robustly marginal. Reason: real per-concept reductive subspaces **overlap** (all from the same W₀),
so the union has low effective rank and γ-cap's concat+QR truncation loses little.

## Order-invariance (a clean qualitative win) — `e_order_metrics.json`
γ-cap depends on concat order: whichever concept is **last is starved** (per-concept fidelity range
~0.07, std ~0.03 across the 6 orderings). **GeoMerge is identical regardless of order (std = 0)** by
construction (eigendecomposition of an order-independent sum). This is a real robustness advantage
independent of mean quality.

## HQ visual result — NO visible superiority
At rank 16 under aggressive compression (48→16), both GeoMerge and γ-cap render **clean, recognizable**
corgi + sunglasses + backpack (HQ sampler). The captured-energy balance gap does **not** translate to a
visible quality/retention difference. (`samples/p2_3concept_r16_rp{16,24}_HQ.png`, `p2_3concept_decisive.png`.)

## Verdict for C2 (go/no-go)
- **Strengths (real):** provably globally-optimal merge (Ky Fan), strictly generalizes concat+QR (P5),
  **order-invariant** (γ-cap is not), measurably more **balanced** per-concept retention.
- **Weakness (honest):** the empirical advantage over γ-cap is **small (~3–7% captured energy, no visible
  image win) and does not grow with rank** — because real personalization subspaces overlap, making the
  naive baseline strong. The synthetic "γ-cap drops a concept (0.12)" requires orthogonal subspaces that
  real adapters don't have.
- **Read:** C2 does **not** clear "肉眼+指标都明显的赢" as an AAAI empirical headline. It is a clean
  **theory + robustness (order-invariance)** contribution. ⇒ leans toward a focused/theory framing or CVPR,
  unless paired with a strong C1 (training-geometry) win — see `experiment_p1_train.md`.

## Honesty notes
All numbers MEASURED (real renders / real eigh-SVD on trained Qᵢ). Rank ∈ {4,8,16}, 2–3 concepts.
Anonymized (GeoPaRa). The order-invariance win and the optimality/P5 generalization are the most
defensible C2 claims; the empirical-superiority claim is not supported at the scales tested.
