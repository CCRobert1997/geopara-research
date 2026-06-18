# Round 5 · E1 — SDXL 1.0 reproduction (reviewer-named #1)

**Goal:** show the reductive-PaRa + GeoMerge effect is not SD1.5-specific by reproducing the core results on
**SDXL 1.0** (the backbone PaRa's paper used; a reviewer named it). Ported the dim-agnostic reductive adapter
(`para_sd15.PaRaLinear/inject`) to SDXL's dual-text-encoder + add_time_ids DreamBooth pipeline
(`train_sdxl.py`); 6 concepts (dog/sunglasses/teapot/backpack + watercolor/sketch styles), rank 8, 768px,
800 steps. Eval: `eval_sdxl.py`. Same Qᵢ for GeoMerge & γ-cap. MEASURED. `results/e1_sdxl_r8.json`,
`samples/sdxl_fidelity_r8.png`.

## (1) Single-concept fidelity — reductive PaRa personalizes on SDXL (sanity ✓)
| concept | SDXL CLIP-I / DINO-I | (SD1.5 ref) |
|---|---|---|
| dog | 0.907 / 0.849 | 0.906 / 0.841 |
| sunglasses | 0.884 / 0.710 | 0.878 / 0.710 |
| teapot | 0.868 / 0.575 | 0.862 / 0.568 |
| backpack | 0.904 / 0.561 | 0.911 / 0.589 |
| watercolor | 0.798 / 0.379 | 0.800 / 0.371 |
| sketch | 0.738 / 0.306 | 0.749 / 0.343 |

Near-identical to SD1.5 → the reductive adapter personalizes on SDXL just as well (560 adapter layers vs 128
on SD1.5). Sanity passes decisively.

## (2) Rank-budget merge — worst-concept (GeoMerge vs γ-cap, same Qᵢ)
| k | r' | worst captured Δ | worst DINO-I Δ | (SD1.5 worst DINO-I Δ) |
|--:|--:|--:|--:|--:|
| 2 | 8 | **+0.529** | +0.040 | +0.045 |
| 3 | 12 | **+0.540** | **+0.072** | +0.04–0.08 |
| 4 | 16 | **+0.547** | **+0.068** | +0.05–0.07 |

γ-cap worst-captured collapses to ~0.008–0.016 (starves a concept); GeoMerge holds ~0.54–0.56 — the dramatic
subspace advantage reproduces. Worst-concept **DINO-I advantage is positive, same sign, comparable magnitude**
to SD1.5.

## (3) Composition all-present (8 seeds, r'=4)
| task | GeoMerge | γ-cap | Δ |
|---|--:|--:|--:|
| dog+sunglasses | 1.00 | 1.00 | 0 (floored) |
| **dog+sunglasses+teapot** | **1.00** | 0.75 | **+0.25** |
| dog+watercolor (content+style) | 1.00 | 1.00 | 0 (floored) |

The k=3 visible-starvation win reproduces (γ-cap drops a concept, GeoMerge keeps all three).

## Rank-16 (SDXL) — the worst-case advantage GROWS with rank (mirrors SD1.5 §D′)
Fidelity holds (dog 0.923/0.833, sunglasses 0.913/0.773, …). Merge worst-concept, GeoMerge vs γ-cap:

| k | worst captured Δ | worst DINO-I Δ (rank-8 → **rank-16**) |
|--:|--:|--:|
| 2 | +0.536 | +0.040 → **+0.099** |
| 3 | +0.550 | +0.072 → +0.079 |
| 4 | +0.558 | +0.068 → **+0.111** |

The worst-concept **DINO-I advantage grows with rank on SDXL** (k=2: +0.10, k=4: +0.11 at rank 16), exactly
the SD1.5 §D′ trend (more rank → more identity subspace → bigger merge advantage). k=3 composition rank-16:
geo 1.0 vs γ-cap 0.875. (`results/e1_sdxl_r16.json`, `samples/sdxl_fidelity_r16.png`.)

## VERDICT — **E1 = GO** (pre-registered, rank-8 and rank-16)
SDXL worst-concept DINO-I advantage + all-present advantage are **same sign and comparable magnitude** to
SD1.5 on every axis (captured Δ ≈ +0.53, worst-DINO Δ ≈ +0.04–0.07, k=3 all-present +0.25). **The effect is
NOT SD1.5-specific — it transfers to SDXL.** This addresses the reviewers' #1 named gap. (rank-16 + the C1
stress (E4, shares SDXL) to follow; E2 competitor bake-off next.)
