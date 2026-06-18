# R2 — many-concept merge (starvation / order accumulation) — MEASURED

**Date:** 2026-06-08. **System:** GeoPaRa. **CPU** (trained Qᵢ). **MEASURED; pre-registered criteria.**
Reproduce: `ablations/run_r2.py`. 5 concepts (dog, sunglasses, backpack, watercolor, sketch), rank 4,
Σ=20, merged to r' under compression. GeoMerge vs γ-cap on the same Qᵢ.

## Result (`results/r2_manyconcept.json`)

| r' | compression | GeoMerge min | γ-cap min | Δ worst-concept | γ-cap order-std (20 orderings) |
|---:|---|---:|---:|---:|---:|
| 4 | 20→4 | 0.951 | 0.890 | **+0.062** | 0.0042 |
| 8 | 20→8 | 0.985 | 0.931 | +0.054 | 0.0016 |
| 12 | 20→12 | 0.994 | 0.948 | +0.046 | 0.0045 |
| 20 | 20→20 | 1.000 | 1.000 | −0.000 | 0.0000 |

## Pre-registered verdict for R2
GO required: worst concept rescued by GeoMerge **≥ +0.05** (captured) **AND** γ-cap **order-sensitive**
(std明显 > 0) while GeoMerge ≈ 0.
- Worst-concept rescue: +0.062 / +0.054 at aggressive compression — *marginally* clears the captured bar.
- **But γ-cap order-std is negligible (0.0016–0.0045)** — NOT "明显 > 0". Because subspaces overlap
  (~0.9, R1), concat order barely changes the result; γ-cap is *not* meaningfully order-sensitive here.
- And (per R1) a ~0.05 captured-energy gap does **not** translate to a visible/CLIP image difference.

⇒ **R2 = NO-GO** (order-sensitivity criterion failed; captured-only advantage doesn't reach images).

## Note
The γ-cap order-invariance flaw that GeoMerge fixes is **real but practically negligible at these
overlaps** — consistent with R1: high subspace overlap makes the naive baseline robust to order and
near-optimal. Honest negative. Anonymized (GeoPaRa).
