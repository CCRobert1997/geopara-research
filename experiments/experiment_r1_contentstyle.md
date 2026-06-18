# R1 — content+style "separation" merge (the decisive GO/NO-GO test) — MEASURED

**Date:** 2026-06-08. **System:** GeoPaRa. **GPU:** A100-40G, isolated. **MEASURED; pre-registered
criteria; no fabrication; negative result reported honestly.** Reproduce: `ablations/{gen_styles,
train_styles,overlap_curve,merge_contentstyle}.py`.

## Hypothesis (from the pilot's negative finding)
The pilot showed C2's advantage is small on *overlapping* concepts. Theory predicts GeoMerge should
win where subspaces are **separated**. content (subject) + style should touch different W₀ directions
⇒ lower overlap ⇒ bigger GeoMerge advantage. R1 tests this and plots **advantage vs overlap**.

## Setup
content = dog (trained subject); style = watercolor / pencil-sketch reductive adapters (trained on 6
SD-generated style images each, prompt "an artwork in sks style"). overlap(Qᵢ,Qⱼ) = mean over layers
of ‖QᵢᵀQⱼ‖²_F / r (0=orthogonal, 1=identical). Merge to r' (strong compression), GeoMerge vs γ-cap,
same Qᵢ. CLIP-I (openai/clip-vit-base-patch32) per concept vs reference images; min-per-concept = worst.

## Result 1 — **the separation regime does not exist** (`overlap_curve_r4.json`, `fig_r1_overlap.png`)

| pair kind | overlap | GeoMerge−γcap (captured) |
|---|---:|---:|
| object–object (dog/sunglasses/backpack) | 0.890–0.898 | +0.074 … +0.080 |
| **content–style (dog/…+watercolor/sketch)** | **0.898–0.910** | +0.066 … +0.074 |
| style–style (watercolor+sketch) | 0.929 | +0.052 |

**All concept pairs overlap ~0.89–0.93 — content+style is NOT more separated than object+object.**
Trained reductive adapters intrinsically select nearly the same (dominant-W₀) directions regardless of
concept semantics (object / content / style). There is **no low-overlap regime** to exploit; the
"curve" is flat over a tiny overlap range, and GeoMerge's advantage stays bounded ~0.05–0.08.

## Result 2 — R1 image CLIP-I: **GeoMerge does NOT beat γ-cap** (`r1_contentstyle_clip.json`)

| pair, rank | GeoMerge min-CLIP-I | γ-cap min-CLIP-I | Δmin |
|---|---:|---:|---:|
| dog+watercolor, r4 | 0.555 | 0.561 | **−0.006** |
| dog+watercolor, r8 | 0.565 | 0.565 | 0.000 |
| dog+sketch, r4 | 0.522 | 0.532 | **−0.010** |

γ-cap is **marginally better** (higher content retention 0.85 vs 0.81; tied style). **Δmin ≈ 0,
far below the pre-registered +0.05 GO bar.** (Style fidelity is weak ~0.52–0.57 for *both* methods —
a reductive style adapter merged with a subject only weakly imposes style — but that is a property of
the approach, not a GeoMerge-vs-γcap difference.)

## Pre-registered verdict for R1
GO required: Δmin-CLIP-I ≥ +0.05 **and** +20pp hybrid success **and** visible **and** advantage grows
as overlap↓. **Measured: Δmin ≈ −0.006 (fail), no separation regime / no monotonic overlap trend
(fail).** ⇒ **R1 = NO-GO.**

## The valuable positive (regardless of venue)
The overlap measurement is a **credible, generalizable finding**: reductive (subtractive) adapters
trained on the same base **intrinsically produce highly-overlapping (~0.9) subspaces across all
concept types**, which is *why* the naive concat+QR baseline is near-optimal and *why* GeoMerge's
provable optimality buys little in practice. This converts the pilot's negative into a positive
proposition and bounds the contribution honestly.

## Honesty notes
MEASURED (real renders, real CLIP, real eigh/SVD). Style concepts are SD-generated (labeled, self-
contained). Negative result, reported per the locked criteria. Anonymized (GeoPaRa).
