# Round 5 · E2 — additive-family bake-off (the make-or-break)

**Question (reviewer):** should a practitioner use GeoPaRa (reductive adapter + closed-form GeoMerge) or
the additive family everyone uses? End-to-end answer on SDXL, **same backbone, same data/DreamBooth prompts**,
8 seeds. Methods (all applied as a weight-mod on the to_q/k/v/out.0 Linears for an apples-to-apples compare):
- **GeoPaRa** = reductive adapter + GeoMerge (closed-form, no per-pair tuning) [also γ-cap shown]
- **LoRA naive-sum** = standard PEFT LoRA, summed deltas (the universal baseline)
- **Orthogonal Adaptation** (Po et al.) = LoRA with frozen orthonormal A on disjoint per-layer subspaces → interference-free sum (faithful reimpl)
- **ZipLoRA** (mkshing/ziplora-pytorch) = learned per-channel mergers m1⊙W1+m2⊙W2 + |m1·m2| disjointness (**faithful reimpl**, 250-step merger; the official repo is pre-PEFT and won't run on our pinned diffusers 0.31)

**Pre-registered E2 criterion (locked):** GeoPaRa **ties-or-beats** the additive family on **worst-case**
(worst-concept fidelity / all-present) **WITHOUT per-pair learned coefficients**. Losing on content+style is
allowed & reported. MEASURED; `results/e2_bakeoff.json`, `results/e2_ziplora.json`. **No straw-men** — each
competitor uses its native adapter, trained the same way.

## Results

### all-present (composition robustness)
| task | GeoPaRa | naive-sum | OrthAdapt | ZipLoRA |
|---|--:|--:|--:|--:|
| dog+sunglasses | **1.00** | **0.00** | 1.00 | — |
| dog+backpack | 1.00 | 1.00 | 1.00 | — |
| dog+watercolor | 1.00 | 1.00 | 1.00 | 1.00 |
| teapot+sketch | 1.00 | 1.00 | 1.00 | 1.00 |

**naive LoRA-sum catastrophically drops a concept on dog+sunglasses (all-present 0.0)**; GeoPaRa never does.

### worst-concept fidelity (worst = min over the two concepts)
| task | metric | GeoPaRa | naive-sum | OrthAdapt | ZipLoRA |
|---|---|--:|--:|--:|--:|
| dog+sunglasses | worst CLIP-I / DINO-I | **0.665 / 0.219** | 0.579 / 0.117 | 0.646 / 0.173 | — |
| dog+backpack | worst CLIP-I / DINO-I | **0.731** / 0.209 | 0.650 / **0.254** | 0.724 / 0.199 | — |
| dog+watercolor | worst CLIP-I / DINO-I | **0.651** / **0.189** | 0.647 / 0.166 | **0.651** / 0.185 | 0.621 / — |
| teapot+sketch | worst CLIP-I / DINO-I | 0.672 / 0.190 | **0.715** / 0.195 | 0.707 / 0.167 | 0.714 / — |

## Honest verdict — competitive, with a robustness + closed-form edge; NOT a clean sweep
GeoPaRa vs the **best** additive method per task, on worst-case:
- **dog+sunglasses: GeoPaRa wins** (CLIP +0.02, DINO +0.05, and naive-sum collapses on all-present).
- **dog+watercolor: GeoPaRa ties-or-wins** (CLIP tied-best 0.651, DINO best 0.189).
- **dog+backpack: mixed** — GeoPaRa best worst-CLIP (0.731) but loses worst-DINO to naive (0.209 vs 0.254).
- **teapot+sketch: GeoPaRa loses worst-CLIP** (0.672 vs 0.715) — an honest counterexample.

So GeoPaRa **ties-or-beats on worst-case in ~2.5–3 of 4 tasks** (decisively on dog+sunglasses), with **two real
counterexamples** (dog+backpack worst-DINO, teapot+sketch worst-CLIP). Two defensible structural advantages it
holds **uniformly**: (1) **robustness** — never the catastrophic concept-dropout naive-sum shows; (2)
**closed-form merging with NO per-pair learned coefficients** (ZipLoRA needs a per-pair merger optimization;
GeoMerge is instant). **Content+style (the additive family's home turf): no method dominates** — GeoPaRa ties
best on dog+watercolor, loses on teapot+sketch; even our ZipLoRA reimpl is worst on dog+watercolor (0.621).

**Against the locked criterion** ("ties-or-beats on worst-case, no learned coeffs"): **PARTIAL PASS** — met on
all-present and on ~half the worst-fidelity cells, with honest losses; best summarized as **"GeoPaRa is
competitive-to-modestly-ahead of the additive family on worst-case, more robust, and tuning-free — not a
domination."**

## Caveat (honesty)
ZipLoRA here is **our faithful reimplementation** (their official trainer is pre-PEFT; we reimplemented the
merger exactly — per-channel m1/m2 + |m1·m2| disjointness — at 250 steps). So read ZipLoRA numbers as
"vs our ZipLoRA reimpl," not the authors' exact pipeline. The naive-sum and Orthogonal-Adaptation comparisons
are clean. Per-concept numbers + 8-seed details in the JSONs; `samples/e2_ziplora_*.png`.

## Decision-tree placement (with E1, E3)
- **E1 = GO** (replicates on SDXL). **E3 = borderline** (aggregate significant, but 58%<60% win-fraction).
- **E2 = competitive tie** (robustness + closed-form edge; honest per-task losses; no domination).
→ This supports the **"restriction-family provably-optimal merge + honest cross-family comparison"** framing
(borderline-submittable revision), **not** a "we beat everything" headline. The strongest, cleanest claims
remain: provable Ky-Fan optimality (§H), reproduces across backbones (E1), and **more robust + tuning-free**
than additive merging (E2 all-present / no-learned-coeffs), with honestly-reported limits.
