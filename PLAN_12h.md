# GeoPaRa — 12h appendix-generation block (2026-06-08)
Goal: (1) one real improvement attempt (composition task + DINO-I — un-floored metrics); (2) if it
won't move, a LARGE battery of measured experiments for an 8+ page appendix. No fabrication.

## Phase 0 — improvement attempt (~1.5h)
- composition task: multi-concept prompts ("sks dog wearing sks sunglasses"); per-object presence
  (CLIP-T) — γ-cap dropping a concept → object MISSING (visible/measurable, not floored).
- DINO-I metric (identity-sensitive, less floored than CLIP-I) on all merges.
- weighted merge wᵢ (controllable concept strength).

## Phase 1 — CPU ablations (fast, parallel) → tables
- geo_merge numeric optimality at scale (d, k, trials sweep)
- captured-energy 3-D sweep: rank × #concepts × compression
- overlap vs training-steps (init-artifact deep dive)
- timing/params/memory table (rank × method)

## Phase 2 — GPU benchmark battery → big tables + galleries
- 8 concepts; full metric suite {CLIP-I, DINO-I, CLIP-T, LPIPS-div} × {vanilla, GeoMerge, γ-cap, naive} × ranks{4,8,16}
- #concepts sweep (2..8): min/mean fidelity vs k
- compression sweep (r'/Σr)
- layer-subset ablation (attn-all / cross-only / self-only)
- init ablation (rand-orth / wsv / warm-start)
- retraction ablation (QR / geoopt-Stiefel) for C1
- seed variance (error bars)
- guidance/steps/scheduler sample-quality ablation

## Phase 3 — qualitative galleries (figures)
single-concept gallery, merge comparison galleries, weighted-merge sweep, composition galleries.

Discipline: measured/isolated/honest; appendix = thorough ablations + the optimal-merge + overlap/floor
findings, NOT an empirical-superiority headline. Report-as-you-go.
