# GeoPaRa — 4h autonomous session plan (2026-06-08)
Quality fix: HQ sampler (DPM++2M Karras, 50 steps, neg prompt) — confirmed big lift. Standard now.
Experiments (measured, isolated, no fabrication):
 Q1  re-render all grids HQ (gates, 2/3-concept merge)                          [GPU light]
 E-rank  rank sweep {4,8,16} × 3-concept merge under compression (go/no-go caveat) [GPU heavy]
 E-order order-invariance: γ-cap fidelity variance across concat permutations vs GeoMerge=0 [CPU]
 E-weight weighted merge wᵢ → controllable per-concept strength                  [GPU light]
 E-nconcept 4-5 concept merge: does γ-cap order-bias compound?                   [GPU]
 P-1  C1 training pilot: GeoPaRa(Stiefel/RAdam) vs vanilla PaRa: cond(B)/σ_min drift, steps-to-target, seed var [GPU]
 SYNTH  go/no-go synthesis + figures + CSVs
