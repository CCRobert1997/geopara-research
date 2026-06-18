# GeoPaRa — AAAI 2027 (server execution, updated 2026-06-08)
# Headline C2: closed-form multi-concept merge P*=top-r'(Σ wᵢ QᵢQᵢᵀ) (Ky Fan). C1: PaRa training on Stiefel.
# KEY UPDATE: server has NO PaRa code and NO SD/SDXL base. Do NOT reuse old PaRa code — clean-reimplement
#   from the PaRa GitHub as SPEC. Align 3 things: (1) which layers get (I-QQ^T)W0 (attn/linear),
#   (2) rank + training hyperparams, (3) exact gamma-cap merge definition.
# ★ Reproduction gate (P-2 prerequisite): after reimplement, FIRST confirm vanilla-PaRa single-concept
#   actually personalizes (concept appears, restriction visible, CLIP/SSIM reasonable). Bad single-concept
#   => garbage Qi => merge comparison meaningless. Good => merge comparison valid.
# Fairness: GeoMerge and gamma-cap MUST run on the SAME trained Qi.
# Base order: SD1.5 first (fastest/safest signal) -> win -> SDXL 1.0 for headline -> Flux/SD3 later. WAN=video, N/A.
# Guardrails: isolated geopara_research/ dir; never overwrite existing ckpts/eval; no fabricated data
#   (mark measured / honestly note failures); return ckpt+csv+grids; system name=GeoPaRa; minimal-viable first, report-as-you-go.
# Pilot P-2 (merge) is the go/no-go gate. Decision rule: P-2 clear win -> project on; +P-1 win -> full dual; neither -> CVPR/focused.
# (Full proposal text in the operator brief; theory P3/P4/P5 already proven in main.tex — server trusts it.)
