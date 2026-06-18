# Round 6 · E6b — W₀-weighted (reachable-weight) merge objective (resolves cold-review W2)

**W2:** GeoMerge is optimal for a self-chosen proxy (bare projector-Frobenius distance), not argued to be the
*right* target for generation. We test a more principled, **reachable-weight** objective and check whether it
changes the result.

## Objective & closed form (rigorous)
Minimize the W₀-weighted reconstruction of each concept's reduction:
  f(P) = Σᵢ wᵢ ‖(I−P)W₀ − (I−Pᵢ)W₀‖²_F = Σᵢ wᵢ ‖(Pᵢ−P)W₀‖²_F,  P = QQᵀ (rank-r' projector).

**Derivation.** Let M = W₀W₀ᵀ (PSD), R = Σᵢ wᵢ Pᵢ, W = Σᵢ wᵢ. Since (Pᵢ−P) is symmetric,
  f = Σwᵢ tr((Pᵢ−P)M(Pᵢ−P)) = Σwᵢ tr(PᵢMPᵢ) − 2 Σwᵢ tr(P M Pᵢ) + W·tr(PMP)
    = C − 2 tr(P M R) + W·tr(PMP).
With P=QQᵀ and QᵀQ=I: tr(PMP)=tr(QᵀMQ), and tr(PMR)=tr(QᵀMRQ)=½tr(Qᵀ(MR+RM)Q) (a scalar equals its
transpose). Hence
  f = C − tr(Qᵀ[ MR + RM − W·M ]Q).
Minimizing f ⇔ maximizing tr(QᵀGQ) over orthonormal Q, **G = MR + RM − W·M** (symmetric). By Ky-Fan /
Rayleigh–Ritz, **P\* = top-r' eigenvectors of G** (largest eigenvalues). **Sanity:** M=I ⇒ G = 2R − WI ⇒
top-r'(R) = GeoMerge. So this is the exact reachable-weight generalization of GeoMerge (per layer, with that
layer's own W₀). ∎

(Implemented exactly: `w0_merge` builds G=MR+RM−kM per layer, `torch.linalg.eigh`, top-r' eigenvectors.)

## Result — W₀-weighted P\* vs bare GeoMerge (SD1.5, 12 combos × 12 seeds)
| metric | mean Δ (W₀w − geo) | 95% CI |
|---|---:|---|
| worst-concept DINO-I | −0.006 | [−0.023, +0.010] |
| all-present | −0.035 | [−0.125, +0.062] |
| subspace principal angle (W₀w vs geo) | **42.6°** | — |

The W₀-weighted objective selects a **genuinely different subspace** (mean principal angle 42.6° — not a trivial
re-parametrization), yet the **image metrics are statistically indistinguishable** from bare GeoMerge (both Δ's
CI cross 0). Mixed per-combo (e.g. W₀w better on dog+teapot+candle all-present 0.58 vs 0.25 — GeoMerge's worst
case in E6a; worse on the two k=4 combos), netting to parity.

## VERDICT — **E6b = parity** (pre-registered: no significant difference)
**The result is robust to a more principled, reachable-weight-aware objective.** A reviewer-suggested W₀-weighted
target (which we derive in closed form) picks a different subspace but does not measurably change image quality
over the bare projector objective. This **resolves W2 (softly)**: the "is the proxy the right target?" concern
does not change the conclusion — we tried the more principled objective and the result holds; the simpler bare
GeoMerge suffices.

→ Paper: add the W₀-weighted derivation (it's clean and shows we engaged the objection) + "the conclusion is
robust to the choice of merge objective: a reachable-weight-aware variant selects a 42° different subspace but
gives no measurable image-metric difference (worst-DINO Δ−0.006 CI[−0.023,+0.010])." NOT a new contribution —
an honest robustness check that neutralizes W2.
