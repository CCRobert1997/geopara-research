#!/usr/bin/env python3
"""P-2 (algorithmic core) — numerically validate GeoMerge / C2 optimality on synthetic Q_i.

Model- and repo-independent: validates the MATH of the headline merge contribution before the
image pipeline exists. Checks:
  (1) geo_merge returns the Ky-Fan optimum P* = top-r'(M), M=Σ wᵢ QᵢQᵢᵀ  (P4): it MINIMIZES
      f(P)=Σ wᵢ‖P−Pᵢ‖²_F over rank-r' orthogonal projections — beats concat+QR-truncate and random;
      and f(P*) equals the closed-form Σ wᵢ(r'+rᵢ) − 2 Σ_top-r' λ(M).
  (2) P5 generalization: ws=1, r'=Σrᵢ ⇒ span(P*) == span(concat+QR).
  (3) SVD fast-path == eigh path.
  (4) uniqueness governed by the eigengap λ_{r'} − λ_{r'+1}.
  (5) per-concept captured energy (fidelity proxy) GeoMerge vs concat+QR-truncate.
MEASURED numerically; no fabricated data. NOT an image-quality result (that needs the SD pipeline).
"""
import torch
torch.manual_seed(0)

def geo_merge(Qs, ws, r_prime, fast=False):
    C = torch.cat([(w**0.5) * Q for Q, w in zip(Qs, ws)], dim=1)   # d × Σr_i
    if fast:
        U, S, _ = torch.linalg.svd(C, full_matrices=False)
        return U[:, :r_prime]
    M = C @ C.T
    evals, evecs = torch.linalg.eigh(M)
    return evecs[:, -r_prime:]

def proj(Q): return Q @ Q.T
def fobj(P, Ps, ws): return sum(w * torch.linalg.matrix_norm(P - Pi)**2 for Pi, w in zip(Ps, ws)).item()
def concat_qr(Qs, r_prime):
    C = torch.cat(Qs, dim=1)
    Q = torch.linalg.qr(C).Q
    return Q[:, :min(r_prime, Q.shape[1])]
def captured(Qstar, Qi): return (torch.linalg.matrix_norm(Qstar.T @ Qi)**2 / Qi.shape[1]).item()  # ∈[0,1]

def rand_orth(d, r):
    return torch.linalg.qr(torch.randn(d, r)).Q

def main():
    d = 64
    print(f"# P-2 algorithmic-core validation (synthetic Q_i, d={d})\n")

    # ---- (1) optimality vs baselines, over random configs ----
    print("## (1) optimality: f(P*) vs concat+QR-truncate vs random (lower f = better merge)")
    import random
    wins = 0; trials = 200
    geo_f=cat_f=rnd_f=0.0
    for t in range(trials):
        k = random.choice([2,3]); rs=[random.choice([2,4,8]) for _ in range(k)]
        rp = random.choice([max(rs), sum(rs)//2 or max(rs)])
        Qs=[rand_orth(d,r) for r in rs]; ws=[random.uniform(0.5,2.0) for _ in range(k)]
        Ps=[proj(Q) for Q in Qs]
        Pg=proj(geo_merge(Qs,ws,rp)); Pc=proj(concat_qr(Qs,rp)); Pr=proj(rand_orth(d,rp))
        fg,fc,fr=fobj(Pg,Ps,ws),fobj(Pc,Ps,ws),fobj(Pr,Ps,ws)
        geo_f+=fg; cat_f+=fc; rnd_f+=fr
        if fg <= fc + 1e-6 and fg <= fr + 1e-6: wins+=1
    print(f"  mean f  GeoMerge={geo_f/trials:.3f}  concat+QR-trunc={cat_f/trials:.3f}  random={rnd_f/trials:.3f}")
    print(f"  GeoMerge is the min in {wins}/{trials} trials ({wins/trials*100:.0f}%)")

    # closed-form check on one config
    k=3; rs=[4,4,8]; rp=8; Qs=[rand_orth(d,r) for r in rs]; ws=[1.0,0.7,1.3]
    C=torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1); M=C@C.T
    evals=torch.linalg.eigvalsh(M)
    closed = sum(w*(rp+r) for w,r in zip(ws,rs)) - 2*evals[-rp:].sum().item()
    measured = fobj(proj(geo_merge(Qs,ws,rp)), [proj(Q) for Q in Qs], ws)
    print(f"  closed-form f(P*) = {closed:.4f}  vs measured f(P*) = {measured:.4f}  (match: {abs(closed-measured)<1e-3})")

    # ---- (2) P5 generalization ----
    print("\n## (2) P5: ws=1, r'=Σr_i ⇒ span(P*) == span(concat+QR)")
    Qs=[rand_orth(d,3),rand_orth(d,5)]; rp=8
    Pg=proj(geo_merge(Qs,[1.0,1.0],rp)); Pc=proj(concat_qr(Qs,rp))
    print(f"  ‖P_geo − P_concatQR‖_F = {torch.linalg.matrix_norm(Pg-Pc).item():.2e}  (≈0 ⇒ same subspace)")

    # ---- (3) SVD fast-path equivalence ----
    print("\n## (3) eigh path vs SVD fast-path")
    Qs=[rand_orth(d,4),rand_orth(d,4),rand_orth(d,4)]; ws=[1.0,0.8,1.2]; rp=6
    Pe=proj(geo_merge(Qs,ws,rp,fast=False)); Pf=proj(geo_merge(Qs,ws,rp,fast=True))
    print(f"  ‖P_eigh − P_svd‖_F = {torch.linalg.matrix_norm(Pe-Pf).item():.2e}  (≈0 ⇒ equivalent)")

    # ---- (4) uniqueness via eigengap ----
    print("\n## (4) uniqueness governed by eigengap λ_{r'} − λ_{r'+1}")
    cases = {
        "generic + unequal w (unique)": ([rand_orth(d,4),rand_orth(d,4),rand_orth(d,4)], [1.7,1.0,0.4], 6),
        "equal-w orthonormal disjoint (degenerate)": (lambda: (lambda b:[b[:,:4],b[:,4:8],b[:,8:12]])(rand_orth(d,16)), [1.0,1.0,1.0], 6),
    }
    for name,(Qs,ws,rp) in cases.items():
        if callable(Qs): Qs=Qs()
        ev=torch.linalg.eigvalsh(torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1) @ torch.cat([(w**0.5)*Q for Q,w in zip(Qs,ws)],dim=1).T)
        gap=(ev[-rp]-ev[-rp-1]).item()
        verdict = "UNIQUE (P4 uniqueness holds)" if gap>1e-3 else "non-unique (tied spectrum; any top-r' selection optimal)"
        print(f"  {name:42s}: eigengap = {gap:.4f}  =>  {verdict}")

    # ---- (5) per-concept captured energy (fidelity proxy): GeoMerge vs concat+QR-trunc ----
    print("\n## (5) per-concept captured energy ‖QᵀQᵢ‖²/rᵢ ∈[0,1] (higher=more concept retained)")
    Qs=[rand_orth(d,4),rand_orth(d,4),rand_orth(d,8)]; ws=[1.0,1.0,1.0]; rp=8
    Qg=geo_merge(Qs,ws,rp); Qc=concat_qr(Qs,rp)
    print(f"  {'concept':9s} {'r_i':>4s} {'GeoMerge':>10s} {'concat+QR':>10s}")
    for i,Qi in enumerate(Qs):
        print(f"  concept{i:<2d} {Qi.shape[1]:>4d} {captured(Qg,Qi):>10.3f} {captured(Qc,Qi):>10.3f}")
    print("\nDONE")

if __name__ == "__main__":
    main()
