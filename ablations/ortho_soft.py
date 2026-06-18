#!/usr/bin/env python3
"""Round 3 — joint orthogonalized reductive training (soft penalty, variant A).
k concepts coexist as per-layer adapters; only the ACTIVE concept's Q affects a forward.
Loss = Σ L_diff,i (per-concept diffusion) + λ Σ_{i<j} ‖QiᵀQj‖²_F  (push subspaces orthogonal).
Goal: engineer separation (overlap↓ from ~0.9) so the optimal merge has headroom — while keeping
per-concept fidelity. system=GeoPaRa."""
import torch, torch.nn as nn, torch.nn.functional as F

class MultiPaRaLinear(nn.Module):
    """Holds k learnable B blocks (out×r); forward uses the ACTIVE concept's orthonormalized Q."""
    def __init__(self, base, k, r):
        super().__init__()
        self.out = base.out_features
        self.weight = base.weight; self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None: self.bias.requires_grad_(False)
        self.k, self.r = k, r; self.active = 0
        self.Bs = nn.ParameterList([nn.Parameter(torch.linalg.qr(torch.randn(self.out, r)).Q) for _ in range(k)])
    def Qi(self, i):
        return torch.linalg.qr(self.Bs[i]).Q
    def forward(self, x):
        h = F.linear(x, self.weight, self.bias)
        Q = self.Qi(self.active).to(h.dtype)
        return h - (h @ Q) @ Q.t()

TARGET=("to_q","to_k","to_v","to_out.0")
def inject_ortho(unet, k, r):
    ad=[]
    for name,mod in list(unet.named_modules()):
        if isinstance(mod, nn.Linear) and name.endswith(TARGET):
            parent=unet.get_submodule(name.rsplit(".",1)[0]); attr=name.rsplit(".",1)[1]
            m=MultiPaRaLinear(mod,k,r).to(mod.weight.device); setattr(parent,attr,m); ad.append((name,m))
    return ad
def set_active(ad, i):
    for _,m in ad: m.active=i
def params(ad):
    ps=[]
    for _,m in ad: ps += list(m.Bs)
    return ps
def ortho_penalty(ad):
    """Σ_layers Σ_{i<j} ‖QiᵀQj‖²_F  (0 ⟺ all concept subspaces mutually orthogonal)."""
    tot=0.0
    for _,m in ad:
        Qs=[m.Qi(i) for i in range(m.k)]
        for i in range(m.k):
            for j in range(i+1,m.k):
                tot = tot + torch.linalg.matrix_norm(Qs[i].t()@Qs[j])**2
    return tot
def mean_overlap(ad):
    """mean over layers & pairs of ‖QiᵀQj‖²/r  (the measured overlap metric)."""
    vals=[]
    with torch.no_grad():
        for _,m in ad:
            Qs=[m.Qi(i) for i in range(m.k)]
            for i in range(m.k):
                for j in range(i+1,m.k):
                    vals.append((torch.linalg.matrix_norm(Qs[i].t()@Qs[j])**2/m.r).item())
    return sum(vals)/len(vals)
def export_concept_Qs(ad, i):
    return {n: m.Qi(i).detach().float().cpu() for n,m in ad}
