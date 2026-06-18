#!/usr/bin/env python3
"""PaRa reductive-projection adapter + DreamBooth trainer for SD1.5 (clean reimplement from spec).

PaRa adapter:  y = W0 x - Q (Qᵀ W0 x) = (I - QQᵀ) W0 x   (reductive / subtractive personalization).
- vanilla PaRa  : learnable B (d_out×r); Q = qr(B).Q (orthonormalized each forward) — B drifts (C1's premise).
- GeoPaRa (C1)  : Q is a geoopt Stiefel ManifoldParameter (orthonormal by construction).
Applied to UNet attention projection Linears (to_q/k/v/out) — reimplementation choice aligned to PaRa's
"linear projection" subset (PaRa's best subset is ExCA; the GeoMerge-vs-γcap P-2 comparison shares the
same Qᵢ so it is robust to the exact subset). No fabricated data. system name = GeoPaRa.
"""
import torch, torch.nn as nn, torch.nn.functional as F

class PaRaLinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, mode="vanilla", init="random"):
        super().__init__()
        self.out, self.inn = base.out_features, base.in_features
        self.weight = base.weight; self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None: self.bias.requires_grad_(False)
        self.r = r; self.mode = mode
        d = self.out
        if init == "wsv":   # W0 smallest singular directions (least-damage init)
            with torch.no_grad():
                U,S,Vh = torch.linalg.svd(base.weight.float(), full_matrices=False)
                Q0 = U[:, -r:].contiguous()
        else:               # random orthonormal
            Q0 = torch.linalg.qr(torch.randn(d, r)).Q
        if mode == "geo":
            import geoopt
            self.Q = geoopt.ManifoldParameter(Q0.clone(), manifold=geoopt.Stiefel())
        else:               # vanilla: learn B, orthonormalize in forward
            self.B = nn.Parameter(Q0.clone())   # start orthonormal; drifts during training

    def Qmat(self):
        if self.mode == "geo": return self.Q
        return torch.linalg.qr(self.B).Q

    def forward(self, x):
        h = F.linear(x, self.weight, self.bias)          # (..., out) frozen base
        Q = self.Qmat().to(h.dtype)                      # (out, r)
        return h - (h @ Q) @ Q.t()                       # (I - QQᵀ) applied on the right (row vectors)

TARGET_SUFFIXES = ("to_q","to_k","to_v","to_out.0")
def inject(unet, r, mode="vanilla", init="random"):
    """Replace target attention Linears with PaRaLinear. Returns list of (name, module)."""
    adapted = []
    for name, mod in list(unet.named_modules()):
        if isinstance(mod, nn.Linear) and name.endswith(TARGET_SUFFIXES):
            parent = unet.get_submodule(name.rsplit(".",1)[0]); attr = name.rsplit(".",1)[1]
            ad = PaRaLinear(mod, r, mode=mode, init=init).to(mod.weight.device)
            setattr(parent, attr, ad); adapted.append((name, ad))
    return adapted

def adapter_params(adapted):
    ps=[]
    for _,ad in adapted: ps.append(ad.Q if ad.mode=="geo" else ad.B)
    return ps

def export_Qs(adapted):
    """{layer_name: Q (out×r) orthonormal} for the merge experiment."""
    return {n: ad.Qmat().detach().float().cpu() for n,ad in adapted}

def set_Qs(adapted, Qdict):
    """Load a merged/!provided Q per layer (freezes it as a fixed projection)."""
    for n,ad in adapted:
        Q = Qdict[n].to(ad.weight.device)
        if ad.mode=="geo":
            import geoopt; ad.Q = geoopt.ManifoldParameter(Q, manifold=geoopt.Stiefel())
        else:
            ad.B = nn.Parameter(Q)   # already orthonormal => qr(Q).Q == Q
