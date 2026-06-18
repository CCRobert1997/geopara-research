#!/usr/bin/env python3
"""Round 6 · E6b — W₀-weighted (reachable-weight) merge objective (answers cold-review W2).

W2: GeoMerge is optimal for a self-chosen proxy (bare projector-Frobenius dist), not argued to be the RIGHT
target for generation. We test a more principled, REACHABLE-WEIGHT objective: minimize
   f(P) = Σ wᵢ ‖(Pᵢ−P)W₀‖²_F = Σ wᵢ ‖(I−P)W₀ − (I−Pᵢ)W₀‖²_F
(distance between the merged reduction and each concept's reduction, weighted by the REAL W₀ — not bare
projectors). DERIVATION (rigorous, see md): with M=W₀W₀ᵀ, R=Σwᵢ Pᵢ, W=Σwᵢ,
   f = const − tr(Qᵀ[ MR + RM − W·M ]Q)  ⇒  P* = top-r' eigenvectors of  G = MR + RM − W·M.
(M=I recovers GeoMerge = top-r'(R).) Per layer uses that layer's own W₀.

Compare W₀-weighted P* vs bare GeoMerge on IMAGE metrics (worst-concept DINO-I, all-present, mean DINO-I) +
subspace difference (principal angles). MEASURED; honest. PRE-REG: E6b GO = W₀-weighted MEASURABLY beats bare
GeoMerge on worst-DINO/all-present (aggregate CI excludes 0) → reachable-weight-aware merge is a real
improvement (W2 resolved). Else parity → "result is robust to a more principled objective" (W2 softened).
Out: results/r6_e6b_w0objective.json
"""
import sys, os, json, random, statistics, math, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G="/home/ubuntu/shangyu_comfyui/geopara_research"; SD=f"{G}/models/sd15"
NEG="blurry, low quality, jpeg artifacts, watermark, text, deformed"; R=8; SUFFIX="indep"; RP=4; NS_COMPOSE=12; NS_PC=4; random.seed(0)
CONC={"dog":dict(ref="data/dog",obj="a dog",cls="dog"),"sunglasses":dict(ref="data/pink_sunglasses",obj="sunglasses",cls="sunglasses"),
 "backpack":dict(ref="data/backpack",obj="a backpack",cls="backpack"),"teapot":dict(ref="data/teapot",obj="a teapot",cls="teapot"),
 "candle":dict(ref="data/candle",obj="a candle",cls="candle"),"rc_car":dict(ref="data/rc_car",obj="a toy car",cls="toy car"),
 "watercolor":dict(ref="data/style_watercolor",obj="a watercolor painting",cls="watercolor",style=True),
 "sketch":dict(ref="data/style_sketch",obj="a pencil sketch",cls="pencil sketch",style=True)}
def cl(n): return CONC[n]["cls"]
COMBOS=[["dog","sunglasses"],["dog","backpack"],["sunglasses","teapot"],["rc_car","backpack"],["teapot","candle"],
        ["dog","watercolor"],["teapot","sketch"],["sunglasses","watercolor"],
        ["dog","sunglasses","teapot"],["dog","teapot","candle"],
        ["dog","sunglasses","backpack","teapot"],["dog","teapot","candle","sunglasses"]]
def cprompt(names):
    if len(names)==2 and any(CONC[n].get("style") for n in names):
        o=[n for n in names if not CONC[n].get("style")][0]; s=[n for n in names if CONC[n].get("style")][0]; return f"a sks {cl(o)} in sks {cl(s)} style"
    return "a photo of "+", ".join(f"sks {cl(n)}" for n in names)+", all clearly in frame"
def pprompt(n): return "an artwork in sks style" if CONC[n].get("style") else f"a photo of sks {cl(n)}"
def geo_merge(Qs,rp):
    U,_,_=torch.linalg.svd(torch.cat(Qs,dim=1),full_matrices=False); return U[:,:rp]
def w0_merge(Qs,W0,rp):
    M=W0@W0.t()                                # (out,out) = W0 W0ᵀ
    Rm=sum(Q@Q.t() for Q in Qs)                # Σ Pᵢ  (wᵢ=1)
    Gm=M@Rm+Rm@M - len(Qs)*M                    # G = MR+RM − k M  (symmetric)
    Gm=0.5*(Gm+Gm.t())                          # numerical symmetry
    evals,evecs=torch.linalg.eigh(Gm)           # ascending
    return evecs[:,-rp:].contiguous()           # top-r' eigenvectors
def principal_angles_deg(A,B):
    s=torch.linalg.svdvals(A.t()@B).clamp(-1,1); return [round(math.degrees(math.acos(min(1.0,x.item()))),1) for x in s]
def boot_ci(vals,B=4000):
    n=len(vals); ms=sorted(sum(vals[random.randrange(n)] for _ in range(n))/n for _ in range(B)); return round(ms[int(.025*B)],3),round(ms[int(.975*B)],3)
def main():
    pipe=StableDiffusionPipeline.from_pretrained(SD,torch_dtype=torch.float32,safety_checker=None,variant="fp16").to("cuda")
    pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type="dpmsolver++",use_karras_sigmas=True); pipe.set_progress_bar_config(disable=True)
    ad=P.inject(pipe.unet,R,mode="vanilla")
    W0={n:m.weight.detach().float().cpu().clone() for n,m in ad}   # frozen base W0 per layer (out,in)
    rc={}
    def refs(n):
        if n not in rc: rc[n]=M.load_folder(f"{G}/{CONC[n]['ref']}")
        return rc[n]
    def render(prompt,ns):
        return [pipe(prompt,negative_prompt=NEG,num_inference_steps=40,guidance_scale=7.5,generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in range(1,ns+1)]
    def evalmerge(merged,names):
        P.set_Qs(ad,merged); ims=render(cprompt(names),NS_COMPOSE)
        ap=sum(1 for im in ims if all(M.presence(im,CONC[n]["obj"])>0.5 for n in names))/len(ims)
        dinos={}
        for n in names:
            pim=render(pprompt(n),NS_PC); dinos[n]=M.dino_i(pim,refs(n)) or 0
        return {"all_present":round(ap,3),"worst_dino":round(min(dinos.values()),3),"mean_dino":round(statistics.mean(dinos.values()),3)}
    rows=[]
    for names in COMBOS:
        if not all(os.path.exists(f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt") for n in names): print("[skip]",names); continue
        Q={n:torch.load(f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt",map_location="cpu")["Qs"] for n in names}
        layers=[L for L in Q[names[0]] if all(L in Q[n] for n in names) and L in W0]
        Qg={L:geo_merge([Q[n][L] for n in names],RP) for L in layers}
        Qw={L:w0_merge([Q[n][L] for n in names],W0[L],RP) for L in layers}
        ang=statistics.mean(statistics.mean(principal_angles_deg(Qg[L],Qw[L])) for L in layers)
        sg=evalmerge(Qg,names); sw=evalmerge(Qw,names)
        rows.append({"concepts":names,"geomerge":sg,"w0weighted":sw,"mean_principal_angle_deg":round(ang,1)})
        print(f"  {'+'.join(names):30s} geo: ap={sg['all_present']:.2f} wDINO={sg['worst_dino']:.3f} | w0: ap={sw['all_present']:.2f} wDINO={sw['worst_dino']:.3f} | angle={ang:.1f}deg",flush=True)
    d_ap=[r["w0weighted"]["all_present"]-r["geomerge"]["all_present"] for r in rows]
    d_wd=[r["w0weighted"]["worst_dino"]-r["geomerge"]["worst_dino"] for r in rows]
    aplo,aphi=boot_ci(d_ap); wdlo,wdhi=boot_ci(d_wd)
    go=(aplo>0) or (wdlo>0)
    summary={"n_combos":len(rows),"rp":RP,"derivation":"P*=top-r' eigvecs of G=MR+RM-W·M, M=W0W0ᵀ, R=ΣwᵢPᵢ; M=I recovers GeoMerge",
        "w0_vs_geo_allpresent_meanDelta":round(statistics.mean(d_ap),3),"allpresent_ci95":[aplo,aphi],
        "w0_vs_geo_worstDINO_meanDelta":round(statistics.mean(d_wd),3),"worstDINO_ci95":[wdlo,wdhi],
        "mean_principal_angle_deg":round(statistics.mean(r["mean_principal_angle_deg"] for r in rows),1),
        "E6b":"GO" if go else "parity"}
    json.dump({"rows":rows,"summary":summary},open(f"{G}/results/r6_e6b_w0objective.json","w"),indent=2)
    print(f"\n==== E6b: W0-weighted vs bare GeoMerge | all-present Δ={summary['w0_vs_geo_allpresent_meanDelta']:+.3f} CI[{aplo:+.3f},{aphi:+.3f}] | worstDINO Δ={summary['w0_vs_geo_worstDINO_meanDelta']:+.3f} CI[{wdlo:+.3f},{wdhi:+.3f}] | subspace angle {summary['mean_principal_angle_deg']}deg ====")
    print(f"==== E6b {summary['E6b']} ====\nE6B_DONE")
if __name__=="__main__": main()
