#!/usr/bin/env python3
"""Round 4b — EXPANDED synthetic composition battery (more combos / more seeds / extreme r'=2).

Purpose: produce a LARGE set of real same-frame composite grids to pick paper figures from, AND tighten
the noise band (8 seeds) + probe extreme compression (r'=2). Reuses indep Qᵢ (NO retrain). Same Qᵢ for
GeoMerge / γ-cap / naive. SD1.5 + HQ DPM++. MEASURED; honest; saves a grid per (task,budget).
Outputs: results/r4b_composition.json, samples/r4b_<group>_<task>_r<rp>.png
"""
import sys, os, json, statistics, itertools, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G = "/home/ubuntu/shangyu_comfyui/geopara_research"; SD = f"{G}/models/sd15"
NEG = "blurry, low quality, jpeg artifacts, watermark, text, deformed"
R = 8; SUFFIX = "indep"; SEEDS = tuple(range(1, 9)); PRESENT_THR = 0.5

CONC = {
 "dog":        dict(ref="data/dog",             obj="a dog",            cls="dog"),
 "sunglasses": dict(ref="data/pink_sunglasses", obj="sunglasses",       cls="sunglasses"),
 "backpack":   dict(ref="data/backpack",        obj="a backpack",       cls="backpack"),
 "teapot":     dict(ref="data/teapot",          obj="a teapot",         cls="teapot"),
 "candle":     dict(ref="data/candle",          obj="a candle",         cls="candle"),
 "rc_car":     dict(ref="data/rc_car",          obj="a toy car",        cls="toy car"),
 "watercolor": dict(ref="data/style_watercolor",obj="a watercolor painting", cls="watercolor", style=True),
 "sketch":     dict(ref="data/style_sketch",    obj="a pencil sketch",  cls="pencil sketch", style=True),
}
def cls(n): return CONC[n]["cls"]

# obj+obj pairs
A_PAIRS = [("dog","sunglasses"),("dog","backpack"),("dog","teapot"),("dog","candle"),
           ("sunglasses","backpack"),("sunglasses","teapot"),("backpack","teapot"),
           ("teapot","candle"),("rc_car","backpack"),("rc_car","sunglasses")]
# content+style (every object × each style)
B_PAIRS = [(o,s) for s in ("watercolor","sketch") for o in ("dog","teapot","backpack","rc_car","sunglasses","candle")]
# k=3
C_TRIPLES = [("dog","sunglasses","backpack"),("dog","teapot","candle"),("dog","sunglasses","teapot"),
             ("sunglasses","backpack","teapot"),("rc_car","backpack","candle")]
# k=4
D_QUADS = [("dog","sunglasses","backpack","teapot"),("dog","teapot","candle","sunglasses")]

def prompt_obj(names):
    p = ", ".join(f"sks {cls(n)}" for n in names)
    return f"a photo of {p}, all clearly in frame"
def prompt_style(obj, style):
    return f"a sks {cls(obj)} in sks {cls(style)} style"

# group -> list of (names, prompt), budgets
def build():
    tasks = []
    for a,b in A_PAIRS: tasks.append(("A",[a,b],prompt_obj([a,b]),[2,4,8]))
    for o,s in B_PAIRS: tasks.append(("B",[o,s],prompt_style(o,s),[2,4,8]))
    for t in C_TRIPLES: tasks.append(("C",list(t),prompt_obj(list(t)),[4,8,12]))
    for q in D_QUADS:   tasks.append(("D",list(q),prompt_obj(list(q)),[4,8,16]))
    return tasks

def geo_merge(Qs, ws, rp):
    Cc = torch.cat([(w**0.5)*Q for Q, w in zip(Qs, ws)], dim=1)
    U, _, _ = torch.linalg.svd(Cc, full_matrices=False); return U[:, :rp]
def gamma_cap(Qs, rp): return torch.linalg.qr(torch.cat(Qs, dim=1)).Q[:, :rp]
def naive_full(Qs):    return torch.cat(Qs, dim=1)
def ckpath(n): return f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt"

def main():
    pipe = StableDiffusionPipeline.from_pretrained(SD, torch_dtype=torch.float32, safety_checker=None, variant="fp16").to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True)
    ad = P.inject(pipe.unet, R, mode="vanilla")
    rc = {}
    def refs(n):
        if n not in rc: rc[n] = M.load_folder(f"{G}/{CONC[n]['ref']}")
        return rc[n]
    def render(merged, prompt):
        P.set_Qs(ad, merged)
        return [pipe(prompt, negative_prompt=NEG, num_inference_steps=40, guidance_scale=7.5,
                     generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in SEEDS]
    def score(ims, names):
        flags = [all(M.presence(im, CONC[n]["obj"]) > PRESENT_THR for n in names) for im in ims]
        per = {}
        for n in names:
            per[n] = {"presence": round(statistics.mean(M.presence(im, CONC[n]["obj"]) for im in ims), 3),
                      "clip_i": round(M.clip_i(ims, refs(n)), 3)}
            if not CONC[n].get("style"):
                per[n]["dino_i"] = round(M.dino_i(ims, refs(n)) or 0, 3)
        return {"all_present_rate": round(sum(flags)/len(ims), 3), "per_concept": per}
    def save_grid(gid, tname, prompt, rp, rows):
        w, h = rows[0][1][0].size; cw = 200; ch = int(h*cw/w); pad = 32; lw = 150
        grid = Image.new("RGB", (lw + len(SEEDS)*cw, pad + len(rows)*ch), (255,255,255)); dr = ImageDraw.Draw(grid)
        dr.text((4,4), f"[{gid}] r'={rp}  {prompt}", fill=(0,0,0))
        for r,(mlabel,ims,ap) in enumerate(rows):
            y = pad + r*ch
            dr.text((4,y+ch//2-12), mlabel, fill=(0,0,0))
            dr.text((4,y+ch//2+2), f"all-present={ap}", fill=(20,90,20) if ap>=0.6 else (150,20,20))
            for c,im in enumerate(ims): grid.paste(im.resize((cw,ch)), (lw+c*cw, y))
        grid.save(f"{G}/samples/r4b_{gid}_{tname}_r{rp}.png")

    out = {"A":[],"B":[],"C":[],"D":[]}
    tasks = build()
    print(f"# R4b: {len(tasks)} tasks, {len(SEEDS)} seeds")
    for gid, names, prompt, budgets in tasks:
        if not all(os.path.exists(ckpath(n)) for n in names):
            print(f"[skip] {names}"); continue
        k = len(names); Q = {n: torch.load(ckpath(n), map_location="cpu")["Qs"] for n in names}
        layers = [L for L in Q[names[0]] if all(L in Q[n] for n in names)]
        tname = "+".join(names)
        nv_ims = render({L: naive_full([Q[n][L] for n in names]) for L in layers}, prompt)
        nv_sc = score(nv_ims, names)
        entry = {"concepts": names, "prompt": prompt, "k": k, "naive_full": nv_sc, "budgets": {}}
        print(f"[{gid}] {tname:34s} naive={nv_sc['all_present_rate']}", flush=True)
        for rp in budgets:
            gm_ims = render({L: geo_merge([Q[n][L] for n in names],[1]*k,rp) for L in layers}, prompt)
            gc_ims = render({L: gamma_cap([Q[n][L] for n in names],rp) for L in layers}, prompt)
            gm_sc = score(gm_ims, names); gc_sc = score(gc_ims, names)
            d = round(gm_sc["all_present_rate"]-gc_sc["all_present_rate"], 3)
            entry["budgets"][rp] = {"geomerge": gm_sc, "gammacap": gc_sc, "delta_all_present": d}
            save_grid(gid, tname, prompt, rp, [
                (f"GeoMerge r'={rp}", gm_ims, gm_sc["all_present_rate"]),
                (f"gamma-cap r'={rp}", gc_ims, gc_sc["all_present_rate"]),
                ("naive (full)", nv_ims, nv_sc["all_present_rate"])])
            print(f"[{gid}] {tname:34s} r'={rp:2d} geo={gm_sc['all_present_rate']} gcap={gc_sc['all_present_rate']} Δ={d:+.3f}", flush=True)
        out[gid].append(entry)
    json.dump(out, open(f"{G}/results/r4b_composition.json","w"), indent=2)
    cells = [b["delta_all_present"] for gid in out for e in out[gid] for b in e["budgets"].values()]
    print(f"\n==== R4b aggregate: {len(cells)} cells, mean Δ={statistics.mean(cells):+.3f}, "
          f"tied={sum(c==0 for c in cells)} win(≥.125)={sum(c>=0.125 for c in cells)} loss(≤-.125)={sum(c<=-0.125 for c in cells)} ====")
    print("R4B_DONE")

if __name__ == "__main__":
    main()
