#!/usr/bin/env python3
"""Round 4 — synthetic multi-concept COMPOSITION (real same-frame composites for Figure 1 + appendix).

Reuses already-trained independent-init Qᵢ (NO retrain): re-merges them and re-renders with COMPOSITION
prompts (two/three concepts in one frame). GeoMerge vs γ-cap vs naive(stack-both,full), SAME Qᵢ for all.
SD1.5 + HQ DPM++ (matches main text). MEASURED; negatives reported; nothing cherry-picked.

Pre-registered "visible composition win": at some budget, GeoMerge all-present-rate ≥ γ-cap + 0.20pp.
If no tier clears it → honestly "no significant composition difference (generative floor)" (matches §G).
NOTE: hybrid-artifact rate + N≈20 human eval are a LOCAL human follow-up — NOT fabricated here.
"""
import sys, os, json, statistics, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import para_sd15 as P, metrics as M
G = "/home/ubuntu/shangyu_comfyui/geopara_research"; SD = f"{G}/models/sd15"
NEG = "blurry, low quality, jpeg artifacts, watermark, text, deformed"
R = 8; SUFFIX = "indep"; SEEDS = (1, 2, 3, 4, 5)
PRESENT_THR = 0.5
WIN_PP = 0.20

CONC = {
 "dog":        dict(ref="data/dog",             obj="a dog"),
 "sunglasses": dict(ref="data/pink_sunglasses", obj="sunglasses"),
 "backpack":   dict(ref="data/backpack",        obj="a backpack"),
 "teapot":     dict(ref="data/teapot",          obj="a teapot"),
 "candle":     dict(ref="data/candle",          obj="a candle"),
 "rc_car":     dict(ref="data/rc_car",          obj="a toy car"),
 "watercolor": dict(ref="data/style_watercolor",obj="a watercolor painting", style=True),
 "sketch":     dict(ref="data/style_sketch",    obj="a pencil sketch",        style=True),
}
# (names, prompt). budgets per group below.
GROUP_A = [
 (["dog","sunglasses"],  "a photo of sks dog wearing sks sunglasses"),
 (["dog","backpack"],    "a photo of sks dog carrying a sks backpack"),
 (["teapot","sunglasses"],"a photo of a sks teapot next to a pair of sks sunglasses"),
 (["rc_car","backpack"], "a photo of a sks toy car beside a sks backpack"),
]
GROUP_B = [
 (["dog","watercolor"],  "a sks dog in sks watercolor style"),
 (["teapot","sketch"],   "a sks teapot in sks pencil sketch style"),
 (["backpack","watercolor"],"a sks backpack in sks watercolor style"),
]
GROUP_C = [
 (["dog","sunglasses","backpack"], "a sks dog wearing sks sunglasses, next to a sks backpack"),
 (["dog","teapot","candle"],       "a sks dog with a sks teapot and a sks candle"),
]
BUDGETS = {"A": [4, 8, 12], "B": [4, 8, 12], "C": [8, 12]}

def geo_merge(Qs, ws, rp):
    Cc = torch.cat([(w**0.5)*Q for Q, w in zip(Qs, ws)], dim=1)
    U, _, _ = torch.linalg.svd(Cc, full_matrices=False); return U[:, :rp]
def gamma_cap(Qs, rp): return torch.linalg.qr(torch.cat(Qs, dim=1)).Q[:, :rp]
def naive_full(Qs):    return torch.cat(Qs, dim=1)   # stack both; vanilla Qmat orthonormalizes the full span

def ckpath(n): return f"{G}/ckpts/{n}_{SUFFIX}_r{R}.pt"

def main():
    pipe = StableDiffusionPipeline.from_pretrained(SD, torch_dtype=torch.float32, safety_checker=None, variant="fp16").to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True)
    ad = P.inject(pipe.unet, R, mode="vanilla")          # inject once; swap Q per config
    refs_cache = {}
    def refs(n):
        if n not in refs_cache: refs_cache[n] = M.load_folder(f"{G}/{CONC[n]['ref']}")
        return refs_cache[n]

    def render(merged, prompt):
        P.set_Qs(ad, merged)
        ims = [pipe(prompt, negative_prompt=NEG, num_inference_steps=40, guidance_scale=7.5,
                    generator=torch.Generator("cuda").manual_seed(s)).images[0] for s in SEEDS]
        return ims

    def score(ims, names):
        per = {}
        all_present_flags = []
        for im in ims:
            flags = []
            for n in names:
                flags.append(M.presence(im, CONC[n]["obj"]) > PRESENT_THR)
            all_present_flags.append(all(flags))
        for n in names:
            pres = [M.presence(im, CONC[n]["obj"]) for im in ims]
            ci = M.clip_i(ims, refs(n))
            di = (M.dino_i(ims, refs(n)) or 0) if not CONC[n].get("style") else None
            per[n] = {"presence": round(statistics.mean(pres), 3),
                      "clip_i": round(ci, 3),
                      **({"dino_i": round(di, 3)} if di is not None else {})}
        return {"all_present_rate": round(sum(all_present_flags)/len(ims), 3), "per_concept": per}

    out = {"A": [], "B": [], "C": []}
    grids = []   # (group, taskname, prompt, {method@budget: (ims, score)})
    for gid, tasks in (("A", GROUP_A), ("B", GROUP_B), ("C", GROUP_C)):
        for names, prompt in tasks:
            if not all(os.path.exists(ckpath(n)) for n in names):
                print(f"[skip] {names} missing ckpt"); continue
            k = len(names); Q = {n: torch.load(ckpath(n), map_location="cpu")["Qs"] for n in names}
            layers = [L for L in Q[names[0]] if all(L in Q[n] for n in names)]
            tname = "+".join(names)
            entry = {"concepts": names, "prompt": prompt, "k": k, "budgets": {}}
            cellbank = {}
            # naive (full) — budget-independent, render once
            nv = {L: naive_full([Q[n][L] for n in names]) for L in layers}
            nv_ims = render(nv, prompt); nv_sc = score(nv_ims, names)
            entry["naive_full"] = nv_sc; cellbank["naive"] = (nv_ims, nv_sc)
            print(f"[{gid}] {tname:30s} naive(full) all-present={nv_sc['all_present_rate']}", flush=True)
            for rp in BUDGETS[gid]:
                gm = {L: geo_merge([Q[n][L] for n in names], [1]*k, rp) for L in layers}
                gc = {L: gamma_cap([Q[n][L] for n in names], rp) for L in layers}
                gm_ims = render(gm, prompt); gm_sc = score(gm_ims, names)
                gc_ims = render(gc, prompt); gc_sc = score(gc_ims, names)
                d = round(gm_sc["all_present_rate"] - gc_sc["all_present_rate"], 3)
                entry["budgets"][rp] = {"geomerge": gm_sc, "gammacap": gc_sc, "delta_all_present": d}
                cellbank[f"geo@{rp}"] = (gm_ims, gm_sc); cellbank[f"gcap@{rp}"] = (gc_ims, gc_sc)
                print(f"[{gid}] {tname:30s} r'={rp:2d}  geo={gm_sc['all_present_rate']} gcap={gc_sc['all_present_rate']} Δ={d:+.3f}", flush=True)
            # decision per task
            best = max((entry["budgets"][rp]["delta_all_present"] for rp in entry["budgets"]), default=0.0)
            entry["max_delta_all_present"] = best
            entry["verdict"] = "composition-visible-win" if best >= WIN_PP else "no-significant-difference"
            out[gid].append(entry)
            # grid for the TIGHTEST budget (where starvation is most likely)
            tight = min(BUDGETS[gid])
            grids.append((gid, tname, prompt, tight, {
                "GeoMerge r'=%d" % tight: cellbank[f"geo@{tight}"],
                "gamma-cap r'=%d" % tight: cellbank[f"gcap@{tight}"],
                "naive (full)": cellbank["naive"]}))

    json.dump(out, open(f"{G}/results/r4_composition.json", "w"), indent=2)

    # ---- annotated grids: rows=methods, cols=seeds ----
    os.makedirs(f"{G}/samples", exist_ok=True)
    for gid, tname, prompt, tight, methods in grids:
        rows = list(methods.items())
        sc0 = rows[0][1][0][0].size
        w, h = sc0; cw = 220; ch = int(h*cw/w); pad_top = 34; label_w = 150
        ncol = len(SEEDS)
        grid = Image.new("RGB", (label_w + ncol*cw, pad_top + len(rows)*ch), (255, 255, 255))
        dr = ImageDraw.Draw(grid)
        dr.text((4, 4), f"[{gid}] {prompt}", fill=(0, 0, 0))
        for r, (mlabel, (ims, sc)) in enumerate(rows):
            y = pad_top + r*ch
            ap = sc["all_present_rate"]
            dr.text((4, y+ch//2-12), mlabel, fill=(0, 0, 0))
            dr.text((4, y+ch//2+2), f"all-present={ap}", fill=(20, 90, 20) if ap >= 0.6 else (150, 20, 20))
            for c, im in enumerate(ims):
                grid.paste(im.resize((cw, ch)), (label_w + c*cw, y))
        grid.save(f"{G}/samples/r4_{gid}_{tname}.png")
        print(f"grid -> samples/r4_{gid}_{tname}.png", flush=True)

    # ---- overall verdict ----
    any_win = any(e["verdict"] == "composition-visible-win" for gid in out for e in out[gid])
    print("\n==== R4 VERDICT:", "VISIBLE WIN EXISTS" if any_win else "NO SIGNIFICANT COMPOSITION DIFFERENCE (generative floor)", "====")
    for gid in out:
        for e in out[gid]:
            print(f"  [{gid}] {'+'.join(e['concepts'])}: max Δall-present={e['max_delta_all_present']:+.3f} -> {e['verdict']}")
    print("R4_DONE")

if __name__ == "__main__":
    main()
