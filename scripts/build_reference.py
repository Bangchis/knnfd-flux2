"""Sample the multi-step teacher and cache encoder features (no images are kept).

python scripts/build_reference.py configs/klein4b_bs64.yaml [key=value ...]
Output: {prompts: [P], text: (P,dt), feats: {enc: (P,M,d)}}
"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knnfd import flux
from knnfd.encoders import load_encoders, encode
from knnfd.utils import Cfg

cfg = Cfg.load(sys.argv[1], sys.argv[2:])
dev = cfg.device or "cuda"
prompts = [l.strip() for l in open(cfg.ref.prompts) if l.strip()][: cfg.ref.n_prompts]
pipe = flux.load_pipe(cfg.model, cfg.dtype, dev)
encs = load_encoders(cfg.encoders, dev)
M, bs = cfg.ref.imgs_per_prompt, cfg.ref.batch
g = torch.Generator(dev).manual_seed(cfg.seed)
feats = {n: [] for n in encs}
text = []
for i in range(0, len(prompts), bs):
    p = prompts[i:i + bs]
    per = {n: [] for n in encs}
    for _ in range(M):
        img = flux.teacher_sample(pipe, p, cfg.resolution, cfg.ref.teacher_steps, g)
        with torch.no_grad():
            for n, f in encode(encs, img).items():
                per[n].append(f.float().cpu())
    for n in encs:
        feats[n].append(torch.stack(per[n], 1))             # (b, M, d)
    text.append(encs[cfg.search_encoder].text(p).float().cpu())
    if (i // bs) % 20 == 0:
        print(f"{i + len(p)}/{len(prompts)} prompts", flush=True)
os.makedirs(os.path.dirname(cfg.ref.out) or ".", exist_ok=True)
torch.save({"prompts": prompts, "text": torch.cat(text), "feats": {n: torch.cat(v) for n, v in feats.items()}}, cfg.ref.out)
print("saved", cfg.ref.out)
