"""Intra-prompt diversity: mean pairwise cosine distance among `seeds` images of the
same prompt, in a held-out encoder (DINOv2). Compares the one-step student to the teacher.

python scripts/eval_diversity.py configs/klein4b_bs64.yaml runs/klein4b_knnfd/student_003000.pt
"""
import os, sys, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knnfd import flux
from knnfd.encoders import load_encoders
from knnfd.utils import Cfg, load_trainable

cfg = Cfg.load(sys.argv[1], sys.argv[3:])
dev, n_prompts, seeds = cfg.device or "cuda", 64, 8
prompts = [l.strip() for l in open(cfg.ref.prompts) if l.strip()][-n_prompts:]   # tail = not used for training if n_prompts < file
enc = load_encoders(["dinov2"], dev)["dinov2"]
pipe = flux.load_pipe(cfg.model, cfg.dtype, dev)


def diversity(sample_fn):
    out = []
    for p in prompts:
        with torch.no_grad():
            f = F.normalize(enc(sample_fn([p] * seeds)).float(), dim=-1)
        sim = f @ f.T
        out.append((1 - sim[~torch.eye(seeds, dtype=torch.bool, device=dev)]).mean().item())
    return sum(out) / len(out)


print("teacher diversity:", diversity(lambda p: flux.teacher_sample(pipe, p, cfg.resolution, cfg.ref.teacher_steps)))
if cfg.lora_rank > 0:
    flux.add_lora(pipe.transformer, cfg.lora_rank, cfg.lora_targets)
load_trainable(pipe.transformer, sys.argv[2])


def student(p):
    pe, tid = flux.encode_prompts(pipe, p)
    noise, ids = flux.make_noise(pipe, len(p), cfg.resolution)
    return flux.one_step(pipe, noise, ids, pe, tid, cfg.resolution)


print("student diversity:", diversity(student))
