"""kNN-FD post-training of FLUX.2 klein into a one-step generator.

python scripts/train.py configs/klein4b_bs64.yaml [key=value ...]
e.g. FD-loss baseline:  loss.knn=false loss.mass=false loss.prompt_level=false loss.global_fd=true
"""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knnfd import flux, losses
from knnfd.encoders import load_encoders, encode
from knnfd.utils import Cfg, search_vec, save_trainable

cfg = Cfg.load(sys.argv[1], sys.argv[2:])
L = cfg.loss
dev = cfg.device or "cuda"
torch.manual_seed(cfg.seed)
os.makedirs(cfg.out_dir, exist_ok=True)
json.dump(cfg, open(f"{cfg.out_dir}/config.json", "w"), indent=1)

# ---------- models ----------
pipe = flux.load_pipe(cfg.model, cfg.dtype, dev)
encs = load_encoders(cfg.encoders, dev)
tf = pipe.transformer
if cfg.grad_checkpointing:
    tf.enable_gradient_checkpointing()
if cfg.lora_rank > 0:
    params = flux.add_lora(tf, cfg.lora_rank, cfg.lora_targets)
else:
    tf.requires_grad_(True)
    params = list(tf.parameters())
opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup)))
print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)

# ---------- reference ----------
bank = torch.load(cfg.ref.out)
prompts, P = bank["prompts"], len(bank["prompts"])
ref_pm = {n: bank["feats"][n].to(dev) for n in cfg.encoders}            # (P, M, d)
M = ref_pm[cfg.search_encoder].shape[1]
ref_txt = bank["text"].to(dev)                                           # (P, dt)
ref = {n: v.flatten(0, 1) for n, v in ref_pm.items()}                    # (P*M, d)
z_ref = search_vec(ref[cfg.search_encoder], ref_txt.repeat_interleave(M, 0), cfg.text_weight)
proj = {n: losses.pca_basis(ref[n].float(), L.proj_dim) for n in cfg.encoders} if L.proj_dim > 0 else None

n_s, B = cfg.samples_per_prompt, cfg.prompts_per_batch * cfg.samples_per_prompt


def generate(pid, noise, ids, grad):
    """One-step student images for prompt ids `pid` (one image per noise row)."""
    pe, tid = flux.encode_prompts(pipe, [prompts[i] for i in pid.tolist()])
    out = []
    with torch.set_grad_enabled(grad):
        for a in range(0, len(noise), cfg.micro_batch):
            s = slice(a, a + cfg.micro_batch)
            out.append(flux.one_step(pipe, noise[s], ids[s], pe[s], tid[s], cfg.resolution))
    return out


@torch.no_grad()
def features_nograd(pid, noise, ids):
    imgs = torch.cat(generate(pid, noise, ids, False))
    return {n: f.float() for n, f in encode(encs, imgs).items()}, imgs


# ---------- warm-start the queue with samples of the initial student ----------
queue, z_queue = {n: [] for n in cfg.encoders}, []
while sum(len(z) for z in z_queue) < cfg.queue_size:
    pid = torch.randint(0, P, (B,), device=dev)
    noise, ids = flux.make_noise(pipe, B, cfg.resolution)
    f, _ = features_nograd(pid, noise, ids)
    for n in cfg.encoders:
        queue[n].append(f[n])
    z_queue.append(search_vec(f[cfg.search_encoder], ref_txt[pid], cfg.text_weight))
queue = {n: torch.cat(v)[: cfg.queue_size] for n, v in queue.items()}
z_queue = torch.cat(z_queue)[: cfg.queue_size]
gfd = {n: losses.GlobalFD(ref[n], L.global_beta, queue[n]) for n in cfg.encoders} if L.global_fd else None
print("queue ready", flush=True)


def norm(x):
    return x / (x.detach().abs() + 1e-8)


# ---------- training ----------
t0 = time.time()
for step in range(cfg.steps):
    pid_p = torch.randint(0, P, (cfg.prompts_per_batch,), device=dev)
    pid = pid_p.repeat_interleave(n_s)
    noise, ids = flux.make_noise(pipe, B, cfg.resolution)

    # pass 1 (no grad): features of the whole batch, loss, and d(loss)/d(features)
    f0, _ = features_nograd(pid, noise, ids)
    f = {n: v.clone().requires_grad_(True) for n, v in f0.items()}
    txt = ref_txt[pid]
    z_live = search_vec(f[cfg.search_encoder], txt, cfg.text_weight)
    loss, log = 0.0, {}
    if L.knn:
        fd, m, raw = losses.knn_fd(f, queue, ref, z_live, z_queue, z_ref, k=L.k, n_anchor=L.n_anchor, metric=L.metric,
                              student_anchors=L.student_anchors, ref_anchors=L.ref_anchors,
                              mass=L.mass, mass_tau=L.mass_tau, proj=proj)
        loss = loss + fd
        log.update({f"knn/{n}": v for n, v in raw.items()})
        if m is not None:
            loss = loss + L.mass_weight * norm(m)
            log["mass"] = m.item()
    if L.prompt_level and M > 1 and n_s > 1:
        for n in cfg.encoders:
            pl = losses.prompt_level(f[n].view(cfg.prompts_per_batch, n_s, -1), ref_pm[n][pid_p])
            loss = loss + L.prompt_weight * norm(pl)
            log[f"prompt/{n}"] = pl.item()
    if L.global_fd:
        for n in cfg.encoders:
            g = gfd[n](f[n])
            loss = loss + L.global_weight * norm(g)
            log[f"gfd/{n}"] = g.item()
    grads = dict(zip(f, torch.autograd.grad(loss, list(f.values()), allow_unused=True)))

    # pass 2 (grad, micro-batches): push the cached feature gradients into the generator
    opt.zero_grad(set_to_none=True)
    pe, tid = flux.encode_prompts(pipe, [prompts[i] for i in pid.tolist()])
    for a in range(0, B, cfg.micro_batch):
        s = slice(a, a + cfg.micro_batch)
        img = flux.one_step(pipe, noise[s], ids[s], pe[s], tid[s], cfg.resolution)
        fl = encode(encs, img)
        sum((fl[n].float() * grads[n][s]).sum() for n in fl if grads[n] is not None).backward()
    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
    opt.step(); sched.step()

    # queue update (FIFO)
    with torch.no_grad():
        queue = {n: torch.cat([queue[n][B:], f0[n]]) for n in cfg.encoders}
        z_queue = torch.cat([z_queue[B:], z_live.detach()])

    if step % cfg.log_every == 0:
        print(f"step {step} " + " ".join(f"{k} {v:.4g}" for k, v in log.items())
              + f" [{time.time() - t0:.0f}s]", flush=True)
    if step % cfg.sample_every == 0:
        from torchvision.utils import save_image
        with torch.no_grad():
            g = torch.Generator(dev).manual_seed(0)
            pid_s = torch.arange(4, device=dev).repeat_interleave(4)
            nz, idz = flux.make_noise(pipe, 16, cfg.resolution, g)
            save_image((torch.cat(generate(pid_s, nz, idz, False)).float() + 1) / 2, f"{cfg.out_dir}/samples_{step:06d}.png", nrow=4)
    if (step + 1) % cfg.save_every == 0 or step == cfg.steps - 1:
        save_trainable(tf, f"{cfg.out_dir}/student_{step + 1:06d}.pt")
