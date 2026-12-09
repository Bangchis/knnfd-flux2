"""Runs scripts/train.py end-to-end on CPU with tiny fake models (no FLUX download).
Checks the control flow: reference bank, queue, gradient caching, saving.
python tests/smoke_train.py"""
import os, runpy, sys, tempfile, torch, torch.nn as nn
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
from knnfd import flux, encoders

class FakeTF(nn.Module):
    def __init__(self):
        super().__init__(); self.lin = nn.Linear(8, 8)
    def enable_gradient_checkpointing(self): pass
class FakePipe:
    def __init__(self): self.transformer = FakeTF()
flux.load_pipe = lambda *a, **k: FakePipe()
flux.add_lora = lambda tf, r, t: [p.requires_grad_(True) for p in tf.parameters()]
flux.encode_prompts = lambda pipe, prompts: (torch.tensor([[float(len(p) % 7)] for p in prompts]).repeat(1, 8)[:, None], torch.zeros(len(prompts), 1, 4))
flux.make_noise = lambda pipe, n, res, g=None: (torch.randn(n, 12, 8, generator=g), torch.zeros(n, 12, 4))
flux.one_step = lambda pipe, noise, ids, pe, tid, res: torch.tanh(pipe.transformer.lin(noise + 0.1 * pe).mean(1)[:, :3, None, None].expand(-1, -1, 16, 16) + noise.mean((1, 2))[:, None, None, None])
class FakeEnc(nn.Module):
    def __init__(self, d):
        super().__init__(); self.c = nn.Conv2d(3, d, 4, 4)
    def forward(self, x): return self.c(x).mean((2, 3))
encoders.ENCODERS.update(siglip=lambda: FakeEnc(24), mae=lambda: FakeEnc(40))

with tempfile.TemporaryDirectory() as tmp:
    P, M = 50, 4
    torch.save({"prompts": [f"prompt {'x' * i}" for i in range(P)], "text": torch.randn(P, 24),
                "feats": {"siglip": torch.randn(P, M, 24), "mae": torch.randn(P, M, 40)}}, f"{tmp}/ref.pt")
    before = None
    for extra in ([], ["loss.metric=w1", "loss.global_fd=true", "loss.proj_dim=0"]):
        sys.argv = ["train.py", f"{root}/configs/klein4b_bs64.yaml", "device=cpu", f"ref.out={tmp}/ref.pt", f"out_dir={tmp}/run",
                    "steps=3", "queue_size=256", "prompts_per_batch=4", "loss.k=8", "loss.n_anchor=8", "loss.proj_dim=8",
                    "save_every=3", "sample_every=2", "log_every=1", "resolution=16"] + extra
        runpy.run_path(f"{root}/scripts/train.py", run_name="__main__")
        sd = torch.load(f"{tmp}/run/student_000003.pt")
        assert all(torch.isfinite(v).all() for v in sd.values()) and len(sd) == 2
    print("smoke train passed")
