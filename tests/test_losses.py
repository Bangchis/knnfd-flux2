"""CPU checks for the loss code (no models needed):  python tests/test_losses.py"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knnfd import losses

torch.manual_seed(0)
# 1) both local-FD routes agree
X, Y = torch.randn(5, 10, 6, dtype=torch.double), torch.randn(5, 10, 6, dtype=torch.double) * 1.5 + 0.3
a = losses.local_fd(X, Y)
Xc, Yc = X - X.mean(1, keepdim=True), Y - Y.mean(1, keepdim=True)
b = (X.mean(1) - Y.mean(1)).pow(2).sum(-1) + (Xc.pow(2).sum((1, 2)) + Yc.pow(2).sum((1, 2))
     - 2 * torch.linalg.svdvals(Xc @ Yc.transpose(1, 2)).sum(-1)) / 10
assert (a - b).abs().max() < 1e-4, (a - b).abs().max()

# 2) full pipeline on toy features: gradients finite, mass term reacts to imbalance
def two_mode(n, p, d=16):
    m = (torch.rand(n) < p).float()[:, None]
    return torch.cat([m * 6 - 3, torch.zeros(n, d - 1)], 1) + 0.4 * torch.randn(n, d)

ref = {"e": two_mode(2048, 0.5)}
proj = {"e": losses.pca_basis(ref["e"], 8)}
vals = []
for p in (0.5, 0.85):
    q, live = two_mode(1984, p), two_mode(64, p).requires_grad_()
    for metric in ("fd", "w1"):
        fd, m, _ = losses.knn_fd({"e": live}, {"e": q}, ref, live, q, ref["e"], k=32, n_anchor=64, metric=metric, mass=True, proj=proj)
        (fd + m).backward()
        assert torch.isfinite(live.grad).all()
    vals.append(m.item())
assert vals[1] > 3 * vals[0], vals

# 3) prompt-level term is ~0 for matched sets and grows when the student collapses
r = torch.randn(16, 4, 32)
assert losses.prompt_level(r.clone(), r) < 1e-6
assert losses.prompt_level(r.mean(1, keepdim=True).repeat(1, 4, 1), r) > 1.0

# 4) global FD decreases under direct optimisation
R = torch.randn(4000, 8) @ torch.randn(8, 8) * 0.5 + 2
x = torch.nn.Parameter(torch.randn(512, 8)); g = losses.GlobalFD(R, beta=0.0); opt = torch.optim.Adam([x], 1e-2)
first = None
for _ in range(400):
    l = g(x); first = first or l.item(); opt.zero_grad(); (l / (l.detach() + 1e-8)).backward(); opt.step()
assert l.item() < 0.05 * first, (first, l.item())
print("all loss tests passed; mass term balanced/imbalanced:", [round(v, 4) for v in vals])
