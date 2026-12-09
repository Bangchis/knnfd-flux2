"""kNN-FD and friends. Pure functions on feature tensors, no model code here.

Conventions: `live` features carry gradient; queue / reference features do not.
Every loss returns a scalar; callers divide by the detached value to normalise.
"""
import torch


def _sqrtm_psd(S, eps=1e-6):
    w, V = torch.linalg.eigh(S)
    return (V * w.clamp_min(eps).sqrt().unsqueeze(-2)) @ V.transpose(-1, -2)


def _bures_cross(Sx, Sy_sqrt):
    M = Sy_sqrt @ Sx @ Sy_sqrt
    w = torch.linalg.eigvalsh(0.5 * (M + M.transpose(-1, -2)))
    return w.clamp_min(1e-10).sqrt().sum(-1)


def local_fd(X, Y):
    """FD between clusters X (A,k,d) and Y (A,k,d). Uses d x d covariances when
    d <= k, else the k x k nuclear-norm form (no d x d matrix is ever built)."""
    k, d = X.shape[1], X.shape[2]
    mx, my = X.mean(1), Y.mean(1)
    Xc, Yc = X - mx[:, None], Y - my[:, None]
    if d <= k:
        eye = 1e-6 * torch.eye(d, dtype=X.dtype, device=X.device)
        Sx, Sy = Xc.transpose(1, 2) @ Xc / k + eye, Yc.transpose(1, 2) @ Yc / k + eye
        tr = Sx.diagonal(dim1=1, dim2=2).sum(-1) + Sy.diagonal(dim1=1, dim2=2).sum(-1)
        cov = tr - 2 * _bures_cross(Sx, _sqrtm_psd(Sy))
    else:
        cross = torch.linalg.svdvals(Xc @ Yc.transpose(1, 2)).sum(-1)
        cov = (Xc.pow(2).sum((1, 2)) + Yc.pow(2).sum((1, 2)) - 2 * cross) / k
    return (mx - my).pow(2).sum(-1) + cov


def local_w1(X, Y):
    """Empirical W1 between clusters via optimal k x k matching (CPU Hungarian)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    with torch.no_grad():
        C = torch.cdist(X, Y).float().cpu().numpy()
        idx = torch.as_tensor(np.stack([linear_sum_assignment(c)[1] for c in C]), device=X.device)
    Ym = torch.gather(Y, 1, idx[:, :, None].expand(-1, -1, Y.shape[-1]))
    return (X - Ym).pow(2).sum(-1).add(1e-12).sqrt().mean(1)


def pca_basis(ref, dim):
    """Top-`dim` PCA basis of reference features (N,d) -> (mean (d,), basis (d,dim))."""
    mu = ref.mean(0)
    _, _, V = torch.pca_lowrank(ref - mu, q=dim, center=False)
    return mu, V[:, :dim]


def knn_fd(live, queue, ref, z_live, z_queue, z_ref, k=32, n_anchor=64, metric="fd",
           student_anchors=True, ref_anchors=True, mass=False, mass_tau=0.1, proj=None):
    """Local FD on k-NN clusters around shared anchors.

    live / queue / ref : dict name -> (B,d) / (Q,d) / (N,d) features per encoder
    z_*                : search-space vectors (e.g. [img ; lambda * txt]) for each set
    proj               : optional dict name -> (mean, basis) to project features
                         before the local FD (keeps local covariances well-conditioned)
    Returns (fd_term, mass_term or None, raw local distance per encoder). Gradient reaches the generator through
    the live rows that fall in a cluster (and through z_live for the mass term).
    """
    names = list(live)
    P = {n: torch.cat([queue[n], live[n]]) if queue[n] is not None else live[n] for n in names}
    zP = torch.cat([z_queue, z_live]) if z_queue is not None else z_live
    nP, B = len(zP), len(z_live)
    if len(z_ref) > nP:                      # equal populations: k neighbours = equal mass
        sub = torch.randperm(len(z_ref), device=z_ref.device)[:nP]
        z_ref, ref = z_ref[sub], {n: ref[n][sub] for n in names}
    nR = len(z_ref)
    anchors = []
    if student_anchors:
        anchors.append(z_live.detach()[torch.randperm(B, device=z_live.device)[:n_anchor]])
    if ref_anchors:
        anchors.append(z_ref[torch.randperm(nR, device=z_ref.device)[:n_anchor]])
    A = torch.cat(anchors).float()
    dP, dR = torch.cdist(A, zP.detach().float()), torch.cdist(A, z_ref.float())
    k = min(k, nP, nR)
    iP = dP.topk(k, largest=False).indices
    vR, iR = dR.topk(k, largest=False)

    fd, raw = 0.0, {}
    for n in names:
        X, Y = P[n][iP].float(), ref[n][iR].float()
        if proj is not None and proj.get(n) is not None:
            mu, V = proj[n]
            X, Y = (X - mu) @ V, (Y - mu) @ V
        lf = local_w1(X, Y) if metric == "w1" else local_fd(X, Y)
        raw[n] = lf.detach().mean().item()
        fd = fd + (lf / (lf.detach().mean() + 1e-8)).mean()

    m = None
    if mass:
        # soft count of points inside the reference k-NN ball, student vs reference.
        # Both sides use the same soft window, so the ratio is 1 when densities match.
        r = vR[:, -1:]
        width = mass_tau * r.mean().clamp_min(1e-6)
        kc = min(nP, nR, 4 * k)
        iC = dP.topk(kc, largest=False).indices
        d = (zP[iC].float() - A[:, None]).norm(dim=-1)           # live rows carry grad
        cP = torch.sigmoid((r - d) / width).sum(1) / nP
        cR = torch.sigmoid((r - dR.topk(kc, largest=False).values) / width).sum(1) / nR
        m = (cP.clamp_min(1e-8) / cR.clamp_min(1e-8)).log().pow(2).mean()
    return fd, m, raw


def prompt_level(live, ref):
    """Per-prompt first moment + total variance.
    live: (P,n,d) student samples per prompt (grad); ref: (P,m,d) reference samples."""
    live, ref = live.float(), ref.float()
    mean = (live.mean(1) - ref.mean(1)).pow(2).sum(-1)
    sd_l = live.var(1, unbiased=True).sum(-1).add(1e-8).sqrt()
    sd_r = ref.var(1, unbiased=True).sum(-1).add(1e-8).sqrt()
    return (mean + (sd_l - sd_r).pow(2)).mean()


class GlobalFD:
    """FD-loss (Yang et al. 2026): EMA moments, gradient through the current batch."""

    def __init__(self, ref, beta=0.99, init=None):
        R = ref.double()
        self.mu_r, self.S_r = R.mean(0), torch.cov(R.T)
        self.S_r_sqrt = _sqrtm_psd(self.S_r)
        self.beta, self.mu, self.M = beta, None, None
        if init is not None:
            F = init.double()
            self.mu, self.M = F.mean(0), F.T @ F / len(F)

    def __call__(self, x):
        x = x.double()
        mb, Mb = x.mean(0), x.T @ x / len(x)
        mu = mb if self.mu is None else self.beta * self.mu + (1 - self.beta) * mb
        M = Mb if self.M is None else self.beta * self.M + (1 - self.beta) * Mb
        S = M - torch.outer(mu, mu)
        tr = S.trace() + self.S_r.trace()
        loss = (mu - self.mu_r).pow(2).sum() + tr - 2 * _bures_cross(S, self.S_r_sqrt)
        self.mu, self.M = mu.detach(), M.detach()
        return loss.float()
