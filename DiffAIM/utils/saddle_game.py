from typing import Dict, Iterable, List, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


def precompute_fr_anchors(
    surrogate_models: Dict[str, torch.nn.Module],
    src_img: torch.Tensor,
    tgt_img: torch.Tensor,
) -> Dict[str, Dict[str, Union[torch.Tensor, Tuple[int, int]]]]:
    """Pre-compute normalized source and target features for all surrogate FR models."""
    anchors: Dict[str, Dict[str, Union[torch.Tensor, Tuple[int, int]]]] = {}
    batch_size = src_img.shape[0]
    with torch.no_grad():
        for model_name, model in surrogate_models.items():
            input_size = (160, 160) if model_name == "FaceNet" else (112, 112)
            src_resized = F.adaptive_avg_pool2d(src_img, input_size)
            tgt_resized = F.adaptive_avg_pool2d(tgt_img, input_size)
            src_feat = model(src_resized).reshape(batch_size, -1)
            tgt_feat = model(tgt_resized).reshape(batch_size, -1)
            anchors[model_name] = {
                "src": F.normalize(src_feat, p=2, dim=-1, eps=1e-12).detach(),
                "tgt": F.normalize(tgt_feat, p=2, dim=-1, eps=1e-12).detach(),
                "input_size": input_size,
            }
    return anchors


def compute_branch_utility_and_grad(
    img_leaf: torch.Tensor,
    branch_fn,
    surrogate_models: Dict[str, torch.nn.Module],
    fr_anchors: Dict[str, Dict[str, Union[torch.Tensor, Tuple[int, int]]]],
    lambda_src: float = 1.5,
    tau_tgt: float = 0.75,
    tau_src: float = -0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute bounded dual-margin branch utility and pixel-leaf gradient with retain_graph=False."""
    x_branch = branch_fn(img_leaf)
    batch_size = x_branch.shape[0]

    s_raw_list: List[torch.Tensor] = []
    u_list: List[torch.Tensor] = []

    for model_name, model in surrogate_models.items():
        anchor = fr_anchors[model_name]
        input_size = anchor["input_size"]
        cur_resized = F.adaptive_avg_pool2d(x_branch, input_size)
        cur_feat = F.normalize(model(cur_resized).reshape(batch_size, -1), p=2, dim=-1, eps=1e-12)

        c_tgt = (cur_feat * anchor["tgt"]).sum(dim=-1).mean()
        c_src = (cur_feat * anchor["src"]).sum(dim=-1).mean()

        s_raw_list.append((c_tgt - c_src + 1.0).detach())
        u_i = torch.clamp(c_tgt, max=tau_tgt) - lambda_src * torch.clamp(c_src, min=tau_src)
        u_list.append(u_i)

    s_raw_tensor = torch.stack(s_raw_list).detach()
    w_m = torch.softmax(1.0 - s_raw_tensor, dim=0).detach()
    ell_m = torch.sum(w_m * torch.stack(u_list))

    if ell_m.requires_grad:
        grad_out = torch.autograd.grad(ell_m, img_leaf, retain_graph=False, allow_unused=True)[0]
    else:
        grad_out = None

    g_m = torch.zeros_like(img_leaf) if grad_out is None else grad_out.detach()
    return ell_m.detach(), g_m


class FixedShareMWU:
    """Warm-started Fixed-Share KL-MWU adversary over the M-branch probability simplex."""

    def __init__(
        self,
        M: int = 4,
        eta_q: float = 0.10,
        gamma: float = 0.05,
        device: Union[str, torch.device] = "cpu",
    ):
        if M <= 0:
            raise ValueError(f"M must be positive, got {M}")
        self.M = int(M)
        self.eta_q = float(eta_q)
        self.gamma = float(gamma)
        self.device = device
        self.q = torch.full((self.M,), 1.0 / self.M, dtype=torch.float32, device=self.device)
        self.step_count = 0

    def update(self, utilities: Union[torch.Tensor, Sequence[float], Iterable[torch.Tensor]]) -> torch.Tensor:
        if isinstance(utilities, torch.Tensor):
            ell = utilities.detach().to(device=self.q.device, dtype=torch.float32).reshape(self.M)
        else:
            vals = [u.detach().item() if isinstance(u, torch.Tensor) else float(u) for u in utilities]
            ell = torch.tensor(vals, dtype=torch.float32, device=self.q.device).reshape(self.M)

        log_q_prev = torch.log(self.q.clamp(min=1e-12))
        q_tilde = torch.softmax(log_q_prev - self.eta_q * ell, dim=0)
        self.q = (1.0 - self.gamma) * q_tilde + self.gamma / self.M
        self.q = self.q / self.q.sum()
        self.step_count += 1
        return self.q.clone()

    def entropy(self) -> float:
        q_safe = self.q.clamp(min=1e-12)
        return float(-(self.q * torch.log(q_safe)).sum().item())


def pcgrad_aggregate(
    grads: Sequence[torch.Tensor],
    q_weights: Union[torch.Tensor, Sequence[float]],
    perm_seed: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Resolve inter-branch gradient conflicts via fixed-seed PCGrad and mix with q_weights."""
    m_count = len(grads)
    if m_count == 0:
        raise ValueError("grads must be non-empty")

    ref = grads[0]
    if isinstance(q_weights, torch.Tensor):
        q = q_weights.detach().to(device=ref.device, dtype=ref.dtype).reshape(m_count)
    else:
        q = torch.tensor(list(q_weights), device=ref.device, dtype=ref.dtype).reshape(m_count)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(perm_seed))
    perm = torch.randperm(m_count, generator=gen).tolist()

    g_atk = torch.zeros_like(ref)
    for m in range(m_count):
        g_tilde = grads[m].detach().clone()
        for n in perm:
            if n == m:
                continue
            g_n = grads[n].detach()
            dot = (g_tilde * g_n).sum()
            if dot.item() < 0.0:
                denom = (g_n * g_n).sum() + eps
                g_tilde = g_tilde - (dot / denom) * g_n
        g_atk = g_atk + q[m] * g_tilde

    return g_atk.detach()


def one_way_lpips_project(
    g_atk: torch.Tensor,
    img_leaf: torch.Tensor,
    src_img: torch.Tensor,
    lpips_fn,
    lpips_eps: float = 0.01,
    id_weight: float = 1.0,
    lpips_weight: float = 8.0,
    eps: float = 1e-8,
    enable_projection: bool = True,
    return_stats: bool = False,
):
    """Dead-zone-aware one-way half-space LPIPS projection in pixel space."""
    d_lpips = lpips_fn(img_leaf, src_img).mean()
    d_val = float(d_lpips.detach().item())

    if d_val <= lpips_eps:
        g_img = float(id_weight) * g_atk.detach()
        hinge_val = 0.0
    else:
        if d_lpips.requires_grad:
            grad_d = torch.autograd.grad(d_lpips, img_leaf, retain_graph=False, allow_unused=True)[0]
        else:
            grad_d = None
        g_lpips = torch.zeros_like(img_leaf) if grad_d is None else (-grad_d).detach()

        g_atk_proj = g_atk.detach()
        if enable_projection:
            dot = (g_atk_proj * g_lpips).sum()
            if dot.item() < 0.0:
                denom = (g_lpips * g_lpips).sum() + eps
                g_atk_proj = g_atk_proj - (dot / denom) * g_lpips

        g_img = float(id_weight) * g_atk_proj + float(lpips_weight) * g_lpips
        hinge_val = d_val - float(lpips_eps)

    if return_stats:
        return g_img.detach(), hinge_val
    return g_img.detach()
