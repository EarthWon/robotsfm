from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _dt_tensor(dt, z_ctx: torch.Tensor) -> torch.Tensor:
    """Return dt as [B, 1, 1, 1] or scalar-broadcast tensor on z_ctx device."""
    if torch.is_tensor(dt):
        dt_t = dt.to(device=z_ctx.device, dtype=z_ctx.dtype)
    else:
        dt_t = torch.tensor(float(dt), device=z_ctx.device, dtype=z_ctx.dtype)

    if dt_t.ndim == 0:
        dt_t = dt_t.view(1, 1, 1, 1)
    else:
        while dt_t.ndim < 4:
            dt_t = dt_t.unsqueeze(-1)
    return dt_t.clamp_min(1e-6)


def _masked_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if valid_mask is None:
        return F.smooth_l1_loss(pred, target)

    valid = valid_mask.to(device=pred.device, dtype=torch.bool).unsqueeze(-1)
    valid = valid.expand_as(pred)
    if not valid.any().item():
        return pred.sum() * 0.0
    return F.smooth_l1_loss(pred[valid], target[valid])


class ExactLagrangian(nn.Module):
    """
    Strict Lagrangian-style auxiliary loss.

    p_t = dL/dq_dot_t is computed explicitly and the damped
    Euler-Lagrange residual is matched with finite differences:
        dp/dt = dL/dq - D(q, q_dot) * q_dot
    """

    def __init__(self, d_model: int = 256):
        super().__init__()
        d_q = d_model // 2
        self.d_q = d_q

        self.L_net = nn.Sequential(
            nn.Linear(d_q * 2, d_q),
            nn.Tanh(),
            nn.Linear(d_q, d_q // 2),
            nn.Tanh(),
            nn.Linear(d_q // 2, 1),
        )
        self.D_net = nn.Sequential(
            nn.Linear(d_q * 2, d_q // 2),
            nn.Tanh(),
            nn.Linear(d_q // 2, d_q),
            nn.Softplus(),
        )

        n = sum(p.numel() for p in self.parameters())
        print(f'  ExactLagrangian: {n:,} params (d_q={d_q})')

    def lagrangian_loss(
        self,
        z_ctx: torch.Tensor,
        dt,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        zero = z_ctx.sum() * 0.0
        _, _, ctx_p, _ = z_ctx.shape

        if ctx_p < 3:
            return zero, zero, {}

        dt_t = _dt_tensor(dt, z_ctx)
        d_q = self.d_q
        q = z_ctx[..., :d_q]

        q_t = q[:, :, :-2, :]
        q_t1 = q[:, :, 1:-1, :].detach()
        q_t2 = q[:, :, 2:, :].detach()

        q_dot_t = (q_t1 - q_t) / dt_t
        q_dot_t1 = (q_t2 - q_t1) / dt_t

        L_t = self.L_net(torch.cat([q_t, q_dot_t], dim=-1))
        p_t = torch.autograd.grad(
            L_t.sum(), q_dot_t, create_graph=True,
        )[0]

        dL_dq = torch.autograd.grad(
            L_t.sum(), q_t, create_graph=False,
        )[0].detach()

        q_t1_rg = q_t1.requires_grad_(True)
        q_dot_t1_rg = q_dot_t1.requires_grad_(True)
        L_t1 = self.L_net(torch.cat([q_t1_rg, q_dot_t1_rg], dim=-1))
        p_t1 = torch.autograd.grad(
            L_t1.sum(), q_dot_t1_rg, create_graph=False,
        )[0].detach()

        dp_dt = (p_t1 - p_t) / dt_t

        D_in = torch.cat([q_t.detach(), q_dot_t.detach()], dim=-1)
        D_val = self.D_net(D_in) * q_dot_t.detach()

        valid = None
        if mask is not None:
            valid = ~(mask[:, :, :-2] | mask[:, :, 1:-1] | mask[:, :, 2:])

        lag_loss = _masked_smooth_l1(dp_dt, dL_dq - D_val, valid)
        info = {'exact_lag_loss': lag_loss.item()}
        return zero, lag_loss, info


class LatentSecondOrderDynamics(nn.Module):
    """
    Practical latent q/v second-order dynamics regularizer.

    encoded is split as [q | v]. The loss encourages:
        L_kin: v ~= dq/dt
        L_dyn: dv/dt ~= dL/dq - D(q, v) * v

    This is intentionally weaker than a strict Lagrangian system because v is
    used directly as a velocity/momentum proxy instead of p = dL/dv.
    """

    def __init__(self, d_model: int = 256):
        super().__init__()
        d_q = d_model // 2
        self.d_q = d_q

        self.L_net = nn.Sequential(
            nn.Linear(d_q * 2, d_q),
            nn.Tanh(),
            nn.Linear(d_q, d_q // 2),
            nn.Tanh(),
            nn.Linear(d_q // 2, 1),
        )
        self.D_net = nn.Sequential(
            nn.Linear(d_q * 2, d_q // 2),
            nn.Tanh(),
            nn.Linear(d_q // 2, d_q),
            nn.Softplus(),
        )

        n = sum(p.numel() for p in self.parameters())
        print(f'  LatentSecondOrderDynamics: {n:,} params (d_q={d_q})')

    def lagrangian_loss(
        self,
        z_ctx: torch.Tensor,
        dt,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        zero = z_ctx.sum() * 0.0
        _, _, ctx_p, _ = z_ctx.shape

        if ctx_p < 2:
            return zero, zero, {}

        d_q = self.d_q
        q = z_ctx[..., :d_q]
        v = z_ctx[..., d_q:]

        valid_pair = None
        if mask is not None:
            valid_pair = ~(mask[:, :, 1:] | mask[:, :, :-1])

        # L_kin: v_t ≈ q_{t+1} - q_t  (dt 제거 → Hz 독립적)
        dq = (q[:, :, 1:, :] - q[:, :, :-1, :]).detach()
        kin_loss = _masked_smooth_l1(v[:, :, :-1, :], dq, valid_pair)

        q_t = q[:, :, :-1, :]
        v_t = v[:, :, :-1, :].detach()
        v_t1 = v[:, :, 1:, :].detach()

        # L_dyn: ∂L/∂q - D ≈ v_{t+1} - v_t  (dt 제거 → Hz 독립적)
        dv = (v_t1 - v_t).detach()

        L_val = self.L_net(torch.cat([q_t, v_t], dim=-1))
        dL_dq = torch.autograd.grad(
            L_val.sum(), q_t, create_graph=True,
        )[0]

        D_in = torch.cat([q_t.detach(), v_t.detach()], dim=-1)
        D_val = self.D_net(D_in) * v_t.detach()

        lag_loss = _masked_smooth_l1(dL_dq - D_val, dv, valid_pair)
        info = {
            'kin_loss': kin_loss.item(),
            'lag_loss': lag_loss.item(),
        }
        return kin_loss, lag_loss, info


# Backward-compatible name for earlier experiment/config strings.
LatentLagrangian = LatentSecondOrderDynamics


def make_physics_net(cfg) -> Optional[nn.Module]:
    """Create the optional auxiliary dynamics network."""
    t = cfg.physics_loss_type
    if t == 'exact':
        return ExactLagrangian(d_model=cfg.d_model)
    if t == 'latent':
        return LatentSecondOrderDynamics(d_model=cfg.d_model)
    if t == 'none':
        return None
    raise ValueError(
        f"physics_loss_type must be 'exact', 'latent', or 'none'. Got: {t!r}"
    )
