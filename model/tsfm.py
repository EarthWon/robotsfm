from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..config import Config
from .attention import TransformerEncoder
from .distributions import (
    N_DIST_PARAMS,
    PI_KEYS,
    MoiraiMixtureDistribution,
    _component_balance_loss,
    _pi_dict,
)
from .embedding import EmbeddingPipeline
from .heads import OutputHead
from .masking import BlockMasking
from .physics import make_physics_net


class RobotTSFM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg       = cfg
        self.embedding = EmbeddingPipeline(cfg)
        self.masking   = BlockMasking(cfg)
        self.encoder   = TransformerEncoder(cfg)
        self.out_proj  = OutputHead(cfg.patch_sizes, cfg.d_model, N_DIST_PARAMS)
        self.physics_net = make_physics_net(cfg)   # ExactLagrangian | LatentSecondOrderDynamics | None

        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'Parameters: {n:,}')
        if self.physics_net is not None:
            pn = sum(p.numel() for p in self.physics_net.parameters() if p.requires_grad)
            print(f'  physics_net ({cfg.physics_loss_type}): {pn:,}')

    def forward(self, batch, training=True):
        mask = None
        stats_mask = None
        horizon_start = None
        if training:
            B = batch[0]['patches'].shape[0]
            N = batch[0]['patches'].shape[2]
            C = sum(sg['patches'].shape[1] for sg in batch)
            device = batch[0]['patches'].device
            mask, horizon_start = self.masking.make_mask(B, C, N, device)
            stats_mask = ~mask

        valids = []
        valid_patches = []
        for sg in batch:
            valid = sg.get('valid', None)
            if valid is None:
                valid = torch.ones_like(sg['patches'], dtype=torch.bool)
            else:
                valid = valid.to(device=sg['patches'].device, dtype=torch.bool)
            valids.append(valid)
            valid_patches.append(valid.any(dim=-1))
        valid_patch = torch.cat(valid_patches, dim=1)

        tokens, stats, targets = self.embedding(batch, stats_mask=stats_mask)
        if training:
            tokens, mask = self.masking.apply(tokens, mask)
        tokens = tokens.masked_fill(~valid_patch.unsqueeze(-1), 0.0)
        encoded = self.encoder(tokens, horizon_start=horizon_start, valid_patch=valid_patch)
        N_tok   = tokens.shape[2]
        raws    = self.out_proj(encoded, batch)
        affines = self._build_affine_per_group(stats, N_tok)

        # ── Auxiliary dynamics loss (per channel group, per-sample dt) ──
        kin_loss_val, lag_loss_val = None, None
        if training and self.physics_net is not None and horizon_start is not None:
            ctx_p = horizon_start
            kin_sum = torch.tensor(0.0, device=encoded.device)
            lag_sum = torch.tensor(0.0, device=encoded.device)
            c_offset = 0
            n_groups = len(batch)

            for sg, valid_g in zip(batch, valids):
                C_g = sg['patches'].shape[1]
                dt = sg.get('dt', sg['patch_size'] / sg['hz'])
                z_ctx_g = encoded[:, c_offset:c_offset + C_g, :ctx_p, :]
                valid_patch_g = valid_g.any(dim=-1)
                mask_g = mask[:, c_offset:c_offset + C_g, :ctx_p] | ~valid_patch_g[:, :, :ctx_p]
                kin_g, lag_g, _ = self.physics_net.lagrangian_loss(z_ctx_g, dt, mask=mask_g)
                kin_sum += kin_g
                lag_sum += lag_g
                c_offset += C_g

            kin_loss_val = kin_sum / n_groups
            lag_loss_val = lag_sum / n_groups

        result = {'raw': raws, 'affines': affines, 'targets': targets, 'valids': valids}
        if mask is not None:
            result['mask'] = mask
        if kin_loss_val is not None:
            result['kin_loss'] = kin_loss_val
        if lag_loss_val is not None:
            result['lag_loss'] = lag_loss_val
        return result

    def _build_affine_per_group(self, stats, N: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        result = []
        for mean, std in stats:
            B, C, _ = mean.shape
            result.append((mean.expand(B, C, N), std.expand(B, C, N)))
        return result

    def loss(self, out, step: int = 0):
        assert 'mask' in out
        mask = out['mask']  # [B, C_total, N]
        nll_sum     = torch.tensor(0.0, device=mask.device)
        balance_sum = torch.tensor(0.0, device=mask.device)
        pi_sum      = torch.zeros(len(PI_KEYS), device=mask.device)
        n_groups    = len(out['raw'])
        active_groups = 0
        c_offset    = 0

        valids = out.get('valids', [None] * n_groups)
        for raw_g, tgt_g, (loc_g, scale_g), valid_g in zip(out['raw'], out['targets'], out['affines'], valids):
            C_g        = raw_g.shape[1]
            mask_g     = mask[:, c_offset:c_offset + C_g, :]
            mask_g_exp = mask_g.unsqueeze(-1).expand_as(tgt_g)
            if valid_g is not None:
                valid_g = valid_g.to(device=mask.device, dtype=torch.bool)
                mask_g_exp = mask_g_exp & valid_g
            dist  = MoiraiMixtureDistribution(raw_g,
                        loc=loc_g.unsqueeze(-1), scale=scale_g.unsqueeze(-1))
            log_p = dist.log_prob(tgt_g)
            if bool(mask_g_exp.any()):
                active_groups += 1
                nll_sum     = nll_sum - log_p[mask_g_exp].mean()
                balance_sum = balance_sum + _component_balance_loss(dist.pi, mask_g_exp)
                with torch.no_grad():
                    mpi = mask_g_exp.unsqueeze(-1).expand_as(dist.pi)
                    pi_sum += dist.pi[mpi].reshape(-1, len(PI_KEYS)).mean(0)
            c_offset += C_g

        denom        = max(1, active_groups)
        nll          = nll_sum / denom
        balance_loss = balance_sum / denom
        loss         = nll + self.cfg.balance_loss_weight * balance_loss

        # ── Auxiliary dynamics loss with linear warmup ───────────
        kin_raw = out.get('kin_loss', None)
        lag_raw = out.get('lag_loss', None)

        w_kin = self.cfg.kin_weight
        w_lag = self.cfg.lag_weight
        if step < self.cfg.lag_warmup_steps:
            ratio = step / max(1, self.cfg.lag_warmup_steps)
            w_kin = w_kin * ratio
            w_lag = w_lag * ratio

        if kin_raw is not None:
            loss = loss + w_kin * kin_raw
        if lag_raw is not None:
            loss = loss + w_lag * lag_raw

        pi     = pi_sum / denom
        pi_vals = _pi_dict(pi)

        nll_val  = nll.item()
        kin_val  = kin_raw.item() if kin_raw is not None else 0.0
        lag_val  = lag_raw.item() if lag_raw is not None else 0.0
        nll_safe = max(abs(nll_val), 1e-8)
        return {
            'loss':                loss,
            'nll':                 nll_val,
            'balance_loss':        balance_loss.item(),
            'balance_loss_weight': self.cfg.balance_loss_weight,
            'kin_loss':            kin_val,
            'lag_loss':            lag_val,
            'dyn_loss':            lag_val,
            'kin_loss_weight':     w_kin,
            'lag_loss_weight':     w_lag,
            'dyn_loss_weight':     w_lag,
            'kin_contribution':    (w_kin * kin_val) / nll_safe,
            'lag_contribution':    (w_lag * lag_val) / nll_safe,
            **pi_vals,
            'mask_ratio': mask.float().mean().item(),
        }
