from typing import Dict, List

import torch
import torch.nn as nn


class OutputHead(nn.Module):
    """
    patch_size별 독립 output projection.
    각 patch 토큰 → [ps × N_DIST_PARAMS] → reshape [ps, N_DIST_PARAMS]
    → 패치 내 모든 timepoint에 대한 분포 예측 (Moirai 방식)
    """
    def __init__(self, patch_sizes: List[int], d_model: int, n_params: int):
        super().__init__()
        self.n_params = n_params
        self.projs = nn.ModuleDict({
            str(ps): nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, ps * n_params),
            )
            for ps in patch_sizes
        })

    def forward(self, encoded: torch.Tensor, batch_groups: List[Dict]) -> List[torch.Tensor]:
        """
        encoded     : [B, C_total, N, d_model]
        batch_groups: patch_size / C_g 정보 추출용
        Returns     : list of [B, C_g, N, ps_g, n_params] per group
        """
        raws = []
        c_offset = 0
        for sg in batch_groups:
            ps  = sg['patch_size']
            C_g = sg['patches'].shape[1]
            enc_g = encoded[:, c_offset:c_offset + C_g]          # [B, C_g, N, d_model]
            B, _, N, _ = enc_g.shape
            out_g = self.projs[str(ps)](enc_g)                    # [B, C_g, N, ps*n_params]
            raws.append(out_g.reshape(B, C_g, N, ps, self.n_params))
            c_offset += C_g
        return raws
