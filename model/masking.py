from typing import Tuple

import torch
import torch.nn as nn


class BlockMasking(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.horizon_max      = cfg.mask_ratio         # 최대 horizon 비율
        self.horizon_min      = cfg.horizon_min_ratio  # 최소 horizon 비율
        self.context_mask_ratio = cfg.context_mask_ratio  # 컨텍스트 랜덤 마스킹 비율
        self.mask_token       = nn.Parameter(torch.zeros(1, 1, 1, cfg.d_model))
        nn.init.normal_(self.mask_token, std=0.02)

    def make_mask(self, B: int, C: int, N: int, device) -> Tuple[torch.Tensor, int]:
        # 1) Horizon mask: 마지막 hrz_p 패치 전체 채널 마스킹 (배치마다 랜덤 길이)
        hrz_min = max(1, int(N * self.horizon_min))
        hrz_max = max(hrz_min, int(N * self.horizon_max))
        hrz_p   = torch.randint(hrz_min, hrz_max + 1, (1,)).item()
        hrz_p   = min(hrz_p, N - 1)
        ctx_p   = N - hrz_p

        mask = torch.zeros(B, C, N, dtype=torch.bool, device=device)
        mask[:, :, ctx_p:] = True

        # 2) Context random mask: 컨텍스트 구간에서 채널별 독립 랜덤 패치 마스킹
        if self.context_mask_ratio > 0 and ctx_p > 0:
            ctx_rand = torch.rand(B, C, ctx_p, device=device) < self.context_mask_ratio
            mask[:, :, :ctx_p] |= ctx_rand

        return mask, ctx_p

    def apply(self, tokens, mask):
        masked = tokens.masked_fill(mask.unsqueeze(-1), 0.)
        masked = masked + mask.unsqueeze(-1).float() * self.mask_token
        return masked, mask

    def forward(self, tokens):
        B, C, N, _ = tokens.shape
        mask, _ = self.make_mask(B, C, N, tokens.device)
        return self.apply(tokens, mask)
