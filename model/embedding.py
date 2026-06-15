from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..config import Config


class MultiInSizeLinear(nn.Module):
    def __init__(self, patch_sizes: List[int], d_model: int):
        super().__init__()
        # LayerNorm을 projection 안에 포함 → patch_size별로 독립적, 공유 파라미터 없음
        self.projs = nn.ModuleDict({
            str(ps): nn.Sequential(nn.Linear(ps, d_model), nn.LayerNorm(d_model))
            for ps in patch_sizes
        })

    def forward(self, x: torch.Tensor, patch_size: int) -> torch.Tensor:
        return self.projs[str(patch_size)](x)


class RevIN(nn.Module):
    """
    학습 파라미터(gamma, beta) 없는 순수 인스턴스 정규화.
    DDP에서 동일 파라미터가 신호 그룹 수만큼 반복 사용되는 문제 방지.
    스케일/시프트 학습은 이후 Linear projection이 담당.
    """
    def __init__(self, minimum_scale: float = 0.1):
        super().__init__()
        self.minimum_scale = minimum_scale

    def _std_from_var(self, var: torch.Tensor) -> torch.Tensor:
        return (var + self.minimum_scale).sqrt().clamp(1e-5)

    def forward(self, x, mode='norm', keep_mask=None):
        if mode == 'norm':
            if keep_mask is None:
                self._mean = x.mean(-1, keepdim=True) # 채널별 평균
                var = ((x - self._mean) ** 2).mean(-1, keepdim=True)
                self._std = self._std_from_var(var)
            else:
                keep = keep_mask.to(dtype=x.dtype)
                denom = keep.sum(-1, keepdim=True).clamp_min(1.0)
                self._mean = (x * keep).sum(-1, keepdim=True) / denom
                var = ((x - self._mean) ** 2 * keep).sum(-1, keepdim=True) / denom
                self._std = self._std_from_var(var)
            return (x - self._mean) / self._std
        return x * self._std + self._mean

    @property
    def stats(self) -> Tuple: return self._mean, self._std


class EmbeddingPipeline(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.in_proj = MultiInSizeLinear(cfg.patch_sizes, cfg.d_model)
        self.revin   = RevIN(cfg.revin_minimum_scale)

    def forward(self, batch_groups: List[Dict], stats_mask: Optional[torch.Tensor] = None):
        all_stats, all_targets = [], []
        normed, ps_list, c_list = [], [], []

        # Step 1: RevIN은 그룹별 독립 적용 (파라미터 없으므로 N번 호출 무관)
        c_offset = 0
        for sg in batch_groups:
            ps = sg['patch_size']
            x  = sg['patches'].float()
            B, C, N, _ = x.shape
            keep_mask = sg.get('valid', None)
            if keep_mask is not None:
                keep_mask = keep_mask.to(device=x.device, dtype=torch.bool)
            if stats_mask is not None:
                stats_keep = stats_mask[:, c_offset:c_offset+C].unsqueeze(-1).expand(B, C, N, ps)
                keep_mask = stats_keep if keep_mask is None else keep_mask & stats_keep
            valid_values = sg.get('valid', None)
            if valid_values is not None:
                valid_values = valid_values.to(device=x.device, dtype=torch.bool)
                x = x.masked_fill(~valid_values, 0.0)
            if keep_mask is not None:
                keep_mask = keep_mask.reshape(B, C, N * ps)
            x_norm = self.revin(x.flatten(2), 'norm', keep_mask=keep_mask).reshape(B, C, N, ps)
            if valid_values is not None:
                x_norm = x_norm.masked_fill(~valid_values, 0.0)
            all_stats.append(self.revin.stats)
            all_targets.append(x)          # [B, C, N, ps] — 전체 timepoint
            normed.append(x_norm)
            ps_list.append(ps)
            c_list.append(C)
            c_offset += C

        # Step 2: patch_size별로 묶어 in_proj를 딱 한 번씩만 호출 (DDP 필수)
        ps_to_idx = defaultdict(list)
        for i, ps in enumerate(ps_list):
            ps_to_idx[ps].append(i)

        emb_dict: Dict[int, torch.Tensor] = {}
        for ps, indices in ps_to_idx.items():
            combined  = torch.cat([normed[i] for i in indices], dim=1)  # [B, sum_C, N, ps]
            projected = self.in_proj(combined, ps)                        # 해당 ps 모듈 1회만 호출
            parts     = torch.split(projected, [c_list[i] for i in indices], dim=1)
            for j, idx in enumerate(indices):
                emb_dict[idx] = parts[j]

        all_tokens = [emb_dict[i] for i in range(len(batch_groups))]
        return (torch.cat(all_tokens, dim=1), all_stats, all_targets)  # targets: List[B,C_g,N,ps_g]
