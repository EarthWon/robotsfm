import random
from typing import Dict, Optional

import numpy as np
import torch

from ..config import Config
from .variates import Variate


class MultiPatchPatcher:
    """Variate 단위로 hz에 따라 patch_size 결정 후 패치 추출."""
    def __init__(self, cfg: Config):
        self.hz_patch_ranges = cfg.hz_patch_ranges

    def patch(self, variate: Variate, n_patches: int) -> Dict:
        hz         = variate.effective_hz
        data       = variate.data.copy()
        T          = len(data)
        patch_size = self._get_patch_size(hz)
        # padding mask
        valid      = (
            variate.valid_mask.copy().astype(bool, copy=False)
            if variate.valid_mask is not None
            else np.ones(T, dtype=bool)
        )
        if len(valid) != T:
            raise ValueError(f'valid_mask length ({len(valid)}) != data length ({T}) for {variate.channel}')

        # T < patch_size 이면 edge padding, padding 위치는 valid=False
        if T < patch_size:
            pad = patch_size - T
            if T == 0:
                data = np.zeros(patch_size, dtype=np.float32)
            else:
                data = np.pad(data, (0, pad), mode='edge')
            valid = np.pad(valid, (0, pad), mode='constant', constant_values=False)
            T = patch_size

        if n_patches <= 1:
            stride = patch_size
            patches = data[:patch_size][None]
            valid_patches = valid[:patch_size][None]
            return {
                'patches': patches.astype(np.float32),
                'valid': valid_patches.astype(np.bool_),
                'hz': hz,
                'patch_size': patch_size,
                'stride': stride,
                'dt': float(stride) / float(hz),
            }

        stride = max(1, (T - patch_size) // (n_patches - 1))
        starts = [min(i * stride, T - patch_size) for i in range(n_patches)]
        patches = np.stack([data[s:s + patch_size] for s in starts], 0).astype(np.float32)
        valid_patches = np.stack([valid[s:s + patch_size] for s in starts], 0).astype(np.bool_)
        return {
            'patches': patches,
            'valid': valid_patches,
            'hz': hz,
            'patch_size': patch_size,
            'stride': stride,
            'dt': float(stride) / float(hz),
        }

    def _get_patch_size(self, hz: int) -> int:
        for lo, hi, ps in self.hz_patch_ranges:
            if hi is None:
                if hz >= lo: return ps
            elif lo <= hz <= hi:
                return ps
        
        raise ValueError(f'No patch size configured for hz={hz}')


def _choose_common_n_patches(windows, patcher: MultiPatchPatcher,
                             n_patches: Optional[int],
                             random_n_patches: bool,
                             n_patches_max: Optional[int]) -> int:
    if n_patches is not None:
        return int(n_patches)

    n_max = max(2, max(
        len(v.data) // patcher._get_patch_size(v.effective_hz)
        for v in windows[0]
    ))
    if n_patches_max is not None:
        n_max = min(n_max, max(2, int(n_patches_max)))
    return random.randint(2, n_max) if random_n_patches else n_max


def collate_fn(batch, patcher: MultiPatchPatcher, n_patches: Optional[int] = None,
               random_n_patches: bool = False,
               n_patches_max: Optional[int] = None):
    """
    각 Variate를 독립적으로 패치 추출 → [B, 1, N, patch_size].
    EmbeddingPipeline에서 채널 dim으로 concat → [B, C_total, N, D].

    n_patches=None, random_n_patches=False: 채널별 T//patch_size 후보 중 최대값을 공통 N으로 사용.
    n_patches=None, random_n_patches=True : [2, 공통 N 최대값] 중 한 번 랜덤 샘플.
    n_patches_max                         : n_patches=None일 때 공통 N 최대값 cap.
    n_patches=int                         : 해당 값 그대로 사용 (훈련 루프에서 미리 결정된 값).
    """
    has_label = isinstance(batch[0], tuple)
    windows   = [b[0] for b in batch] if has_label else batch
    labels    = torch.tensor([float(b[1]) for b in batch]) if has_label else None

    ch_names_0 = [v.channel for v in windows[0]]
    assert all([v.channel for v in w] == ch_names_0 for w in windows[1:]), \
        "배치 내 채널 불일치 — EpisodeBatchSampler 사용 여부 확인"

    n_variates = len(windows[0]) # channel 수
    common_n_patches = _choose_common_n_patches(
        windows, patcher, n_patches, random_n_patches, n_patches_max)
    result = []
    for v_idx in range(n_variates):
        pp = [patcher.patch(w[v_idx], common_n_patches) for w in windows]
        patches = np.stack([p['patches'] for p in pp])
        valid = np.stack([p['valid'] for p in pp])
        dt = torch.tensor([p['dt'] for p in pp], dtype=torch.float32).view(-1, 1, 1, 1)
        stride = torch.tensor([p['stride'] for p in pp], dtype=torch.float32).view(-1, 1, 1, 1)
        result.append({
            'patches':    torch.from_numpy(patches[:, None]),  # [B, 1, N, patch_size]
            'valid':      torch.from_numpy(valid[:, None]),    # [B, 1, N, patch_size]
            'hz':         pp[0]['hz'],
            'patch_size': pp[0]['patch_size'],
            'stride':     stride,
            'dt':         dt,
        })
    return (result, labels) if has_label else result
