import math
from typing import Dict, List

import numpy as np
import torch

from ..config import Config
from ..data.patching import MultiPatchPatcher, collate_fn
from ..data.variates import Variate
from ..model.distributions import PI_KEYS, MoiraiMixtureDistribution
from ..model.tsfm import RobotTSFM


@torch.no_grad()
def predict(
    model:      'RobotTSFM',
    patcher:    MultiPatchPatcher,
    context:    'np.ndarray | List[Variate]',
    horizon_tp: int,
    device,
    cfg:        Config,
    hz:         'int | List[int]' = None,
    channel_names: List[str] = None,
) -> Dict:
    """
    임의 길이의 context 시계열을 받아 horizon_tp timepoint 만큼 예측한다.

    Parameters
    ----------
    context : np.ndarray [C, T]  또는  List[Variate]
        - np.ndarray [C, T] : hz 파라미터를 반드시 함께 지정
        - List[Variate]     : hz가 이미 내장된 Variate 리스트
    horizon_tp : int
        예측할 timepoint 수 (첫 번째 채널의 Hz 기준).
    hz : int, optional
        context가 np.ndarray일 때 필수. 전 채널에 동일 Hz 적용.
    channel_names : List[str], optional
        context가 np.ndarray일 때 채널 이름. 없으면 ch0, ch1, ... 자동 부여.

    Returns
    -------
    dict:
        mean      [C, hrz_p]  예측 평균선 (원본 스케일)
        median    [C, hrz_p]  예측 중앙값 (sampling 기반 50% 분위수)
        q05       [C, hrz_p]  예측 5%  분위수
        q95       [C, hrz_p]  예측 95% 분위수
        ctx_vals  [C, ctx_p]  context 패치 평균 (원본 스케일, 시각화용)
        ch_names  List[str]
        ctx_p     int
        hrz_p     int
        patch_sec float       패치 하나당 초
        ref_hz    int

    Examples
    --------
    # 전 채널 동일 Hz
    data = np.random.randn(6, 16000)  # [C, T]
    result = predict(model, patcher, data, horizon_tp=640, device=device, cfg=cfg, hz=1000)

    # 채널별 개별 Hz
    result = predict(model, patcher, data, horizon_tp=640, device=device, cfg=cfg,
                     hz=[1000, 1000, 500, 500, 1000, 1000],
                     channel_names=['Fx','Fy','Vx','Vy','q1','q2'])

    # Variate 리스트 (기존 방식)
    result = predict(model, patcher, variates, horizon_tp=640, device=device, cfg=cfg)
    """
    # numpy array → List[Variate] 변환
    if isinstance(context, np.ndarray):
        if hz is None:
            raise ValueError('context가 np.ndarray일 때 hz를 반드시 지정해야 합니다.')
        if context.ndim == 1:
            context = context[None]  # [T] → [1, T]
        C = context.shape[0]
        names = channel_names if channel_names else [f'ch{i}' for i in range(C)]
        hz_list = hz if isinstance(hz, list) else [hz] * C
        if len(hz_list) != C:
            raise ValueError(f'hz 길이({len(hz_list)})가 채널 수({C})와 다릅니다.')
        context_variates = [
            Variate(context[i].astype(np.float32), names[i], hz=hz_list[i])
            for i in range(C)
        ]
    else:
        context_variates = context

    model.eval()
    ref_hz = context_variates[0].effective_hz
    ps_ref = patcher._get_patch_size(ref_hz)

    ctx_tp = int(context_variates[0].duration * ref_hz)
    ctx_p  = min(max(1, ctx_tp // ps_ref), cfg.n_patches_max)
    hrz_p  = max(1, math.ceil(horizon_tp / ps_ref))

    # context만 임베딩 — horizon 데이터가 없으므로 RevIN stats는 자동으로 context만 반영
    batch     = collate_fn([context_variates], patcher, ctx_p)
    batch_gpu = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                  for k, v in sg.items()} for sg in batch]

    tokens_ctx, stats, targets_ctx = model.embedding(batch_gpu)  # [1, C, ctx_p, D]
    B, C, _, D = tokens_ctx.shape
    ctx_valids = [sg.get('valid', torch.ones_like(sg['patches'], dtype=torch.bool))
                  for sg in batch_gpu]
    ctx_valid_patch = torch.cat([v.any(dim=-1) for v in ctx_valids], dim=1)

    # horizon 위치를 mask_token으로 채움 (학습과 동일한 방식)
    mask_tok    = model.masking.mask_token.expand(B, C, hrz_p, D)
    tokens_full = torch.cat([tokens_ctx, mask_tok], dim=2)        # [1, C, ctx_p+hrz_p, D]
    horizon_valid = torch.ones(B, C, hrz_p, dtype=torch.bool, device=tokens_ctx.device)
    valid_full = torch.cat([ctx_valid_patch, horizon_valid], dim=2)
    tokens_full = tokens_full.masked_fill(~valid_full.unsqueeze(-1), 0.0)

    encoded = model.encoder(tokens_full, horizon_start=ctx_p, valid_patch=valid_full)
    N_total = ctx_p + hrz_p
    raws    = model.out_proj(encoded, batch_gpu)                   # List[1, C_g, N_total, ps_g, 15]
    affines = model._build_affine_per_group(stats, N_total)

    # 채널별 full timepoint resolution 결과 수집
    mean_list, median_list, map_mu_list, map_component_list = [], [], [], []
    q05_list, q95_list, ctx_list = [], [], []
    c_offset = 0
    for raw_g, (loc_g, scale_g), tgt_g in zip(raws, affines, targets_ctx):
        C_g  = raw_g.shape[1]
        dist = MoiraiMixtureDistribution(raw_g,
                   loc=loc_g.unsqueeze(-1), scale=scale_g.unsqueeze(-1))
        # horizon: [1, C_g, hrz_p, ps_g] → [C_g, hrz_p*ps_g]
        mean_g = dist.mean()[0, :, ctx_p:, :].reshape(C_g, -1).cpu().numpy()
        median_g = dist.quantile(0.5)[0, :, ctx_p:, :].reshape(C_g, -1).cpu().numpy()
        loc_hrz = dist._loc_final()[0, :, ctx_p:, :, :]
        pi_hrz = dist.pi[0, :, ctx_p:, :, :]
        map_idx = pi_hrz.argmax(dim=-1, keepdim=True)
        map_mu_g = torch.gather(loc_hrz, -1, map_idx).squeeze(-1).reshape(C_g, -1).cpu().numpy()
        map_component_g = map_idx.squeeze(-1).reshape(C_g, -1).cpu().numpy()
        q05_g = dist.quantile(0.05)[0, :, ctx_p:, :].reshape(C_g, -1).cpu().numpy()
        q95_g = dist.quantile(0.95)[0, :, ctx_p:, :].reshape(C_g, -1).cpu().numpy()
        # context: [1, C_g, ctx_p, ps_g] → [C_g, ctx_p*ps_g] — 실제 timepoint 값
        ctx_g = tgt_g[0].reshape(C_g, -1).cpu().numpy()
        for c in range(C_g):
            mean_list.append(mean_g[c])
            median_list.append(median_g[c])
            map_mu_list.append(map_mu_g[c])
            map_component_list.append(map_component_g[c])
            q05_list.append(q05_g[c])
            q95_list.append(q95_g[c])
            ctx_list.append(ctx_g[c])
        c_offset += C_g

    return {
        'mean':     mean_list,    # List[np.ndarray]  각 채널 mean curve, len = hrz_p * ps_c
        'median':   median_list,  # List[np.ndarray]  각 채널 median curve, len = hrz_p * ps_c
        'map_mu':   map_mu_list,  # pointwise highest-pi component location
        'map_component': map_component_list,
        'component_names': list(PI_KEYS),
        'q05':      q05_list,
        'q95':      q95_list,
        'ctx_vals': ctx_list,    # List[np.ndarray]  각 채널, len = ctx_p * ps_c (실제 timepoint)
        'ch_names': [v.channel for v in context_variates],
        'ctx_p':    ctx_p,
        'hrz_p':    hrz_p,
        'patch_sec': ps_ref / ref_hz,
        'ref_hz':   ref_hz,
    }
