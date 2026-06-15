from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..data.patching import MultiPatchPatcher, collate_fn
from ..data.registry import register_datasets
from ..data.samplers import EpisodeBatchSampler
from ..model.distributions import PI_KEYS, MoiraiMixtureDistribution, _pi_zero_dict
from ..model.tsfm import RobotTSFM
from .metrics import compute_metrics
from .predict import predict


@torch.no_grad()
def evaluate(model, loader, device, has_label=False, horizon_ratio=0.3,
             n_samples: int = 500, n_eval_runs: int = 1,
             fast_metrics: bool = False):
    """
    horizon_ratio : float 또는 iterable — horizon 비율(들).
    n_eval_runs   : loader를 몇 번 반복할지. random_n_patches=True인 loader와
                    함께 쓰면 서로 다른 n_patches로 평균을 내어 훈련 분포를 대표.
    """
    model.eval()
    if isinstance(horizon_ratio, (list, tuple)):
        horizon_ratios = tuple(float(r) for r in horizon_ratio)
    else:
        horizon_ratios = (float(horizon_ratio),)

    agg, n = {
        'nll':0., 'mae':0., 'mse':0., 'rmse':0.,
        'mae_median':0., 'mse_median':0., 'rmse_median':0.,
        'mae_map_mu':0., 'mse_map_mu':0., 'rmse_map_mu':0.,
        'crps':0., 'pi90':0., **_pi_zero_dict(),
    }, 0
    for _ in range(n_eval_runs):
        for item in loader:
            batch     = item[0] if has_label else item
            batch_gpu = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                          for k, v in sg.items()} for sg in batch]

            B = batch_gpu[0]['patches'].shape[0]
            N = batch_gpu[0]['patches'].shape[2]
            C = sum(sg['patches'].shape[1] for sg in batch_gpu)

            for ratio in horizon_ratios:
                hrz_p = max(1, int(N * ratio))

                mask = torch.zeros(B, C, N, dtype=torch.bool, device=device)
                mask[:, :, N - hrz_p:] = True

                valids = [sg.get('valid', torch.ones_like(sg['patches'], dtype=torch.bool))
                          for sg in batch_gpu]
                valid_patch = torch.cat([v.any(dim=-1) for v in valids], dim=1)

                tokens, stats, targets = model.embedding(batch_gpu, stats_mask=~mask)
                tokens_m, _ = model.masking.apply(tokens, mask)
                tokens_m = tokens_m.masked_fill(~valid_patch.unsqueeze(-1), 0.0)

                encoded = model.encoder(tokens_m, horizon_start=N - hrz_p, valid_patch=valid_patch)
                raws    = model.out_proj(encoded, batch_gpu)
                affines = model._build_affine_per_group(stats, N)

                m = compute_metrics(raws, affines, targets, mask,
                                    n_samples=n_samples, fast=fast_metrics,
                                    valids=valids)
                for k in agg: agg[k] += m[k]
                n += 1
    return {k: v/max(1,n) for k,v in agg.items()}


def run_evaluation(cfg: Config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt   = torch.load(cfg.checkpoint_path, map_location=device)
    model  = RobotTSFM(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    print(f"Loaded: step={ckpt['step']}, best_val_nll={ckpt['best']:.4f}")

    patcher = MultiPatchPatcher(cfg)
    splits  = register_datasets(cfg)
    results = {}

    print(f"\n{'─'*50}\nTest-ID\n{'─'*50}")
    results['test_id'] = {}
    for name, ds in splits['test_id'].items():
        sampler = EpisodeBatchSampler(ds, cfg.batch_size, shuffle=False)
        loader  = DataLoader(ds, batch_sampler=sampler,
                              collate_fn=lambda b, p=patcher: collate_fn(b, p, random_n_patches=True),
                              num_workers=2)
        results['test_id'][name] = evaluate(
            model, loader, device, horizon_ratio=cfg.eval_horizon_ratios,
            n_samples=cfg.n_distribution_samples, n_eval_runs=cfg.val_eval_runs)
        _print_metrics(f'Test-ID [{name}]', results['test_id'][name])

    print(f"\n{'─'*50}\nTest-OOD\n{'─'*50}")
    results['test_ood'] = {}
    for name, info in splits['test_ood'].items():
        ood_patcher = info['patcher']
        ood_sampler = EpisodeBatchSampler(info['dataset'], cfg.batch_size, shuffle=False)
        ood_loader  = DataLoader(info['dataset'], batch_sampler=ood_sampler,
                                  collate_fn=lambda b, p=ood_patcher: collate_fn(b, p, random_n_patches=True),
                                  num_workers=2)
        ood_model = RobotTSFM(info['cfg']).to(device)
        own    = ood_model.state_dict()
        shared = {k: v for k, v in ckpt['model'].items()
                  if k in own and v.shape == own[k].shape}
        own.update(shared); ood_model.load_state_dict(own)
        print(f"  [{name}] {len(shared)}/{len(own)} weights shared")
        results['test_ood'][name] = evaluate(
            ood_model, ood_loader, device, has_label=info['has_label'],
            horizon_ratio=info['cfg'].eval_horizon_ratios,
            n_samples=info['cfg'].n_distribution_samples,
            n_eval_runs=info['cfg'].val_eval_runs)
        _print_metrics(f'Test-OOD [{name}]', results['test_ood'][name])

    return results


def _print_metrics(name: str, m: Dict):
    print(f"  {name}: NLL={m['nll']:.4f} "
          f"mean(MAE={m['mae']:.4f} MSE={m['mse']:.4f} RMSE={m['rmse']:.4f}) "
          f"median(MAE={m['mae_median']:.4f} MSE={m['mse_median']:.4f} RMSE={m['rmse_median']:.4f}) "
          f"CRPS={m['crps']:.4f} PI90={m['pi90']:.3f}")


@torch.no_grad()
def evaluate_episode(
    model, patcher, ctx_sliced, gt_sliced, horizon_tp, device, cfg,
    n_samples: int = 500,
):
    """
    단일 에피소드에 대한 전체 지표 계산 + predict() 결과 반환.

    Parameters
    ----------
    ctx_sliced  : List[Variate] — context
    gt_sliced   : List[Variate] — ground truth horizon (None이면 지표 계산 생략)
    horizon_tp  : 예측 timepoint 수 (ref_hz 기준)
    n_samples   : CRPS 계산용 샘플 수

    Returns
    -------
    result  : predict()와 동일한 dict
    metrics : pd.DataFrame (채널별 + 전체 평균) or None
    """
    import pandas as pd

    result = predict(model, patcher, ctx_sliced, horizon_tp, device, cfg)
    if gt_sliced is None:
        return result, None

    ctx_p = result['ctx_p']
    hrz_p = result['hrz_p']

    # context 재임베딩 → horizon distribution 획득
    batch_ctx = collate_fn([ctx_sliced], patcher, ctx_p)
    batch_gpu = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                  for k, v in sg.items()} for sg in batch_ctx]
    tokens_ctx, stats, _ = model.embedding(batch_gpu)
    B, C, _, D = tokens_ctx.shape
    ctx_valids = [sg.get('valid', torch.ones_like(sg['patches'], dtype=torch.bool))
                  for sg in batch_gpu]
    ctx_valid_patch = torch.cat([v.any(dim=-1) for v in ctx_valids], dim=1)

    # GT 임베딩 → 타깃 추출
    batch_gt    = collate_fn([gt_sliced], patcher, hrz_p)
    batch_gt_gpu = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in sg.items()} for sg in batch_gt]
    _, _, gt_targets = model.embedding(batch_gt_gpu)   # List[1, C_g, hrz_p, ps_g]
    gt_valids = [sg.get('valid', torch.ones_like(sg['patches'], dtype=torch.bool))
                 for sg in batch_gt_gpu]
    gt_valid_patch = torch.cat([v.any(dim=-1) for v in gt_valids], dim=1)

    mask_tok    = model.masking.mask_token.expand(B, C, hrz_p, D)
    tokens_full = torch.cat([tokens_ctx, mask_tok], dim=2)
    valid_full  = torch.cat([ctx_valid_patch, gt_valid_patch], dim=2)
    tokens_full = tokens_full.masked_fill(~valid_full.unsqueeze(-1), 0.0)
    encoded     = model.encoder(tokens_full, horizon_start=ctx_p, valid_patch=valid_full)
    N_total     = ctx_p + hrz_p
    raws        = model.out_proj(encoded, batch_gpu)
    affines     = model._build_affine_per_group(stats, N_total)

    rows = []
    c_offset = 0
    for raw_g, (loc_g, scale_g), gt_tgt_g, gt_valid_g in zip(raws, affines, gt_targets, gt_valids):
        C_g  = raw_g.shape[1]
        # horizon portion
        raw_hrz   = raw_g[:, :, ctx_p:, :, :]
        loc_hrz   = loc_g[:, :, ctx_p:].unsqueeze(-1)
        scale_hrz = scale_g[:, :, ctx_p:].unsqueeze(-1)
        dist    = MoiraiMixtureDistribution(raw_hrz, loc=loc_hrz, scale=scale_hrz)
        pred_mean_g = dist.mean()[0]                  # [C_g, hrz_p, ps_g]
        loc_hrz_final = dist._loc_final()[0]
        map_idx_hrz = dist.pi[0].argmax(dim=-1, keepdim=True)
        pred_map_mu_g = torch.gather(loc_hrz_final, -1, map_idx_hrz).squeeze(-1)
        log_p_g = dist.log_prob(gt_tgt_g[0])             # [C_g, hrz_p, ps_g]
        samples = dist.sample(n_samples).squeeze(1)      # [n, C_g, hrz_p, ps_g]
        pred_median_g = samples.quantile(0.5, 0)         # [C_g, hrz_p, ps_g]
        pi_g = dist.pi[0]                                # [C_g, hrz_p, ps_g, K]

        for c in range(C_g):
            idx     = c_offset + c
            pred_mean_tp = pred_mean_g[c].reshape(-1).cpu().numpy()
            pred_median_tp = pred_median_g[c].reshape(-1).cpu().numpy()
            pred_map_mu_tp = pred_map_mu_g[c].reshape(-1).cpu().numpy()
            gt_tp   = gt_tgt_g[0, c].reshape(-1).cpu().numpy()
            valid_tp = gt_valid_g[0, c].reshape(-1).cpu().numpy().astype(bool)
            q05_tp  = result['q05'][idx]
            q95_tp  = result['q95'][idx]
            n = min(len(pred_mean_tp), len(pred_median_tp), len(pred_map_mu_tp), len(gt_tp), len(valid_tp))
            valid_tp = valid_tp[:n]
            if not valid_tp.any():
                continue

            pred_mean_sel = pred_mean_tp[:n][valid_tp]
            pred_median_sel = pred_median_tp[:n][valid_tp]
            pred_map_mu_sel = pred_map_mu_tp[:n][valid_tp]
            gt_sel = gt_tp[:n][valid_tp]
            q05_sel = q05_tp[:n][valid_tp]
            q95_sel = q95_tp[:n][valid_tp]

            mae   = float(np.abs(pred_mean_sel - gt_sel).mean())
            mse   = float(((pred_mean_sel - gt_sel) ** 2).mean())
            rmse  = mse ** 0.5
            mae_median = float(np.abs(pred_median_sel - gt_sel).mean())
            mse_median = float(((pred_median_sel - gt_sel) ** 2).mean())
            rmse_median = mse_median ** 0.5
            mae_map_mu = float(np.abs(pred_map_mu_sel - gt_sel).mean())
            mse_map_mu = float(((pred_map_mu_sel - gt_sel) ** 2).mean())
            rmse_map_mu = mse_map_mu ** 0.5
            log_p_sel = log_p_g[c].reshape(-1)[:n][torch.from_numpy(valid_tp).to(log_p_g.device)]
            nll   = float(-log_p_sel.mean().item())
            pi90  = float(((gt_sel >= q05_sel) & (gt_sel <= q95_sel)).mean())


            pi_c = pi_g[c].reshape(-1, len(PI_KEYS))[:n][torch.from_numpy(valid_tp).to(pi_g.device)].mean(0).cpu().numpy()

            # CRPS = E[|X-y|] - 0.5*E[|X-X'|]
            s_c = samples[:, c].reshape(n_samples, -1).cpu().numpy()[:, :n][:, valid_tp]
            e1  = np.abs(s_c - gt_sel[None]).mean()
            pair_count = n_samples // 2
            e2 = np.abs(s_c[:pair_count] - s_c[pair_count:2*pair_count]).mean() if pair_count > 0 else 0.0
            crps = float(e1 - 0.5 * e2)

            rows.append({
                'Channel': result['ch_names'][idx],
                'NLL':  round(nll,  4),
                'CRPS': round(crps, 4),
                'MAE_mean':  round(mae,  4),
                'RMSE_mean': round(rmse, 4),
                'MSE_mean':  round(mse,  6),
                'MAE_median':  round(mae_median,  4),
                'RMSE_median': round(rmse_median, 4),
                'MSE_median':  round(mse_median,  6),
                'MAE_map_mu':  round(mae_map_mu,  4),
                'RMSE_map_mu': round(rmse_map_mu, 4),
                'MSE_map_mu':  round(mse_map_mu,  6),
                'PI90': round(pi90, 3),
                'Pi_A': round(float(pi_c[0]), 4),
                'Pi_B': round(float(pi_c[1]), 4),
                'Pi_C': round(float(pi_c[2]), 4),
                'Pi_D': round(float(pi_c[3]), 4),
                'Pi_Total': round(float(pi_c.sum()), 4),
            })
        c_offset += C_g

    df = pd.DataFrame(rows).set_index('Channel')
    mean_row = df.mean().round(4).rename('── MEAN ──')
    df = pd.concat([mean_row.to_frame().T, df])
    df.index.name = 'Channel'
    return result, df
