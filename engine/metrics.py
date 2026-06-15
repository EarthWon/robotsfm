import math
from typing import Dict, List

import torch

from ..model.distributions import (
    PI_KEYS,
    MoiraiMixtureDistribution,
    _pi_dict,
    _pi_zero_dict,
)


def _empty_prediction_metrics() -> Dict[str, float]:
    return {
        'mae': 0.0,
        'mse': 0.0,
        'rmse': 0.0,
        'mae_median': 0.0,
        'mse_median': 0.0,
        'rmse_median': 0.0,
        'mae_map_mu': 0.0,
        'mse_map_mu': 0.0,
        'rmse_map_mu': 0.0,
    }


def _combine_mask(mask_g_exp: torch.Tensor, valid_g, device) -> torch.Tensor:
    if valid_g is None:
        return mask_g_exp
    return mask_g_exp & valid_g.to(device=device, dtype=torch.bool)


def _masked_prediction_metrics(out: Dict, n_samples: int = 500) -> Dict[str, float]:
    """Train logging metrics on masked, non-padding timepoints.

    Mean prediction is analytic; median prediction is sampled so it matches
    validation/evaluation behavior.
    """
    mask = out['mask']
    valids = out.get('valids', [None] * len(out['raw']))
    all_pred_mean, all_pred_median, all_pred_map_mu, all_tgt = [], [], [], []
    c_offset = 0
    for raw_g, tgt_g, (loc_g, scale_g), valid_g in zip(out['raw'], out['targets'], out['affines'], valids):
        C_g = raw_g.shape[1]
        mask_g_exp = mask[:, c_offset:c_offset + C_g, :].unsqueeze(-1).expand_as(tgt_g)
        mask_g_exp = _combine_mask(mask_g_exp, valid_g, mask.device)
        if not bool(mask_g_exp.any()):
            c_offset += C_g
            continue
        dist = MoiraiMixtureDistribution(
            raw_g, loc=loc_g.unsqueeze(-1), scale=scale_g.unsqueeze(-1))
        pred_mean_g = dist.mean()
        pred_median_g = dist.median(n_samples)
        loc_g_final = dist._loc_final()
        map_idx_g = dist.pi.argmax(dim=-1, keepdim=True)
        pred_map_mu_g = torch.gather(loc_g_final, -1, map_idx_g).squeeze(-1)
        all_pred_mean.append(pred_mean_g[mask_g_exp])
        all_pred_median.append(pred_median_g[mask_g_exp])
        all_pred_map_mu.append(pred_map_mu_g[mask_g_exp])
        all_tgt.append(tgt_g[mask_g_exp])
        c_offset += C_g

    if not all_tgt:
        return _empty_prediction_metrics()

    pred_mean = torch.cat(all_pred_mean)
    pred_median = torch.cat(all_pred_median)
    pred_map_mu = torch.cat(all_pred_map_mu)
    tgt = torch.cat(all_tgt)
    mae = (pred_mean - tgt).abs().mean().item()
    mse = ((pred_mean - tgt) ** 2).mean().item()
    mae_median = (pred_median - tgt).abs().mean().item()
    mse_median = ((pred_median - tgt) ** 2).mean().item()
    mae_map_mu = (pred_map_mu - tgt).abs().mean().item()
    mse_map_mu = ((pred_map_mu - tgt) ** 2).mean().item()
    return {
        'mae': mae,
        'mse': mse,
        'rmse': mse ** 0.5,
        'mae_median': mae_median,
        'mse_median': mse_median,
        'rmse_median': mse_median ** 0.5,
        'mae_map_mu': mae_map_mu,
        'mse_map_mu': mse_map_mu,
        'rmse_map_mu': mse_map_mu ** 0.5,
    }


def compute_metrics(raws, affines, targets, mask, n_samples: int = 500,
                    fast: bool = False, valids=None) -> Dict:
    """
    raws   : List[Tensor[B, C_g, N, ps_g, N_DIST_PARAMS]]
    affines: List[(loc [B,C_g,N], scale [B,C_g,N])]
    targets: List[Tensor[B, C_g, N, ps_g]]
    mask   : [B, C_total, N]
    valids : optional List[Tensor[B, C_g, N, ps_g]], True for real data
    """
    if valids is None:
        valids = [None] * len(raws)

    all_pred_mean, all_pred_median, all_pred_map_mu = [], [], []
    all_tgt, all_lp, all_q05, all_q95 = [], [], [], []
    crps_sum, crps_groups = 0.0, 0
    pi_sum = torch.zeros(len(PI_KEYS), device=mask.device)
    pi_groups = 0
    c_offset = 0
    for raw_g, (loc_g, scale_g), tgt_g, valid_g in zip(raws, affines, targets, valids):
        C_g        = raw_g.shape[1]
        mask_g     = mask[:, c_offset:c_offset + C_g, :]
        mask_g_exp = mask_g.unsqueeze(-1).expand_as(tgt_g)
        mask_g_exp = _combine_mask(mask_g_exp, valid_g, mask.device)
        if not bool(mask_g_exp.any()):
            c_offset += C_g
            continue

        dist    = MoiraiMixtureDistribution(raw_g,
                      loc=loc_g.unsqueeze(-1), scale=scale_g.unsqueeze(-1))
        pred_mean_g = dist.mean()
        loc_g_final = dist._loc_final()
        map_idx_g = dist.pi.argmax(dim=-1, keepdim=True)
        pred_map_mu_g = torch.gather(loc_g_final, -1, map_idx_g).squeeze(-1)
        log_p_g = dist.log_prob(tgt_g)
        all_pred_mean.append(pred_mean_g[mask_g_exp])
        all_pred_map_mu.append(pred_map_mu_g[mask_g_exp])
        all_tgt.append(tgt_g[mask_g_exp])
        all_lp.append(log_p_g[mask_g_exp])
        if not fast:
            samples = dist.sample(n_samples)
            pred_median_g = samples.quantile(0.5, 0)
            q05_g   = samples.quantile(0.05, 0)
            q95_g   = samples.quantile(0.95, 0)
            y  = tgt_g.unsqueeze(0)
            e1 = (samples - y).abs().mean(0)
            pair_count = n_samples // 2
            if pair_count > 0:
                e2 = (samples[:pair_count] - samples[pair_count:2*pair_count]).abs().mean(0)
            else:
                e2 = torch.zeros_like(e1)
            crps_sum += (e1 - 0.5*e2)[mask_g_exp].mean().item()
            crps_groups += 1
            all_pred_median.append(pred_median_g[mask_g_exp])
            all_q05.append(q05_g[mask_g_exp])
            all_q95.append(q95_g[mask_g_exp])
        with torch.no_grad():
            pi_g = dist.pi
            mpi = mask_g_exp.unsqueeze(-1).expand_as(pi_g)
            pi_sum += pi_g[mpi].reshape(-1, len(PI_KEYS)).mean(0)
            pi_groups += 1
        c_offset += C_g

    if not all_tgt:
        return {
            'nll':0., 'mae':0., 'mse':0., 'rmse':0.,
            'mae_median':0., 'mse_median':0., 'rmse_median':0.,
            'mae_map_mu':0., 'mse_map_mu':0., 'rmse_map_mu':0.,
            'crps':0., 'pi90':0., **_pi_zero_dict(),
        }

    pred_mean = torch.cat(all_pred_mean)
    pred_map_mu = torch.cat(all_pred_map_mu)
    tgt  = torch.cat(all_tgt)
    nll  = -torch.cat(all_lp).mean().item()
    mae  = (pred_mean - tgt).abs().mean().item()
    mse  = ((pred_mean - tgt)**2).mean().item()
    if fast:
        mae_median = mse_median = crps = pi90 = float('nan')
    else:
        pred_median = torch.cat(all_pred_median)
        q05  = torch.cat(all_q05);   q95  = torch.cat(all_q95)
        mae_median = (pred_median - tgt).abs().mean().item()
        mse_median = ((pred_median - tgt)**2).mean().item()
        crps = crps_sum / max(1, crps_groups)
        pi90 = ((tgt >= q05) & (tgt <= q95)).float().mean().item()
    mae_map_mu = (pred_map_mu - tgt).abs().mean().item()
    mse_map_mu = ((pred_map_mu - tgt)**2).mean().item()
    pi = pi_sum / max(1, pi_groups)
    return {
        'nll': nll,
        'mae': mae,
        'mse': mse,
        'rmse': mse**0.5,
        'mae_median': mae_median,
        'mse_median': mse_median,
        'rmse_median': mse_median**0.5,
        'mae_map_mu': mae_map_mu,
        'mse_map_mu': mse_map_mu,
        'rmse_map_mu': mse_map_mu**0.5,
        'crps': crps,
        'pi90': pi90,
        **_pi_dict(pi),
    }


def _mean_metric_dict(metrics: List[Dict]) -> Dict:
    if not metrics:
        return {
            'nll':0., 'mae':0., 'mse':0., 'rmse':0.,
            'mae_median':0., 'mse_median':0., 'rmse_median':0.,
            'crps':0., 'pi90':0., **_pi_zero_dict(),
        }
    keys = metrics[0].keys()
    return {k: sum(m[k] for m in metrics) / len(metrics) for k in keys}


def _fmt_metric(v, digits: int = 4) -> str:
    v = float(v)
    if not math.isfinite(v):
        return 'skip'
    return f'{v:.{digits}f}'


def _format_metrics(prefix: str, m: Dict) -> str:
    return (f'{prefix} nll={_fmt_metric(m["nll"])} '
            f'mean[mae={_fmt_metric(m["mae"])} mse={_fmt_metric(m["mse"])} rmse={_fmt_metric(m["rmse"])}] '
            f'median[mae={_fmt_metric(m["mae_median"])} mse={_fmt_metric(m["mse_median"])} '
            f'rmse={_fmt_metric(m["rmse_median"])}] '
            f'map_mu[mae={_fmt_metric(m.get("mae_map_mu", 0.0))} mse={_fmt_metric(m.get("mse_map_mu", 0.0))} '
            f'rmse={_fmt_metric(m.get("rmse_map_mu", 0.0))}] '
            f'crps={_fmt_metric(m["crps"])} pi90={_fmt_metric(m["pi90"], 3)} '
            f'pi=[A:{_fmt_metric(m["pi_a"], 2)} B:{_fmt_metric(m["pi_b"], 2)} C:{_fmt_metric(m["pi_c"], 2)} D:{_fmt_metric(m["pi_d"], 2)}]')
