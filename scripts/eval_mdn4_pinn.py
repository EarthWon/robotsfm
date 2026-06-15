"""
RobotSFM-PINN — Reassemble + Delta 전체 평가 스크립트

실행:
    CUDA_VISIBLE_DEVICES=1 python -m industrial_foundation_model.robotsfm_pinn.scripts.eval_mdn4_pinn

평가 대상:
    1. Reassemble  — test split, sliding window
    2. Delta       — success episode, sliding window (zero-shot)
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from industrial_foundation_model.robotsfm_pinn.data.episode_loaders import (
    load_delta_episodes,
    load_reassemble_episode,
)
from industrial_foundation_model.robotsfm_pinn.data.patching import MultiPatchPatcher
from industrial_foundation_model.robotsfm_pinn.data.registry import _make_delta_cfg
from industrial_foundation_model.robotsfm_pinn.engine.evaluate import evaluate_episode
from industrial_foundation_model.robotsfm_pinn.experiments.mdn4_pinn import cfg as base_cfg
from industrial_foundation_model.robotsfm_pinn.model.tsfm import RobotTSFM

# ── 설정 ─────────────────────────────────────────────────────────────────────

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

REASSEMBLE_ROOT    = base_cfg.reassemble_root
DELTA_CSV          = base_cfg.delta_csv
CHECKPOINT_PATH    = base_cfg.checkpoint_path

REASSEMBLE_REF_HZ  = 1000
REASSEMBLE_CONTEXT_TP = 512
REASSEMBLE_HORIZON_TP = 64
REASSEMBLE_STRIDE_TP  = REASSEMBLE_HORIZON_TP
REASSEMBLE_MAX_EVAL_TP = 10000
N_EVAL_EPISODES    = base_cfg.n_eval_episodes   # test split 마지막 N개

DELTA_CONTEXT_TP   = 512
DELTA_HORIZON_TP   = 64
DELTA_STRIDE_TP    = DELTA_HORIZON_TP
DELTA_SUCCESS_ONLY = True
DELTA_MAX_EPISODES = None

N_SAMPLES = 200

REASSEMBLE_HZ_BY_CHANNEL = {
    **{ch: 1000 for ch in [
        'q1','q2','q3','q4','q5','q6','q7',
        'dq1','dq2','dq3','dq4','dq5','dq6','dq7',
        'tau1','tau2','tau3','tau4','tau5','tau6','tau7',
        'ft_fx','ft_fy','ft_fz','ft_tx','ft_ty','ft_tz',
        'grip_l','grip_r','grip_eff_l','grip_eff_r','grip_vel_l','grip_vel_r',
    ]},
    **{ch: 500 for ch in [
        'ee_x','ee_y','ee_z','ee_qx','ee_qy','ee_qz','ee_qw',
        'v_x','v_y','v_z','w_x','w_y','w_z',
        'cbf_x','cbf_y','cbf_z','cbt_x','cbt_y','cbt_z',
    ]},
}


# ── 모델 로드 ─────────────────────────────────────────────────────────────────

def load_model(cfg, checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    ckpt  = torch.load(checkpoint_path, map_location=DEVICE)
    model = RobotTSFM(cfg).to(DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f'Loaded: step={ckpt["step"]}, best_val_nll={ckpt["best"]:.4f}')
    return model


# ── 유틸 ──────────────────────────────────────────────────────────────────────

def _summarize(raw_df, group_col, summary_name):
    metric_cols = [c for c in raw_df.columns
                   if c not in ('Episode', 'Window', 'StartTP', 'Channel', 'Label')]
    if raw_df.empty or not metric_cols:
        return pd.DataFrame(), pd.DataFrame()
    cols = [group_col] if isinstance(group_col, str) else list(group_col)
    grouped = raw_df.groupby(cols)[metric_cols].mean().round(4)
    mean_row = raw_df[metric_cols].mean().round(4).rename(summary_name)
    grouped  = pd.concat([mean_row.to_frame().T, grouped])
    summary  = mean_row.to_frame().T
    summary.index = [summary_name]
    return grouped, summary


def _slice(variates, start_tp, ctx_tp, hrz_tp, ref_hz):
    ctx_s = start_tp / ref_hz
    ctx_e = (start_tp + ctx_tp) / ref_hz
    gt_s  = ctx_e
    gt_e  = (start_tp + ctx_tp + hrz_tp) / ref_hz
    return ([v.slice_by_time(ctx_s, ctx_e) for v in variates],
            [v.slice_by_time(gt_s,  gt_e)  for v in variates])


def _apply_hz(variates, hz_map):
    selected = [v for v in variates if v.channel in hz_map]
    for v in selected:
        v.hz = hz_map[v.channel]
    return selected


# ── Sliding 평가 ──────────────────────────────────────────────────────────────

def eval_episode_sliding(model, patcher, cfg, variates,
                         ctx_tp, hrz_tp, stride_tp,
                         ref_hz, episode_name, max_eval_tp=None):
    dur_tp = int(min(v.duration for v in variates) * ref_hz)
    if max_eval_tp:
        dur_tp = min(dur_tp, max_eval_tp)
    max_start = dur_tp - ctx_tp - hrz_tp
    if max_start < 0:
        print(f'  [skip] {episode_name}: dur={dur_tp} < window={ctx_tp+hrz_tp}')
        return pd.DataFrame()

    model_ref_hz = variates[0].effective_hz
    model_hrz_tp = max(1, int(round(hrz_tp * model_ref_hz / ref_hz)))

    rows = []
    starts = range(0, max_start + 1, stride_tp)
    for wi, start_tp in enumerate(starts):
        ctx_sliced, gt_sliced = _slice(variates, start_tp, ctx_tp, hrz_tp, ref_hz)
        try:
            _, metrics_df = evaluate_episode(
                model, patcher, ctx_sliced, gt_sliced,
                model_hrz_tp, DEVICE, cfg, n_samples=N_SAMPLES,
            )
        except Exception as e:
            print(f'  [skip] {episode_name} w{wi}: {e}')
            continue
        if metrics_df is None:
            continue
        df = metrics_df.drop(index='── MEAN ──', errors='ignore').reset_index()
        df.insert(0, 'Episode', episode_name)
        df.insert(1, 'Window',  wi)
        df.insert(2, 'StartTP', start_tp)
        rows.append(df)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ── Reassemble 평가 ───────────────────────────────────────────────────────────

def eval_reassemble(model, patcher, cfg):
    print(f'\n{"─"*60}\nReassemble 평가\n{"─"*60}')

    split_file = os.path.join(REASSEMBLE_ROOT, 'test_split1.txt')
    with open(split_file) as f:
        test_eids = [l.strip() for l in f if l.strip()]
    eval_eids = test_eids[-N_EVAL_EPISODES:]
    print(f'에피소드 {len(eval_eids)}개: {eval_eids}')

    all_raw = []
    for eid in eval_eids:
        h5 = os.path.join(REASSEMBLE_ROOT, 'data', f'{eid}.h5')
        variates = load_reassemble_episode(h5)
        variates = _apply_hz(variates, REASSEMBLE_HZ_BY_CHANNEL)
        print(f'\n[{eid}] 채널 {len(variates)}개')
        raw = eval_episode_sliding(
            model, patcher, cfg, variates,
            REASSEMBLE_CONTEXT_TP, REASSEMBLE_HORIZON_TP, REASSEMBLE_STRIDE_TP,
            REASSEMBLE_REF_HZ, eid, REASSEMBLE_MAX_EVAL_TP,
        )
        if not raw.empty:
            all_raw.append(raw)

    raw_df = pd.concat(all_raw, ignore_index=True) if all_raw else pd.DataFrame()
    ep_df,  _  = _summarize(raw_df, 'Episode', '── REASSEMBLE OVERALL ──')
    ch_df,  _  = _summarize(raw_df, 'Channel', '── REASSEMBLE OVERALL ──')
    _, summary = _summarize(raw_df, 'Episode', '── REASSEMBLE OVERALL ──')

    print('\n[Reassemble 전체 평균]');  print(summary.to_string())
    print('\n[Reassemble episode별]');  print(ep_df.to_string())
    print('\n[Reassemble channel별]');  print(ch_df.to_string())
    return raw_df, ep_df, ch_df, summary


# ── Delta 평가 (zero-shot) ────────────────────────────────────────────────────

def eval_delta(model, patcher, cfg):
    print(f'\n{"─"*60}\nDelta 평가 (zero-shot)\n{"─"*60}')

    episodes = load_delta_episodes(DELTA_CSV, min_duration=0.0)
    all_raw  = []
    selected = 0

    for ep_idx, (variates, label) in enumerate(episodes):
        if DELTA_SUCCESS_ONLY and not label:
            continue
        if DELTA_MAX_EPISODES and selected >= DELTA_MAX_EPISODES:
            break
        selected += 1
        ep_name = f'delta_ep{ep_idx}_{"success" if label else "fail"}'
        print(f'\n[{ep_name}]')
        raw = eval_episode_sliding(
            model, patcher, cfg, variates,
            DELTA_CONTEXT_TP, DELTA_HORIZON_TP, DELTA_STRIDE_TP,
            variates[0].effective_hz, ep_name,
        )
        if raw.empty:
            continue
        raw['Label'] = bool(label)
        all_raw.append(raw)

    print(f'\nDelta 평가 에피소드: {selected}개 (success_only={DELTA_SUCCESS_ONLY})')
    raw_df = pd.concat(all_raw, ignore_index=True) if all_raw else pd.DataFrame()
    ep_df,  _  = _summarize(raw_df, ['Episode', 'Label'], '── DELTA OVERALL ──')
    ch_df,  _  = _summarize(raw_df, 'Channel', '── DELTA OVERALL ──')
    _, summary = _summarize(raw_df, 'Episode', '── DELTA OVERALL ──')

    print('\n[Delta 전체 평균]');     print(summary.to_string())
    print('\n[Delta episode별]');     print(ep_df.to_string())
    print('\n[Delta channel별]');     print(ch_df.to_string())
    return raw_df, ep_df, ch_df, summary


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    print(f'Device: {DEVICE}')
    print(f'Checkpoint: {CHECKPOINT_PATH}')

    cfg     = base_cfg
    model   = load_model(cfg, CHECKPOINT_PATH)
    patcher = MultiPatchPatcher(cfg)

    # 1. Reassemble
    raw_r, ep_r, ch_r, sum_r = eval_reassemble(model, patcher, cfg)

    # 2. Delta (zero-shot: 같은 모델, delta cfg로 패치 조정)
    delta_cfg     = _make_delta_cfg(cfg)
    delta_patcher = MultiPatchPatcher(delta_cfg)
    raw_d, ep_d, ch_d, sum_d = eval_delta(model, delta_patcher, delta_cfg)

    print(f'\n{"="*60}')
    print('최종 요약')
    print(f'{"="*60}')
    print('\nReassemble:'); print(sum_r.to_string())
    print('\nDelta:');      print(sum_d.to_string())


if __name__ == '__main__':
    main()
