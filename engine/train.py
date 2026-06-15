import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ..config import Config
from ..data.patching import MultiPatchPatcher, collate_fn
from ..data.registry import register_datasets
from ..data.samplers import EpisodeBatchSampler, GlobalEpisodeShuffleLoader
from ..model.tsfm import RobotTSFM
from ..wandb_utils import _init_wandb, _wandb_finish, _wandb_log
from .checkpoint import (
    _checkpoint_step_path,
    _cleanup_ddp_val_done_files,
    _ddp_val_done_path,
    _find_latest_training_checkpoint,
    _load_train_checkpoint,
    _save_train_checkpoint,
    _wait_ddp_val_done,
    _write_ddp_val_done,
)
from .evaluate import evaluate
from .metrics import _format_metrics, _masked_prediction_metrics, _mean_metric_dict


def _make_val_loaders(val_datasets: Dict[str, Dataset],
                      patcher: 'MultiPatchPatcher',
                      batch_size: int,
                      random_n_patches: bool = False,
                      n_patches_max: Optional[int] = None,
                      num_workers: int = 0) -> Dict[str, DataLoader]:
    loaders = {}
    for name, ds in val_datasets.items():
        if len(ds) == 0:
            continue
        sampler = EpisodeBatchSampler(ds, batch_size, shuffle=False)
        loaders[name] = DataLoader(
            ds, batch_sampler=sampler,
            collate_fn=lambda b, p=patcher, r=random_n_patches, m=n_patches_max: collate_fn(
                b, p, random_n_patches=r, n_patches_max=m),
            num_workers=num_workers,
        )
    return loaders


def _local_train_cycle_steps(loader: 'GlobalEpisodeShuffleLoader') -> int:
    return sum(
        math.ceil(len(indices) / loader.batch_size)
        for _, _, indices in loader.local_episodes
    )


def _resolve_max_steps(cfg: Config, steps_per_epoch: int) -> int:
    if cfg.max_epochs is None:
        return cfg.max_steps
    return max(1, steps_per_epoch) * cfg.max_epochs


def compute_train_cycle_steps(cfg: Config, batch_size: int = None,
                              world_size: int = 1,
                              dataset_weights: Dict[str, float] = None,
                              print_summary: bool = True) -> Dict:
    """Global episode shuffle에서 전체 train episode 1회 coverage에 필요한 step 수 계산."""
    batch_size = batch_size or cfg.batch_size
    splits = register_datasets(cfg)
    loaders = [
        GlobalEpisodeShuffleLoader(
            splits['train'], batch_size, shuffle=False,
            rank=rank, world_size=world_size,
            dataset_weights=dataset_weights,
        )
        for rank in range(world_size)
    ]

    def local_batches(loader):
        return sum(
            math.ceil(len(indices) / batch_size)
            for _, _, indices in loader.local_episodes
        )

    per_rank_batches = [local_batches(loader) for loader in loaders]
    loader0 = loaders[0]
    required_steps = max(per_rank_batches)
    target_steps = _resolve_max_steps(cfg, required_steps)
    summary = {
        'total_episodes': loader0.total_episodes,
        'total_windows': loader0.total_windows,
        'global_batches_per_cycle': loader0.total_batches,
        'world_size': world_size,
        'per_rank_batches': per_rank_batches,
        'required_steps_per_cycle': required_steps,
        'max_steps': cfg.max_steps,
        'max_epochs': cfg.max_epochs,
        'target_steps': target_steps,
        'covers_full_cycle': target_steps >= required_steps,
        'by_dataset': {
            name: {
                'episodes': loader0.episode_counts[name],
                'windows': loader0.window_counts[name],
            }
            for name in sorted(loader0.episode_counts)
        },
    }

    if print_summary:
        print('Global episode train cycle')
        print(f'  total episodes          : {summary["total_episodes"]:,}')
        print(f'  total windows           : {summary["total_windows"]:,}')
        print(f'  global batches/cycle    : {summary["global_batches_per_cycle"]:,}')
        print(f'  world_size              : {world_size}')
        print(f'  per-rank batches        : {[f"{x:,}" for x in per_rank_batches]}')
        print(f'  required steps/cycle    : {required_steps:,}')
        print(f'  max_steps fallback      : {cfg.max_steps:,}')
        print(f'  max_epochs              : {cfg.max_epochs or "step-based"}')
        print(f'  target training steps   : {target_steps:,}')
        print(f'  covers full cycle       : {summary["covers_full_cycle"]}')
        print('  by dataset:')
        for name, info in summary['by_dataset'].items():
            print(f'    {name:<14s} {info["episodes"]:>8,} episodes, '
                  f'{info["windows"]:>9,} windows')
    return summary


def train(cfg: Config, dataset_weights: Dict[str, float] = None):
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    patcher = MultiPatchPatcher(cfg)
    splits  = register_datasets(cfg)

    multi_loader = GlobalEpisodeShuffleLoader(
        splits['train'], cfg.batch_size,
        shuffle_episodes=cfg.shuffle_episodes,
        shuffle_windows=cfg.shuffle_windows,
        dataset_weights=dataset_weights)
    val_loaders  = _make_val_loaders(
        splits['val'], patcher, cfg.batch_size,
        random_n_patches=cfg.val_random_n_patches,
        n_patches_max=cfg.val_n_patches_max,
        num_workers=cfg.val_num_workers)

    print('Train datasets:')
    for name, ds in splits['train'].items():
        ep_n = multi_loader.episode_counts.get(name, 0)
        print(f'  {name}: {len(ds)} windows, {ep_n} episodes')
    print(f'Global episode cycle: {multi_loader.total_episodes} episodes, '
          f'{multi_loader.total_batches} batches/cycle')
    print('Val datasets:')
    for name, ds in splits['val'].items():
        print(f'  {name}: {len(ds)} windows')

    steps_per_epoch = _local_train_cycle_steps(multi_loader)
    target_steps = _resolve_max_steps(cfg, steps_per_epoch)
    print(f'Train schedule: {steps_per_epoch} steps/epoch, '
          f'{cfg.max_epochs or "step-based"} epochs, target_steps={target_steps:,}')

    model     = RobotTSFM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    resume_path = _find_latest_training_checkpoint(cfg)
    step, best_val = 0, float('inf')
    if resume_path is not None:
        step, best_val = _load_train_checkpoint(
            resume_path, model, optimizer, map_location=device)
        print(f'Resumed from {resume_path} (step={step}, best_val={best_val:.4f})')
    else:
        print('No checkpoint found. Training from scratch.')

    wandb_run = _init_wandb(cfg, {
        'mode': 'single_gpu',
        'world_size': 1,
        'resume_path': resume_path,
        'resume_step': step,
        'train_total_episodes': multi_loader.total_episodes,
        'train_total_windows': multi_loader.total_windows,
        'train_batches_per_cycle': multi_loader.total_batches,
        'steps_per_epoch': steps_per_epoch,
        'target_steps': target_steps,
        'max_epochs': cfg.max_epochs,
        'val_datasets': list(val_loaders.keys()),
    })

    def lr_fn(step):
        if step < cfg.warmup_steps:
            return step / max(1, cfg.warmup_steps)
        p = (step-cfg.warmup_steps) / max(1, target_steps-cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * p))

    VAL_EVERY = cfg.val_every
    LOG_EVERY = cfg.log_every
    print(f'Validation: every {VAL_EVERY} steps, {cfg.val_episodes_per_dataset} holdout episodes/dataset')
    model.train()

    while step < target_steps:
        dataset_name, raw_batch = multi_loader.next_batch()
        n_patches = max(2, max(
            len(raw_batch[0][v_idx].data) // patcher._get_patch_size(raw_batch[0][v_idx].effective_hz)
            for v_idx in range(len(raw_batch[0]))
        ))
        batch        = collate_fn(raw_batch, patcher, n_patches)
        batch_gpu    = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in sg.items()} for sg in batch]

        for pg in optimizer.param_groups:
            pg['lr'] = cfg.lr * lr_fn(step)

        fwd  = model(batch_gpu, training=True)
        info = model.loss(fwd, step=step)

        optimizer.zero_grad()
        info['loss'].backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        step += 1

        if step % LOG_EVERY == 0:
            lr = optimizer.param_groups[0]['lr']
            with torch.no_grad():
                train_m = _masked_prediction_metrics(
                    fwd, n_samples=cfg.n_distribution_samples)
            print(f'step {step:5d} | {dataset_name:<14s} | lr={lr:.1e} | '
                  f'loss={info["loss"].item():.4f} | nll={info["nll"]:.4f} | '
                  f'balance={info["balance_loss"]:.4f} | '
                  f'kin={info["kin_loss"]:.4f} dyn={info["dyn_loss"]:.4f} | '
                  f'w=[kin:{info["kin_loss_weight"]:.2g} dyn:{info["dyn_loss_weight"]:.2g}] | '
                  f'contrib=[kin:{info.get("kin_contribution",0):.3f} dyn:{info.get("lag_contribution",0):.3f}] | '
                  f'mean[mae={train_m["mae"]:.4f} mse={train_m["mse"]:.4f} rmse={train_m["rmse"]:.4f}] | '
                  f'median[mae={train_m["mae_median"]:.4f} mse={train_m["mse_median"]:.4f} rmse={train_m["rmse_median"]:.4f}] | '
                  f'pi=[A:{info["pi_a"]:.2f} B:{info["pi_b"]:.2f} C:{info["pi_c"]:.2f} D:{info["pi_d"]:.2f}]')
            _wandb_log(wandb_run, {
                'train/loss': info['loss'].item(),
                'train/nll': info['nll'],
                'train/balance_loss': info['balance_loss'],
                'train/balance_loss_weight': info['balance_loss_weight'],
                'train/kin_loss': info['kin_loss'],
                'train/dyn_loss': info['dyn_loss'],
                'train/kin_loss_weight': info['kin_loss_weight'],
                'train/dyn_loss_weight': info['dyn_loss_weight'],
                'train/kin_contribution': info.get('kin_contribution', 0.0),
                'train/dyn_contribution': info.get('lag_contribution', 0.0),
                'train/mae': train_m['mae'],
                'train/mse': train_m['mse'],
                'train/rmse': train_m['rmse'],
                'train/mae_median': train_m['mae_median'],
                'train/mse_median': train_m['mse_median'],
                'train/rmse_median': train_m['rmse_median'],
                'train/lr': lr,
                'train/pi_a': info['pi_a'],
                'train/pi_b': info['pi_b'],
                'train/pi_c': info['pi_c'],
                'train/pi_d': info['pi_d'],
                'train/pi_total': info['pi_total'],
                'train/dataset_id': dataset_name,
            }, step)

        if step % VAL_EVERY == 0:
            val_metrics = [evaluate(
                               model, vloader, device,
                               horizon_ratio=cfg.eval_horizon_ratios,
                               n_samples=cfg.n_distribution_samples,
                               n_eval_runs=cfg.val_eval_runs,
                               fast_metrics=cfg.val_fast_metrics)
                           for vloader in val_loaders.values()]
            val_m = _mean_metric_dict(val_metrics)
            print(_format_metrics(f'  [VAL] step {step} |', val_m))
            _wandb_log(wandb_run, {f'val/{k}': v for k, v in val_m.items()}, step)

            is_best = val_m['nll'] < best_val
            if is_best:
                best_val = val_m['nll']
            step_path = _checkpoint_step_path(cfg, step)
            _save_train_checkpoint(
                step_path, step, model.state_dict(), optimizer.state_dict(),
                best_val, val_m, cfg=cfg)
            print(f'  -> saved step checkpoint: {step_path}')
            if is_best:
                _save_train_checkpoint(
                    cfg.checkpoint_path, step, model.state_dict(), optimizer.state_dict(),
                    best_val, val_m, cfg=cfg)
                print(f'  -> saved best checkpoint: {cfg.checkpoint_path} '
                      f'(avg_val_nll={best_val:.4f})')
            model.train()

    print(f'Done. Best Avg Val NLL: {best_val:.4f}')
    _wandb_log(wandb_run, {'val/best_nll': best_val}, step)
    _wandb_finish(wandb_run)
    return model


# ══════════════════════════════════════════════════════════════════
# 13. DDP 훈련 (torchrun --nproc_per_node=N train_script.py)
# ══════════════════════════════════════════════════════════════════

def train_ddp(rank: int, world_size: int, cfg: Config,
              dataset_weights: Dict[str, float] = None):
    """
    DDP 훈련 함수. train_script.py에서 호출.

    Parameters
    ----------
    rank            : 현재 프로세스 번호 (0 ~ world_size-1)
    world_size      : 총 GPU 수
    cfg             : Config
    dataset_weights : 데이터셋별 step 기여 비율. None이면 에피소드 비례 균등 샘플링.
    """
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    # ── 프로세스 그룹 초기화 ─────────────────────────────────────
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # ── 데이터 ──────────────────────────────────────────────────
    patcher = MultiPatchPatcher(cfg)
    splits  = register_datasets(cfg)

    multi_loader = GlobalEpisodeShuffleLoader(
        splits['train'], cfg.batch_size,
        shuffle_episodes=cfg.shuffle_episodes,
        shuffle_windows=cfg.shuffle_windows,
        rank=rank, world_size=world_size,
        dataset_weights=dataset_weights,
    )
    local_steps_per_epoch = _local_train_cycle_steps(multi_loader)
    steps_tensor = torch.tensor(local_steps_per_epoch, device=device, dtype=torch.long)
    dist.all_reduce(steps_tensor, op=dist.ReduceOp.MAX)
    steps_per_epoch = int(steps_tensor.item())
    target_steps = _resolve_max_steps(cfg, steps_per_epoch)

    # val / checkpoint 는 rank 0 만 담당
    if rank == 0:
        val_loaders = _make_val_loaders(
            splits['val'], patcher, cfg.batch_size,
            random_n_patches=cfg.val_random_n_patches,
            n_patches_max=cfg.val_n_patches_max,
            num_workers=cfg.val_num_workers)

    # ── 모델 ────────────────────────────────────────────────────
    model = RobotTSFM(cfg).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    resume_path = _find_latest_training_checkpoint(cfg)
    step, best_val = 0, float('inf')
    if resume_path is not None:
        step, best_val = _load_train_checkpoint(
            resume_path, model.module, optimizer, map_location=device)
        if rank == 0:
            print(f'Resumed from {resume_path} (step={step}, best_val={best_val:.4f})')
    elif rank == 0:
        print('No checkpoint found. Training from scratch.')

    wandb_run = None
    if rank == 0:
        wandb_run = _init_wandb(cfg, {
            'mode': 'ddp',
            'world_size': world_size,
            'effective_batch_size': cfg.batch_size * world_size,
            'resume_path': resume_path,
            'resume_step': step,
            'train_total_episodes': multi_loader.total_episodes,
            'train_total_windows': multi_loader.total_windows,
            'train_batches_per_cycle': multi_loader.total_batches,
            'steps_per_epoch': steps_per_epoch,
            'target_steps': target_steps,
            'max_epochs': cfg.max_epochs,
            'val_datasets': list(val_loaders.keys()),
        })

    def lr_fn(step):
        if step < cfg.warmup_steps:
            return step / max(1, cfg.warmup_steps)
        p = (step - cfg.warmup_steps) / max(1, target_steps - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * p))

    VAL_EVERY = cfg.val_every
    LOG_EVERY = cfg.log_every
    model.train()

    if rank == 0:
        print(f'[DDP] world_size={world_size}')
        print(f'Validation: every {VAL_EVERY} steps, {cfg.val_episodes_per_dataset} holdout episodes/dataset')
        for name, ds in splits['train'].items():
            ep_n = multi_loader.episode_counts.get(name, 0)
            print(f'  {name}: {len(ds)} windows, {ep_n} episodes')
        print(f'Global episode cycle: {multi_loader.total_episodes} episodes, '
              f'{multi_loader.total_batches} global batches/cycle')
        print(f'Train schedule: {steps_per_epoch} steps/epoch, '
              f'{cfg.max_epochs or "step-based"} epochs, target_steps={target_steps:,}')
        _cleanup_ddp_val_done_files(cfg)
    dist.barrier()

    # ── 훈련 루프 ────────────────────────────────────────────────
    while step < target_steps:
        dataset_name, raw_batch = multi_loader.next_batch()
        n_patches = max(2, max(
            len(raw_batch[0][v_idx].data) // patcher._get_patch_size(raw_batch[0][v_idx].effective_hz)
            for v_idx in range(len(raw_batch[0]))
        ))
        batch     = collate_fn(raw_batch, patcher, n_patches)
        batch_gpu = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in sg.items()} for sg in batch]

        for pg in optimizer.param_groups:
            pg['lr'] = cfg.lr * lr_fn(step)

        fwd  = model(batch_gpu, training=True)
        info = model.module.loss(fwd, step=step)   # DDP → model.module 으로 원본 메서드 접근

        optimizer.zero_grad()
        info['loss'].backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        step += 1

        if rank == 0 and step % LOG_EVERY == 0:
            lr = optimizer.param_groups[0]['lr']
            with torch.no_grad():
                train_m = _masked_prediction_metrics(
                    fwd, n_samples=cfg.n_distribution_samples)
            print(f'step {step:5d} | {dataset_name:<14s} | lr={lr:.1e} | '
                  f'loss={info["loss"].item():.4f} | nll={info["nll"]:.4f} | '
                  f'balance={info["balance_loss"]:.4f} | '
                  f'kin={info["kin_loss"]:.4f} dyn={info["dyn_loss"]:.4f} | '
                  f'w=[kin:{info["kin_loss_weight"]:.2g} dyn:{info["dyn_loss_weight"]:.2g}] | '
                  f'contrib=[kin:{info.get("kin_contribution",0):.3f} dyn:{info.get("lag_contribution",0):.3f}] | '
                  f'mean[mae={train_m["mae"]:.4f} mse={train_m["mse"]:.4f} rmse={train_m["rmse"]:.4f}] | '
                  f'median[mae={train_m["mae_median"]:.4f} mse={train_m["mse_median"]:.4f} rmse={train_m["rmse_median"]:.4f}] | '
                  f'pi=[A:{info["pi_a"]:.2f} B:{info["pi_b"]:.2f} C:{info["pi_c"]:.2f} D:{info["pi_d"]:.2f}]')
            _wandb_log(wandb_run, {
                'train/loss': info['loss'].item(),
                'train/nll': info['nll'],
                'train/balance_loss': info['balance_loss'],
                'train/balance_loss_weight': info['balance_loss_weight'],
                'train/kin_loss': info['kin_loss'],
                'train/dyn_loss': info['dyn_loss'],
                'train/kin_loss_weight': info['kin_loss_weight'],
                'train/dyn_loss_weight': info['dyn_loss_weight'],
                'train/kin_contribution': info.get('kin_contribution', 0.0),
                'train/dyn_contribution': info.get('lag_contribution', 0.0),
                'train/mae': train_m['mae'],
                'train/mse': train_m['mse'],
                'train/rmse': train_m['rmse'],
                'train/mae_median': train_m['mae_median'],
                'train/mse_median': train_m['mse_median'],
                'train/rmse_median': train_m['rmse_median'],
                'train/lr': lr,
                'train/pi_a': info['pi_a'],
                'train/pi_b': info['pi_b'],
                'train/pi_c': info['pi_c'],
                'train/pi_d': info['pi_d'],
                'train/pi_total': info['pi_total'],
                'train/dataset_id': dataset_name,
            }, step)

        # ── Val: rank 0이 평가하고, 다른 rank는 완료 파일을 기다림 ───────
        if step % VAL_EVERY == 0:
            done_path = _ddp_val_done_path(cfg, step)
            if rank == 0:
                if os.path.exists(done_path):
                    os.remove(done_path)
                val_metrics = [evaluate(
                                   model.module, vloader, device,
                                   horizon_ratio=cfg.eval_horizon_ratios,
                                   n_samples=cfg.n_distribution_samples,
                                   n_eval_runs=cfg.val_eval_runs,
                                   fast_metrics=cfg.val_fast_metrics)
                               for vloader in val_loaders.values()]
                val_m = _mean_metric_dict(val_metrics)
                print(_format_metrics(f'  [VAL] step {step} |', val_m))
                _wandb_log(wandb_run, {f'val/{k}': v for k, v in val_m.items()}, step)
                is_best = val_m['nll'] < best_val
                if is_best:
                    best_val = val_m['nll']
                step_path = _checkpoint_step_path(cfg, step)
                _save_train_checkpoint(
                    step_path, step, model.module.state_dict(), optimizer.state_dict(),
                    best_val, val_m, cfg=cfg)
                print(f'  -> saved step checkpoint: {step_path}')
                if is_best:
                    _save_train_checkpoint(
                        cfg.checkpoint_path, step, model.module.state_dict(),
                        optimizer.state_dict(), best_val, val_m, cfg=cfg)
                    print(f'  -> saved best checkpoint: {cfg.checkpoint_path} '
                          f'(avg_val_nll={best_val:.4f})')
                _write_ddp_val_done(done_path)
            else:
                _wait_ddp_val_done(done_path, rank)

            dist.barrier()
            model.train()

    if rank == 0:
        print(f'Done. Best Avg Val NLL: {best_val:.4f}')
        _wandb_log(wandb_run, {'val/best_nll': best_val}, step)
        _wandb_finish(wandb_run)
