import json
import math
import os
import time
from dataclasses import asdict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..config import Config


CHECKPOINT_VERSION = 1
MODEL_TYPE = 'RobotTSFM-MDN'


def ensure_checkpoint_dir(path: str):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, 'item'):
        try:
            return _json_safe(value.item())
        except Exception:
            return str(value)
    return value


def _write_json(path: str, payload: Dict):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = f'{path}.tmp'
    with open(tmp_path, 'w') as f:
        json.dump(_json_safe(payload), f, indent=2, sort_keys=True)
        f.write('\n')
    os.replace(tmp_path, path)


def _write_checkpoint_sidecars(directory: str, cfg: Config, step: int,
                               best_val: float, val_metrics: Dict = None,
                               model_type: str = MODEL_TYPE,
                               checkpoint_version: int = CHECKPOINT_VERSION):
    config_payload = asdict(cfg)
    config_payload['patch_sizes'] = cfg.patch_sizes
    _write_json(os.path.join(directory, 'config.json'), config_payload)

    metadata = {
        'checkpoint_version': checkpoint_version,
        'model_type': model_type,
        'step': step,
        'best': best_val,
        'checkpoint_path': cfg.checkpoint_path,
    }
    if val_metrics is not None:
        metadata['val_metrics'] = val_metrics
        _write_json(os.path.join(directory, 'metrics.json'), {
            'step': step,
            'best': best_val,
            'val_metrics': val_metrics,
        })
    _write_json(os.path.join(directory, 'metadata.json'), metadata)


def _ddp_val_done_path(cfg: Config, step: int) -> str:
    directory = os.path.dirname(cfg.checkpoint_path) or '.'
    return os.path.join(directory, f'.ddp_val_done_step_{step}')


def _write_ddp_val_done(path: str):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = f'{path}.tmp'
    with open(tmp_path, 'w') as f:
        f.write('done\n')
    os.replace(tmp_path, path)


def _wait_ddp_val_done(path: str, rank: int, poll_sec: float = 5.0):
    waited = 0.0
    while not os.path.exists(path):
        time.sleep(poll_sec)
        waited += poll_sec
        if waited % 60 == 0:
            print(f'[rank {rank}] waiting for rank 0 validation... {int(waited)}s')


def _cleanup_ddp_val_done_files(cfg: Config):
    directory = os.path.dirname(cfg.checkpoint_path) or '.'
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        if name.startswith('.ddp_val_done_step_'):
            os.remove(os.path.join(directory, name))


def _checkpoint_dir(cfg: Config) -> str:
    return os.path.dirname(cfg.checkpoint_path) or 'weights'


def _checkpoint_step_path(cfg: Config, step: int) -> str:
    return os.path.join(_checkpoint_dir(cfg), f'checkpoint_step_{step:09d}.pt')


def _checkpoint_step_from_name(name: str) -> Optional[int]:
    prefix, suffix = 'checkpoint_step_', '.pt'
    if not (name.startswith(prefix) and name.endswith(suffix)):
        return None
    body = name[len(prefix):-len(suffix)]
    return int(body) if body.isdigit() else None


def _find_latest_training_checkpoint(cfg: Config) -> Optional[str]:
    directory = _checkpoint_dir(cfg)
    latest = None
    if os.path.isdir(directory):
        for name in os.listdir(directory):
            step = _checkpoint_step_from_name(name)
            if step is not None and (latest is None or step > latest[0]):
                latest = (step, os.path.join(directory, name))
    if latest is not None:
        return latest[1]
    return cfg.checkpoint_path if os.path.exists(cfg.checkpoint_path) else None


def _load_train_checkpoint(path: str, model: nn.Module, optimizer=None, map_location=None) -> Tuple[int, float]:
    ckpt = torch.load(path, map_location=map_location)
    model_state = ckpt.get('model', ckpt)
    own_state = model.state_dict()
    shared = {k: v for k, v in model_state.items()
              if k in own_state and own_state[k].shape == v.shape}
    own_state.update(shared)
    model.load_state_dict(own_state)
    skipped = len(model_state) - len(shared)
    print(f'  loaded {len(shared)}/{len(own_state)} compatible tensors from checkpoint'
          f' (skipped {skipped})')
    if optimizer is not None and 'optimizer' in ckpt and skipped == 0:
        optimizer.load_state_dict(ckpt['optimizer'])
    elif optimizer is not None and 'optimizer' in ckpt:
        print('  optimizer state skipped because checkpoint is only partially compatible')
    step = int(ckpt.get('step', 0))
    best = float(ckpt.get('best', float('inf')))
    return step, best


def _save_train_checkpoint(path: str, step: int, model_state: Dict,
                           optimizer_state: Dict, best_val: float,
                           val_metrics: Dict = None, cfg: Config = None,
                           model_type: str = MODEL_TYPE,
                           checkpoint_version: int = CHECKPOINT_VERSION):
    ensure_checkpoint_dir(path)
    payload = {
        'step': step,
        'model': model_state,
        'optimizer': optimizer_state,
        'best': best_val,
        'checkpoint_version': checkpoint_version,
        'model_type': model_type,
    }
    if cfg is not None:
        config_payload = asdict(cfg)
        config_payload['patch_sizes'] = cfg.patch_sizes
        payload['config'] = config_payload
    if val_metrics is not None:
        payload['val_metrics'] = val_metrics
    torch.save(payload, path)

    if cfg is not None:
        _write_checkpoint_sidecars(
            os.path.dirname(path) or '.', cfg, step, best_val, val_metrics,
            model_type=model_type, checkpoint_version=checkpoint_version)
