import math
from dataclasses import asdict
from typing import Dict

from .config import Config


def _wandb_config(cfg: Config, extra: Dict = None) -> Dict:
    config = asdict(cfg)
    config['patch_sizes'] = cfg.patch_sizes
    if extra:
        config.update(extra)
    return config


def _init_wandb(cfg: Config, extra: Dict = None):
    if not cfg.use_wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError('cfg.use_wandb=True but wandb is not installed') from exc
    return wandb.init(
        entity=cfg.wandb_entity,
        project=cfg.wandb_project,
        name=cfg.wandb_run_name,
        notes=f'Distribution head: {cfg.distribution_head}',
        tags=list(cfg.wandb_tags),
        config=_wandb_config(cfg, extra),
    )


def _wandb_log(run, metrics: Dict, step: int):
    if run is not None:
        clean = {}
        for key, value in metrics.items():
            if isinstance(value, float) and not math.isfinite(value):
                continue
            clean[key] = value
        run.log(clean, step=step)


def _wandb_finish(run):
    if run is not None:
        run.finish()
