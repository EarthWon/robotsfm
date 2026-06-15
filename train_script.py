"""Backward-compatible training entry point.

Preferred:
    torchrun --nproc_per_node=1 -m industrial_foundation_model.robotsfm_pinn.scripts.train_mdn4_pinn
"""

import os
import sys
from datetime import timedelta
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch.distributed as dist

from industrial_foundation_model.robotsfm_pinn.engine.train import train_ddp
from industrial_foundation_model.robotsfm_pinn.experiments.mdn4_pinn import cfg, dataset_weights


def main():
    dist.init_process_group(backend='nccl', timeout=timedelta(hours=2))
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        train_ddp(rank, world_size, cfg, dataset_weights)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
