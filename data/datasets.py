import math
import os
import random
from typing import List, Optional, Tuple

import h5py
import numpy as np
from torch.utils.data import Dataset

from .episode_loaders import load_delta_episodes, load_reassemble_episode
from .variates import Variate

"""
episode loader에서 로드된 Variate 리스트를 t0 → context_sec 길이로 window slicing
모델 입력 형태로 변환하는 Dataset 클래스 모음.
이후 patching collate_fn에서 패치 추출 및 채널 dim으로 concat → [B, C_total, N, D].
"""


def _slice_and_pad_variate(v: Variate, t0: float, context_sec: float) -> Variate:
    sliced = v.slice_by_time(t0, t0 + context_sec)
    expected = int(context_sec * v.effective_hz)
    data = sliced.data
    valid_mask = (
        sliced.valid_mask.astype(bool, copy=False)
        if sliced.valid_mask is not None
        else np.ones(len(data), dtype=bool)
    )

    if len(data) < expected:
        pad = expected - len(data)
        if len(data) == 0:
            data = np.zeros(expected, dtype=np.float32)
        else:
            data = np.pad(data, (0, pad), mode='edge')
        valid_mask = np.pad(valid_mask, (0, pad), mode='constant', constant_values=False)

    return Variate(data.astype(np.float32), v.channel, v.hz, valid_mask=valid_mask)


class RobotDataset(Dataset):
    """Reassemble 전용 — samples: List[(variates, t0)] or [(variates, t0, label)]."""
    def __init__(self, samples, context_sec):
        self.samples, self.context_sec = samples, context_sec

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        variates, t0 = item[0], item[1]
        label = item[2] if len(item) == 3 else None
        window = [_slice_and_pad_variate(v, t0, self.context_sec) for v in variates]
        return (window, label) if label is not None else window


class HDF5CollectionDataset(Dataset):
    """
    episode_XXXXX/ 구조의 HDF5 파일용 Dataset.
    에피소드 목록만 메모리에 보관, 실제 데이터는 __getitem__ 시 로드.

    3-way split (episode 기준):
      train : train+val pool에서 validation holdout을 제외한 episode
      val   : train+val pool에서 dataset별 고정 개수로 뽑은 holdout episode
      test  : train_ratio 뒤쪽 episode

    train_ratio: train+val / total  (test 경계)
    """
    def __init__(self, h5_path: str,
                 loader_fn, hz: int, # episode 하나를 List[Variate]로 읽는 함수
                 context_sec: float, stride_sec: float,
                 split: str = 'train',
                 train_ratio: float = 1.0,
                 val_episodes: int = 3,
                 split_seed: int = 42,
                 dataset_name: str = '',
                 episode_fraction: float = 1.0,
                 min_episodes: int = 1,
                 max_episodes: Optional[int] = None):
        self.h5_path     = h5_path
        self.loader_fn   = loader_fn
        self.context_sec = context_sec

        with h5py.File(h5_path, 'r') as f:
            all_keys = sorted(f.keys())

        n_total       = len(all_keys)
        n_test_start  = int(n_total * train_ratio)
        trainval_keys = all_keys[:n_test_start]
        test_keys     = all_keys[n_test_start:]
        namespace     = dataset_name or os.path.basename(h5_path)
        val_keys      = _select_holdout_episode_keys(
            trainval_keys, val_episodes, split_seed, namespace)
        val_key_set   = set(val_keys)

        if split == 'train':
            episode_keys = [k for k in trainval_keys if k not in val_key_set]
        elif split == 'val':
            episode_keys = val_keys
        else:  # 'test'
            episode_keys = test_keys
        
        # test modeling을 위한 데이터셋 일부 선택
        episode_keys = _limit_episode_keys(
            episode_keys, episode_fraction, split_seed,
            f'{namespace}:{split}', min_episodes, max_episodes)
        self.episode_keys = list(episode_keys)

        self.samples: List[Tuple[str, float]] = []
        skipped = 0

        with h5py.File(h5_path, 'r') as f:
            for ep_key in episode_keys:
                try:
                    action_keys = list(f[f'{ep_key}/action'].keys())
                    steps = f[f'{ep_key}/action/{action_keys[0]}'].shape[0]
                except Exception:
                    skipped += 1
                    continue
                dur = steps / hz
                if dur <= 0:
                    skipped += 1
                    continue
                if dur <= context_sec:
                    self.samples.append((ep_key, 0.0))   # 통째로 + padding
                    continue
                t0 = 0.0
                while t0 + context_sec <= dur:
                    self.samples.append((ep_key, t0))
                    t0 += stride_sec

        name = os.path.basename(h5_path)
        print(f'{name} [{split}]: {len(episode_keys)} ep → {len(self.samples)} windows'
              f' (skipped {skipped})')

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        ep_key, t0 = self.samples[idx]
        variates = self.loader_fn(self.h5_path, ep_key)
        return [_slice_and_pad_variate(v, t0, self.context_sec) for v in variates]


def _stable_name_offset(name: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name))


def _select_holdout_episode_keys(episode_keys: List[str], n_holdout: int,
                                 seed: int, namespace: str) -> List[str]:
    """
    dataset 이름과 seed를 이용해서, 매번 동일하게 재현 가능한 validation episode 목록을 고르는 코드
    같은 데이터셋에서는 매번 같은 결과가 나오고, 다른 데이터셋에서는 다른 방식으로 뽑히도록 만든 랜덤 선택기
    """
    if n_holdout <= 0 or not episode_keys:
        return []
    if len(episode_keys) <= n_holdout:
        return list(episode_keys)
    rng = random.Random(seed + _stable_name_offset(namespace))
    selected = set(rng.sample(list(episode_keys), n_holdout))
    return [key for key in episode_keys if key in selected]


def _limit_episode_keys(episode_keys: List[str], fraction: float, seed: int,
                        namespace: str, min_count: int = 1,
                        max_count: Optional[int] = None) -> List[str]:
    """
    Deterministically keep a small, representative subset of episode keys.
    빠른 실험을 위해 episode_keys의 fraction 비율만큼 랜덤하게 선택해서 반환하는 함수.
    선택은 seed와 namespace에 따라 결정되어, 같은 데이터셋에서는 항상 같은 episode가 선택되고, 다른 데이터셋에서는 다른 episode이 선택되도록 함.
    """
    keys = list(episode_keys)
    if not keys:
        return []
    if fraction >= 1.0 and max_count is None:
        return keys
    target = math.ceil(len(keys) * max(0.0, fraction))
    target = max(min_count, target)
    if max_count is not None:
        target = min(target, max_count)
    target = min(len(keys), target)
    if target >= len(keys):
        return keys
    rng = random.Random(seed + _stable_name_offset(namespace))
    selected = set(rng.sample(keys, target))
    return [key for key in keys if key in selected]


def _build_reassemble_from_eids(root: str, eids: List[str],
                                 context_sec: float, stride_sec: float) -> RobotDataset:
    samples = []
    for eid in eids:
        variates = load_reassemble_episode(os.path.join(root, 'data', f'{eid}.h5'))
        dur = min(v.duration for v in variates)
        if dur <= 0:
            continue
        if dur <= context_sec:
            samples.append((variates, 0.0))
            continue
        t0 = 0.0
        while t0 + context_sec <= dur:
            samples.append((variates, t0))
            t0 += stride_sec
    ds = RobotDataset(samples, context_sec)
    ds.episode_keys = list(eids)
    return ds


def build_delta_dataset(csv_path, context_sec=5.12, stride_sec=5.12,
                        split='test', train_ratio=0.8,
                        episode_fraction: float = 1.0,
                        min_episodes: int = 1,
                        max_episodes: Optional[int] = None,
                        split_seed: int = 42):
    episodes = load_delta_episodes(csv_path, min_duration=0.0)
    n = int(len(episodes) * train_ratio)
    episodes = episodes[:n] if split == 'train' else episodes[n:]
    keys = [str(i) for i in range(len(episodes))]
    keep = set(_limit_episode_keys(
        keys, episode_fraction, split_seed, f'delta:{split}',
        min_episodes, max_episodes))
    episodes = [ep for i, ep in enumerate(episodes) if str(i) in keep]
    samples = []
    for variates, label in episodes:
        t0 = 0.0
        dur = variates[0].duration
        if dur <= 0:
            continue
        if dur <= context_sec:
            samples.append((variates, 0.0, label))
            continue
        while t0 + context_sec <= dur:
            samples.append((variates, t0, label))
            t0 += stride_sec
    print(f'Delta {split}: {len(samples)} windows (context={context_sec:.2f}s)')
    return RobotDataset(samples, context_sec)
