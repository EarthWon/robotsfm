import math
import random
from collections import defaultdict
from typing import Dict, Optional

from torch.utils.data import Dataset, Sampler


class EpisodeBatchSampler(Sampler):
    """
    같은 에피소드의 윈도우만 한 배치에 묶음.
    """
    def __init__(self, dataset, batch_size: int, shuffle: bool = True):
        self.batch_size = batch_size
        self.shuffle    = shuffle
        ep_map = defaultdict(list)
        for idx, sample in enumerate(dataset.samples):
            ep_ref = sample[0]
            ep_key = ep_ref if isinstance(ep_ref, str) else id(ep_ref)
            ep_map[ep_key].append(idx)
        self.episodes = list(ep_map.values())

    def __iter__(self):
        episodes = list(self.episodes)
        if self.shuffle: random.shuffle(episodes)
        for ep_indices in episodes:
            indices = list(ep_indices)
            if self.shuffle: random.shuffle(indices)
            for i in range(0, len(indices), self.batch_size):
                if batch := indices[i:i+self.batch_size]:
                    yield batch

    def __len__(self):
        return sum(math.ceil(len(ep)/self.batch_size) for ep in self.episodes)


class GlobalEpisodeShuffleLoader:
    """
    여러 train dataset을 하나의 큰 episode pool처럼 섞어서 batch를 뽑는 학습용 loader
    전체 train episode를 하나의 pool로 섞고, cycle 안에서는 episode 중복 없이 순회.

    dataset_weights: 데이터셋별 step 기여 비율 조절.
      - weight 큰 데이터셋 → 에피소드 반복(oversampling)
      - weight 작은 데이터셋 → 에피소드 서브샘플링(undersampling)
      - None(기본값) → 모든 에피소드 균등 1회 순회 (에피소드 비례)
    """
    def __init__(self, datasets: Dict[str, Dataset], batch_size: int,
                 shuffle: Optional[bool] = None, rank: int = 0, world_size: int = 1,
                 dataset_weights: Dict[str, float] = None,
                 shuffle_episodes: Optional[bool] = None,
                 shuffle_windows: Optional[bool] = None):
        if shuffle is not None:
            if shuffle_episodes is None:
                shuffle_episodes = shuffle
            if shuffle_windows is None:
                shuffle_windows = shuffle
        self.datasets      = {k: v for k, v in datasets.items() if len(v) > 0}
        self.batch_size    = batch_size
        self.shuffle_episodes = True if shuffle_episodes is None else shuffle_episodes
        self.shuffle_windows  = True if shuffle_windows is None else shuffle_windows
        self.shuffle       = self.shuffle_episodes  # backward-compatible public attribute
        self.rank          = rank
        self.world_size    = world_size
        self.cycle         = -1

        # 데이터셋별 에피소드 목록 구성
        self._ds_episodes: Dict[str, tuple] = {}
        self.episode_counts = defaultdict(int)
        self.window_counts  = defaultdict(int)

        # 한 episode에 속한 window index 목록으로 구성된 에피소드 리스트 생성
        for name, ds in self.datasets.items():
            ep_map = defaultdict(list)
            for idx, sample in enumerate(ds.samples):
                ep_ref = sample[0]
                ep_key = ep_ref if isinstance(ep_ref, str) else id(ep_ref)
                ep_map[ep_key].append(idx)
            ep_list = list(ep_map.values())
            self._ds_episodes[name] = (ds, ep_list)
            self.episode_counts[name] = len(ep_list)
            self.window_counts[name]  = sum(len(idx) for idx in ep_list)

        # 전체 에피소드 flat list (stats 용, 가중치 미적용)
        self.episodes = [
            (name, ds, idx)
            for name, (ds, ep_list) in self._ds_episodes.items()
            for idx in ep_list
        ]

        if not self.episodes:
            raise ValueError('No train episodes available for global episode shuffle')

        self.total_episodes = len(self.episodes)
        self.total_windows  = sum(len(idx) for _, _, idx in self.episodes)
        self.total_batches  = sum(
            math.ceil(len(idx) / self.batch_size)
            for _, _, idx in self.episodes
        )

        # step fraction per dataset (정규화된 가중치)
        if dataset_weights is not None:
            total_w = sum(dataset_weights.get(n, 1.0) for n in self._ds_episodes)
            self._step_fractions: Optional[Dict[str, float]] = {
                n: dataset_weights.get(n, 1.0) / total_w
                for n in self._ds_episodes
            }
        else:
            self._step_fractions = None

        self._reset_cycle()

    def _build_pool(self) -> list:
        """
        cycle용 에피소드 풀 구성.
        가중치만큼의 sampling, 가중치 없으면 전체 에피소드 1회.
        """
        if self._step_fractions is None:
            return list(self.episodes)

        actual_steps = {
            name: sum(math.ceil(len(idx) / self.batch_size) for idx in ep_list)
            for name, (_, ep_list) in self._ds_episodes.items()
        }
        total_actual = max(1, sum(actual_steps.values()))
        target_steps = {
            name: total_actual * self._step_fractions[name]
            for name in actual_steps
        }

        pool = []
        for name, (ds, ep_list) in self._ds_episodes.items():
            if not ep_list:
                continue
            scale = target_steps[name] / max(1, actual_steps[name])
            if scale >= 1.0:
                # oversampling: 전체 n_full번 복사 + 나머지 fraction 랜덤 추가
                n_full = int(scale)
                for _ in range(n_full):
                    for idx in ep_list:
                        pool.append((name, ds, idx))
                n_extra = round(len(ep_list) * (scale - n_full))
                for idx in random.sample(ep_list, min(n_extra, len(ep_list))):
                    pool.append((name, ds, idx))
            else:
                # undersampling: 비율에 맞게 랜덤 선택
                n_keep = max(1, round(len(ep_list) * scale))
                for idx in random.sample(ep_list, min(n_keep, len(ep_list))):
                    pool.append((name, ds, idx))
        return pool

    def _reset_cycle(self):
        pool = self._build_pool()
        if self.shuffle_episodes:
            random.shuffle(pool)
        self.local_episodes = pool[self.rank::self.world_size]
        self.ep_pos = 0
        self.current_name = None
        self.current_ds = None
        self.current_batches = []
        self.cycle += 1

    def _start_next_episode(self):
        if self.ep_pos >= len(self.local_episodes):
            self._reset_cycle()
        name, ds, indices = self.local_episodes[self.ep_pos]
        self.ep_pos += 1

        indices = list(indices)
        if self.shuffle_windows:
            random.shuffle(indices)
        self.current_name = name
        self.current_ds = ds
        self.current_batches = [
            indices[i:i+self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]

    def next_batch(self):
        while not self.current_batches:
            self._start_next_episode()
        batch_indices = self.current_batches.pop(0)
        return self.current_name, [self.current_ds[i] for i in batch_indices]
