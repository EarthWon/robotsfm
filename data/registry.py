import copy
import os
from typing import Dict, Optional

from ..config import Config
from .datasets import (
    HDF5CollectionDataset,
    _build_reassemble_from_eids,
    _limit_episode_keys,
    _select_holdout_episode_keys,
    build_delta_dataset,
)
from .episode_loaders import (
    load_bridge_episode,
    load_cable_routing_episode,
    load_jaco_episode,
    load_nyu_vinn_episode,
    load_qtopt_episode,
    load_roboturk_episode,
    load_rt1_episode,
    load_taco_episode,
)


def _make_delta_cfg(cfg: Config) -> Config:
    delta_cfg = copy.deepcopy(cfg)
    delta_cfg.hz_patch_ranges = [
        r for r in cfg.hz_patch_ranges
        if (r[1] is None and 250 >= r[0]) or
           (r[1] is not None and r[0] <= 250 <= r[1])
    ]
    return delta_cfg

# 윈도우 설정(context_sec / stride_sec) → cfg.dataset_window_sec 에서 읽음 (단위: seconds)
# validation holdout       → cfg.val_episodes_per_dataset 개수로 dataset별 고정 분리

# HDF5 collection 데이터셋 구조 명세
# (name, cfg_path_attr, loader_fn, hz, train_ratio)
_HDF5_REGISTRY = [
    ('rt1',           'rt1_path',           load_rt1_episode,           3,   1.0),
    ('roboturk',      'roboturk_path',      load_roboturk_episode,      10,  1.0),
    ('jaco_play',     'jaco_path',          load_jaco_episode,          10,  1.0),
    ('taco_play',     'taco_path',          load_taco_episode,          15,  1.0),
    ('cable_routing', 'cable_routing_path', load_cable_routing_episode, 10,  1.0),
    ('bridge',        'bridge_path',        load_bridge_episode,        5,   1.0),
    ('qt_opt',        'qtopt_path',         load_qtopt_episode,         10,  1.0),
    ('nyu_vinn',      'nyu_vinn_path',      load_nyu_vinn_episode,      3,   1.0),
]


def register_datasets(cfg: Config) -> Dict:
    """
    데이터셋 분할 전략:

    Reassemble:
      train_split1.txt + test_split1.txt 전체 → episode pool
      앞 train_ratio 구간                     → train/val pool
      train/val pool 중 holdout               → val
      train/val pool 중 val 제외              → train
      뒤 (1-train_ratio) episode              → test_id

    HDF5 collection (train_ratio=1.0):
      전체 episode 중 val_episodes_per_dataset개 holdout → val
      나머지                                             → train
      test 없음

    HDF5 collection (train_ratio<1.0):
      앞 train_ratio 구간에서 holdout → val / 나머지 → train
      뒤 (1-train_ratio) episode     → test_id

    반환:
      train    → Dict[str, Dataset]
      val      → Dict[str, Dataset]
      test_id  → Dict[str, Dataset]
      test_ood → Dict[str, {...}]
    """
    val_n = cfg.val_episodes_per_dataset

    def train_fraction(name: str) -> float:
        return cfg.train_episode_fraction_by_dataset.get(
            name, cfg.dataset_episode_fraction)

    def train_max_episodes(name: str) -> Optional[int]:
        return cfg.max_train_episodes_by_dataset.get(
            name, cfg.max_train_episodes_per_dataset)

    def split_train_ratio(name: str, default: float = 1.0) -> float:
        ratio = cfg.train_ratio_by_dataset.get(name, default)
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f'{name}: train_ratio must be in (0, 1], got {ratio}')
        return ratio

    # ── Reassemble ───────────────────────────────────────────────
    with open(os.path.join(cfg.reassemble_root, 'train_split1.txt')) as f:
        base_train_eids = [l.strip() for l in f if l.strip()]
    with open(os.path.join(cfg.reassemble_root, 'test_split1.txt')) as f:
        test_eids = [l.strip() for l in f if l.strip()]

    # train/test 파일 경계와 무관하게 전체 reassemble episode를 collection처럼 분할.
    all_reassemble_eids = base_train_eids + test_eids
    reassemble_train_ratio = split_train_ratio('reassemble', 0.95)
    n_trainval = int(len(all_reassemble_eids) * reassemble_train_ratio)
    trainval_eids = all_reassemble_eids[:n_trainval]
    eval_eids = all_reassemble_eids[n_trainval:]

    val_eids = _select_holdout_episode_keys(
        trainval_eids, val_n, cfg.split_seed, 'reassemble')
    val_eid_set = set(val_eids)
    actual_train_eids = [eid for eid in trainval_eids if eid not in val_eid_set]
    actual_train_eids = _limit_episode_keys(
        actual_train_eids, train_fraction('reassemble'), cfg.split_seed,
        'reassemble:train', cfg.min_train_episodes_per_dataset,
        train_max_episodes('reassemble'))
    eval_eids = _limit_episode_keys(
        eval_eids, cfg.dataset_episode_fraction, cfg.split_seed,
        'reassemble:test', 1, cfg.max_eval_episodes_per_dataset)

    ds_reassemble_train = _build_reassemble_from_eids(
        cfg.reassemble_root, actual_train_eids, cfg.context_sec, cfg.context_sec)
    ds_reassemble_val   = _build_reassemble_from_eids(
        cfg.reassemble_root, val_eids, cfg.context_sec, cfg.context_sec)
    ds_reassemble_test  = _build_reassemble_from_eids(
        cfg.reassemble_root, eval_eids, cfg.context_sec, cfg.context_sec)

    overlap_tv = set(actual_train_eids) & set(val_eids)
    if overlap_tv:
        raise RuntimeError(f'reassemble: train/val overlap: {sorted(overlap_tv)[:5]}')
    overlap_te = set(eval_eids) & set(trainval_eids)
    if overlap_te:
        raise RuntimeError(f'reassemble: eval/train overlap: {sorted(overlap_te)[:5]}')

    print(f'Reassemble train: {len(ds_reassemble_train)} windows ({len(actual_train_eids)} ep)')
    print(f'Reassemble val  : {len(ds_reassemble_val)} windows ({len(val_eids)} ep)')
    print(f'Reassemble eval : {len(ds_reassemble_test)} windows ({len(eval_eids)} ep) '
          f'(train_ratio={reassemble_train_ratio:.3f})')

    train_datasets   = {'reassemble': ds_reassemble_train}
    val_datasets     = {'reassemble': ds_reassemble_val}
    test_id_datasets = {'reassemble': ds_reassemble_test}
    ood_datasets     = {}

    # ── HDF5 collection 데이터셋 ─────────────────────────────────
    for name, path_attr, loader_fn, hz, default_train_ratio in _HDF5_REGISTRY:
        path = getattr(cfg, path_attr)
        if not os.path.exists(path):
            print(f'[skip] {name}: {path}')
            continue

        train_ratio = split_train_ratio(name, default_train_ratio)
        ctx_sec, stride_sec = cfg.dataset_window_sec.get(name, (10.0, 10.0))
        kw = dict(h5_path=path, loader_fn=loader_fn, hz=hz,
                  context_sec=ctx_sec, stride_sec=stride_sec,
                  train_ratio=train_ratio,
                  val_episodes=val_n, split_seed=cfg.split_seed,
                  dataset_name=name)

        train_datasets[name] = HDF5CollectionDataset(
            **kw, split='train',
            episode_fraction=train_fraction(name),
            min_episodes=cfg.min_train_episodes_per_dataset,
            max_episodes=train_max_episodes(name))
        val_datasets[name]   = HDF5CollectionDataset(
            **kw, split='val', episode_fraction=1.0,
            min_episodes=1, max_episodes=val_n)
        overlap = set(train_datasets[name].episode_keys) & set(val_datasets[name].episode_keys)
        if overlap:
            raise RuntimeError(f'{name}: train/val episode overlap detected: {sorted(overlap)[:5]}')

        # test_id: train_ratio < 1.0 인 경우만 생성
        if train_ratio < 1.0:
            test_id_datasets[name] = HDF5CollectionDataset(
                **kw, split='test',
                episode_fraction=cfg.dataset_episode_fraction,
                min_episodes=1, max_episodes=cfg.max_eval_episodes_per_dataset)

    # ── Delta Assembly: 전체 train 활용 (OOD eval 제외) ──────────
    delta_ctx_sec, delta_stride_sec = cfg.dataset_window_sec.get('delta', (1.0, 1.0))

    # train_ratio=1.0 → 전체 에피소드 사용, label 제거
    ds_delta_train = build_delta_dataset(
        cfg.delta_csv, context_sec=delta_ctx_sec,
        stride_sec=delta_stride_sec, split='train',
        train_ratio=1.0,
        episode_fraction=train_fraction('delta'),
        min_episodes=cfg.min_train_episodes_per_dataset,
        max_episodes=train_max_episodes('delta'),
        split_seed=cfg.split_seed,
    )
    ds_delta_train.samples = [(v, t0) for v, t0, *_ in ds_delta_train.samples]
    train_datasets['delta'] = ds_delta_train

    return {
        'train':    train_datasets,
        'val':      val_datasets,
        'test_id':  test_id_datasets,
        'test_ood': ood_datasets,
    }
