from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Config:
    # ── Reassemble (개별 .h5 파일, 직접 수집) ────────────────────
    reassemble_root : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/reassemble'
    delta_csv       : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/delta_assembly/ForceTorqueTimeSeries.csv'
    checkpoint_path : str = 'weights/checkpoint.pt'

    # ── HDF5 collection 데이터셋 경로 ────────────────────────────
    rt1_path           : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/rt1_robot/rt1_final_collection.h5'
    roboturk_path      : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/roboturk/roboturk_collection.h5'
    jaco_path          : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/jaco_play/jaco_play_collection.h5'
    taco_path          : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/taco_play/taco_play_collection.h5'
    cable_routing_path : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/berkeley_cable_routing/berkeley_cable_routing_collection.h5'
    bridge_path        : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/bridge/bridge_collection.h5'
    qtopt_path         : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/qt_opt/qtopt_collection.h5'
    nyu_vinn_path      : str = '/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/nyu_vinn/nyu_vinn_collection.h5'

    # ── Multi-Patch ──────────────────────────────────────────────
    hz_patch_ranges : list = field(default_factory=lambda: [
        (1,    50,   8),
        (51,   200,  16),
        (201,  500,  32),
        (501,  1000, 64),
        (1001, None, 128),
    ])
    n_patches_max : int   = 256     # predict() context 상한 (훈련은 T//ps로 자동 결정)
    context_sec   : float = 16.384  # Reassemble 전용 (RobotDataset, 타임스탬프 기반)

    # ── HDF5 데이터셋 윈도우 설정 (단위: seconds) ──────────────────
    # - context_sec : 윈도우 길이(초). Hz와 무관하므로 mixed-Hz 에피소드도 안전.
    #                 각 채널은 slice_by_time으로 자기 Hz에 맞는 샘플 수를 가져옴.
    # - stride_sec  : 슬라이딩 간격. = context_sec 이면 non-overlapping.
    # - 미지정 시 기본값: (10.0, 10.0)  — register_datasets에서 적용
    # - 에피소드가 context_sec보다 짧으면 전체 사용 + edge padding
    # - reassemble은 RobotDataset 전용이므로 여기 포함하지 않음
    # - 실측 episode duration 및 패치 수 (patches = context_sec×hz // ps):
    #     rt1 (3Hz,  ps=8): median=13s → 10s→30tp→ 3 patches
    #     roboturk (10Hz, ps=8): median=8.1s → 10s→100tp→12 patches
    #     jaco_play (10Hz, ps=8): median=6.8s → 12 patches
    #     taco_play (15Hz, ps=8): 고정 4.4s  → 10s→150tp→18 patches (ep 66tp→padding)
    #     cable_routing (10Hz, ps=8): median=2.2s → 12 patches
    #     bridge (5Hz, ps=8): median=6.8s → 10s→50tp→6 patches
    #     qt_opt (10Hz, ps=8): max=2.4s   → 12 patches (ep~24tp→padding)
    #     nyu_vinn (3Hz, ps=8): median=12.3s → 3 patches
    #     delta (1000Hz, ps=64): 고정 1.0s  → 1000tp→15 patches ← 명시 override
    dataset_window_sec: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        # name  : (context_sec, stride_sec)  — default: (10.0, 10.0)
        'delta' : (1.0, 1.0),   # 1s @ 1000Hz → 1000tp → 15 patches (ps=64)
    })

    @property
    def patch_sizes(self) -> List[int]:
        return list(set(r[2] for r in self.hz_patch_ranges))

    # ── 모델 ────────────────────────────────────────────────────
    d_model           : int   = 256
    n_heads           : int   = 8
    # n_layers          : int   = 12  # 기존: T T S x 4
    n_layers          : int   = 9   # T T S x 3
    ffn_dim           : int   = 1024
    dropout           : float = 0.1
    time_spatial_ratio: int   = 2

    # ── 정규화 ───────────────────────────────────────────────────
    # Moirai PackedStdScaler처럼 variance에 더하는 scale floor.
    # flat context에서는 std가 sqrt(revin_minimum_scale) 이상으로 유지된다.
    revin_minimum_scale: float = 0.1

    # ── 마스킹 ───────────────────────────────────────────────────
    mask_ratio          : float = 0.35  # 최대 horizon 비율 (마지막 35% 마스킹)
    horizon_min_ratio   : float = 0.10  # 최소 horizon 비율 (배치마다 랜덤 샘플링)
    context_mask_ratio  : float = 0.05  # 컨텍스트 구간 내 채널별 랜덤 패치 마스킹 비율
    eval_horizon_ratios : Tuple[float, ...] = (0.15, 0.25, 0.35)  # val/test horizon 평균 평가

    # ── Attention ────────────────────────────────────────────────
    causal : bool = True  # 시간 축 attention 단방향 (과거만 참조)

    # ── 학습 ────────────────────────────────────────────────────
    batch_size   : int   = 8
    shuffle_episodes: bool = True   # train episode 순서 shuffle
    shuffle_windows : bool = True   # episode 내부 window 순서 shuffle
    lr           : float = 1e-4
    weight_decay : float = 1e-2
    warmup_steps : int   = 500
    max_steps    : int   = 20_000  # fallback when max_epochs is None
    max_epochs   : Optional[int] = None
    grad_clip    : float = 1.0
    val_episodes_per_dataset : int = 3  # dataset별 validation holdout episode 수
    split_seed               : int = 42 # train/val episode 분리용 seed
    n_eval_episodes          : int = 5  # standalone reassemble eval script에서 test_split 마지막 N개 평가
    train_ratio_by_dataset   : Dict[str, float] = field(default_factory=lambda: {
        'reassemble': 0.95,
    })  # train+val / total episode split. ratio<1.0이면 뒤쪽 episode는 test_id.
    dataset_episode_fraction : float = 1.0  # toy_modeling: dataset별 episode 사용 비율
    min_train_episodes_per_dataset : int = 1
    max_train_episodes_per_dataset : Optional[int] = None
    train_episode_fraction_by_dataset : Dict[str, float] = field(default_factory=dict)
    max_train_episodes_by_dataset     : Dict[str, int] = field(default_factory=dict)
    max_eval_episodes_per_dataset  : Optional[int] = None
    log_every     : int = 50
    val_every     : int = 2000
    n_distribution_samples : int = 500
    val_eval_runs          : int = 1    # 학습 중 validation 반복 횟수. 최종 평가는 필요 시 3~5로 올린다.
    val_random_n_patches   : bool = False  # False면 T//patch_size의 고정 최대 non-overlap patch 수 사용
    val_n_patches_max      : Optional[int] = 64  # 긴 high-Hz validation window의 patch 수 cap
    val_fast_metrics       : bool = True  # 학습 중 val은 sampling 기반 median/PI/CRPS 생략
    val_num_workers        : int = 0
    balance_loss_weight : float = 0.1

    # ── Latent Dynamics Loss ──────────────────────────────────
    # physics_loss_type: 사용할 physics loss 클래스 선택
    #   'exact'  : ExactLagrangian  — p = ∂L/∂q_dot, 2차 미분, 엄밀한 EL
    #   'latent' : LatentSecondOrderDynamics — v = encoded[128:], L_kin + L_dyn
    #   'none'   : physics loss 없음
    physics_loss_type : str   = 'latent'
    kin_weight        : float = 0.01   # L_kin 가중치 (latent dynamics 전용)
    lag_weight        : float = 0.001  # L_dyn 가중치
    lag_warmup_steps  : int   = 1000   # 선형 warmup: 0 → weight

    # ── 로깅 ────────────────────────────────────────────────────
    use_wandb : bool = False
    wandb_entity : str = 'skkujiwon-sungkyunkwan-university'
    wandb_project : str = 'robot-tsfm'
    wandb_run_name : Optional[str] = None
    wandb_tags : Tuple[str, ...] = ()
    distribution_components : Tuple[str, ...] = ('A', 'B', 'C', 'D')
    distribution_head : str = 'MDN-4: 4 Normal components with independent scales + balance loss'
