import os

from ..config import Config


PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENT_NAME = 'mdn4_pinn'
WEIGHTS_DIR = os.path.join(PACKAGE_DIR, 'weights', EXPERIMENT_NAME)


cfg = Config(
    reassemble_root='/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/reassemble',
    delta_csv='/home/crois/CROIS_AIHC/industrial_foundation_model/data/robot/delta_assembly/ForceTorqueTimeSeries.csv',
    checkpoint_path=os.path.join(WEIGHTS_DIR, 'best.pt'),

    d_model=256,
    n_heads=8,
    n_layers=9,
    ffn_dim=1024,
    hz_patch_ranges=[
        (1,    50,   4),
        (51,   200,  16),
        (201,  500,  32),
        (501,  1000, 64),
        (1001, None, 128),
    ],

    batch_size=4,
    shuffle_episodes=True,
    shuffle_windows=False,
    lr=1e-4,
    max_steps=300,
    max_epochs=50,
    warmup_steps=1000,
    val_episodes_per_dataset=1,
    split_seed=42,
    eval_horizon_ratios=(0.25,),

    dataset_episode_fraction=1.0,
    min_train_episodes_per_dataset=1,
    max_train_episodes_per_dataset=None,
    train_episode_fraction_by_dataset={
        'reassemble': 2_771 / 2_771,
        'rt1': 105_606 / 105_606,
        'roboturk': 700 / 1_844,
        'jaco_play': 975 / 975,
        'taco_play': 3_241 / 3_241,
        'cable_routing': 1_481 / 1_481,
        'bridge': 25_459 / 25_459,
        'qt_opt': 551_369 / 551_369,
        'nyu_vinn': 537 / 537,
        'delta': 1.0,
    },
    max_train_episodes_by_dataset={},
    max_eval_episodes_per_dataset=1,

    log_every=10,
    val_every=2000,
    n_distribution_samples=100,
    val_eval_runs=1,
    val_random_n_patches=False,
    val_n_patches_max=64,
    val_fast_metrics=True,
    val_num_workers=0,
    balance_loss_weight=0.1,

    physics_loss_type='latent',   # 'exact' | 'latent' | 'none'
    kin_weight=0.5,
    lag_weight=0.1,
    lag_warmup_steps=1000,

    use_wandb=True,
    wandb_project='robot-tsfm',
    wandb_run_name='robot-tsfm-mdn4-latent-dynamics',
    wandb_tags=('toy', 'ddp', 'all-datasets', 'episode-subset', 'mdn4', 'latent-dynamics'),
    distribution_components=('A', 'B', 'C', 'D'),
    distribution_head='MDN-4 + latent q/v second-order dynamics auxiliary loss (L_kin + L_dyn)',
)


dataset_weights = {
    'reassemble': 1.0,
    'rt1': 1.0,
    'roboturk': 1.0,
    'jaco_play': 0.7,
    'taco_play': 1.0,
    'cable_routing': 0.9,
    'bridge': 1.0,
    'qt_opt': 0.3,
    'nyu_vinn': 0.1,
    'delta': 0.25,
}
