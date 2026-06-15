# %%
from typing import List

import h5py
import numpy as np
import pandas as pd

from .variates import Variate

"""
전체 길이의 ep의 각 channel 별 Variate를 반환하는 로더 모음.
한번에 한 episode씩 로드하는 형태로, Dataset 객체에서 내부적으로 호출되어 사용됨.
이후 dataset에서 context_sec 길이로 window slicing → 모델 입력 형태로 변환.

예시) 

episode 1(전체 길이)
├─ q1 전체 시계열      -> Variate(channel='q1')
├─ q2 전체 시계열      -> Variate(channel='q2')
├─ force_x 전체 시계열 -> Variate(channel='ft_fx')
├─ force_y 전체 시계열 -> Variate(channel='ft_fy')
└─ ...

[
    Variate(data=q1_all_time, channel='q1', hz=1000),
    Variate(data=q2_all_time, channel='q2', hz=1000),
    Variate(data=fx_all_time, channel='ft_fx', hz=1000),
    Variate(data=ee_x_all_time, channel='ee_x', hz=500),
]
"""

def load_reassemble_episode(h5_path: str) -> List[Variate]:
    """Reassemble 에피소드 → 전체 채널 List[Variate]."""
    # timestamps 있는 1000Hz 계열
    HZ_1K = [
        ('joint_positions',   ['q1','q2','q3','q4','q5','q6','q7']),
        ('joint_velocities',  ['dq1','dq2','dq3','dq4','dq5','dq6','dq7']),
        ('joint_efforts',     ['tau1','tau2','tau3','tau4','tau5','tau6','tau7']),
        ('measured_force',    ['ft_fx','ft_fy','ft_fz']),
        ('measured_torque',   ['ft_tx','ft_ty','ft_tz']),
        ('gripper_positions', ['grip_l','grip_r']),
        ('gripper_efforts',   ['grip_eff_l','grip_eff_r']),
        ('gripper_velocities',['grip_vel_l','grip_vel_r']),
    ]
    # timestamps 있는 500Hz 계열 (원본 형태 그대로 — 추론 시 포맷 독립성 유지)
    HZ_500 = [
        ('pose',              ['ee_x','ee_y','ee_z','ee_qx','ee_qy','ee_qz','ee_qw']),
        ('velocity',          ['v_x','v_y','v_z','w_x','w_y','w_z']),
        ('compensated_base_force',  ['cbf_x','cbf_y','cbf_z']),
        ('compensated_base_torque', ['cbt_x','cbt_y','cbt_z']),
    ]

    variates = []
    with h5py.File(h5_path, 'r') as f:
        rs, ts = f['robot_state'], f['timestamps']
        for key, channels in HZ_1K:
            if key in rs and key in ts:
                data = rs[key][:].astype(np.float32)
                timestamps = ts[key][:]
                for i, ch in enumerate(channels):
                    # hz=1000 명시: 슬라이싱 후 effective_hz가 달라지는 것을 방지
                    variates.append(Variate(data[:, i], ch, hz=1000, timestamps=timestamps.copy()))
        for key, channels in HZ_500:
            if key in rs and key in ts:
                data = rs[key][:].astype(np.float32)
                timestamps = ts[key][:]
                for i, ch in enumerate(channels):
                    variates.append(Variate(data[:, i], ch, hz=500, timestamps=timestamps.copy()))

    t0 = max(v.timestamps[0] for v in variates)
    t1 = min(v.timestamps[-1] for v in variates)
    return [v.slice_by_time(t0, t1) for v in variates]
# %%

def load_delta_episodes(csv_path: str, min_duration: float = 1.0):
    SIGNAL_COLS = ['Force_x','Force_y','Force_z','Torque_x','Torque_y','Torque_z']
    CHANNELS    = ['ft_fx','ft_fy','ft_fz','ft_tx','ft_ty','ft_tz']
    df, episodes = pd.read_csv(csv_path), []
    for _, gdf in df.groupby('idx'):
        variates = [
            Variate(gdf[col].values.astype(np.float32), ch, hz=250)
            for col, ch in zip(SIGNAL_COLS, CHANNELS)
        ]
        dur = len(variates[0].data) / 250
        if dur >= min_duration: # 최소 길이 이상인 경우에만 에피소드로 포함
            episodes.append((variates, bool(gdf['label'].iloc[0]))) # 작업 성공 여부도 함께 반환
    print(f'Delta: {len(episodes)} episodes (min_duration={min_duration:.2f}s)')
    return episodes

################# OXE Datasets #################

def _load_action(f, ep_key: str, key: str) -> np.ndarray:
    """action/ 또는 observation/ 에서 배열 로드. 1D → (T,1) 변환."""
    for group in ('action', 'observation'):
        path = f'{ep_key}/{group}/{key}'
        if path in f:
            d = f[path][:].astype(np.float32)
            return d[:, None] if d.ndim == 1 else d
    raise KeyError(f'{key} not found in {ep_key}')


def load_rt1_episode(h5_path: str, ep_key: str) -> List[Variate]:
    """RT-1 Robot, 3Hz."""
    HZ = 3
    with h5py.File(h5_path, 'r') as f:
        arm    = _load_action(f, ep_key, 'arm_action')   # (T, 6)
        base   = _load_action(f, ep_key, 'base')          # (T, 3)
        gripper = _load_action(f, ep_key, 'gripper')      # (T, 1)
    return (
        [Variate(arm[:, i],     f'arm_{i}',  hz=HZ) for i in range(arm.shape[1])] +
        [Variate(base[:, i],    f'base_{i}', hz=HZ) for i in range(base.shape[1])] +
        [Variate(gripper[:, 0], 'gripper',   hz=HZ)]
    )


def load_roboturk_episode(h5_path: str, ep_key: str) -> List[Variate]:
    """Roboturk, 10Hz."""
    HZ = 10
    with h5py.File(h5_path, 'r') as f:
        grip  = _load_action(f, ep_key, 'gripper_closedness_action')  # (T, 1)
        rot   = _load_action(f, ep_key, 'rotation_delta')              # (T, 3)
        world = _load_action(f, ep_key, 'world_vector')                # (T, 3)
    return (
        [Variate(grip[:, 0],  'gripper',      hz=HZ)] +
        [Variate(rot[:, i],   f'rot_{i}',     hz=HZ) for i in range(rot.shape[1])] +
        [Variate(world[:, i], f'world_{i}',   hz=HZ) for i in range(world.shape[1])]
    )


def load_jaco_episode(h5_path: str, ep_key: str) -> List[Variate]:
    """USC Jaco Play, 10Hz."""
    HZ = 10
    with h5py.File(h5_path, 'r') as f:
        grip   = _load_action(f, ep_key, 'gripper_closedness_action')      # (T, 1)
        world  = _load_action(f, ep_key, 'world_vector')                    # (T, 3)
        ee_pos = _load_action(f, ep_key, 'end_effector_cartesian_pos')     # (T, 7)
        ee_vel = _load_action(f, ep_key, 'end_effector_cartesian_velocity') # (T, 6)
        joints = _load_action(f, ep_key, 'joint_pos')                       # (T, 8)
    return (
        [Variate(grip[:, 0],   'gripper',     hz=HZ)] +
        [Variate(world[:, i],  f'world_{i}',  hz=HZ) for i in range(world.shape[1])] +
        [Variate(ee_pos[:, i], f'ee_{i}',     hz=HZ) for i in range(ee_pos.shape[1])] +
        [Variate(ee_vel[:, i], f'ee_vel_{i}', hz=HZ) for i in range(ee_vel.shape[1])] +
        [Variate(joints[:, i], f'joint_{i}',  hz=HZ) for i in range(joints.shape[1])]
    )


def load_taco_episode(h5_path: str, ep_key: str) -> List[Variate]:
    """Freiburg Franka Play (Taco), 15Hz."""
    HZ = 15
    # robot_obs: EE_pos(3), EE_ori_euler(3), grip_width(1), joint_pos(7), grip_action(1)
    ROBOT_OBS_NAMES = (
        ['ee_x','ee_y','ee_z', 'ee_rx','ee_ry','ee_rz',
         'grip_width'] +
        [f'joint_{i}' for i in range(7)] +
        ['grip_action']
    )
    ACTION_NAMES = ['act_dx','act_dy','act_dz','act_drx','act_dry','act_drz','act_grip']
    with h5py.File(h5_path, 'r') as f:
        actions   = _load_action(f, ep_key, 'actions')     # (T, 7)
        robot_obs = _load_action(f, ep_key, 'robot_obs')   # (T, 15)
    return (
        [Variate(actions[:, i],   ACTION_NAMES[i],    hz=HZ) for i in range(actions.shape[1])] +
        [Variate(robot_obs[:, i], ROBOT_OBS_NAMES[i], hz=HZ) for i in range(robot_obs.shape[1])]
    )


def load_cable_routing_episode(h5_path: str, ep_key: str) -> List[Variate]:
    """Berkeley Cable Routing, 10Hz."""
    HZ = 10
    with h5py.File(h5_path, 'r') as f:
        rot         = _load_action(f, ep_key, 'rotation_delta')  # (T, 3)
        world       = _load_action(f, ep_key, 'world_vector')    # (T, 3)
        robot_state = _load_action(f, ep_key, 'robot_state')     # (T, 7) pos+quat
    return (
        [Variate(rot[:, i],         f'rot_{i}',   hz=HZ) for i in range(rot.shape[1])] +
        [Variate(world[:, i],       f'world_{i}', hz=HZ) for i in range(world.shape[1])] +
        [Variate(robot_state[:, i], f'ee_{i}',    hz=HZ) for i in range(robot_state.shape[1])]
    )


def load_bridge_episode(h5_path: str, ep_key: str) -> List[Variate]:
    """Berkeley Bridge, 5Hz."""
    HZ = 5
    with h5py.File(h5_path, 'r') as f:
        grip  = _load_action(f, ep_key, 'open_gripper')    # (T, 1) bool
        rot   = _load_action(f, ep_key, 'rotation_delta')  # (T, 3)
        world = _load_action(f, ep_key, 'world_vector')    # (T, 3)
    return (
        [Variate(grip[:, 0],  'gripper',     hz=HZ)] +
        [Variate(rot[:, i],   f'rot_{i}',   hz=HZ) for i in range(rot.shape[1])] +
        [Variate(world[:, i], f'world_{i}', hz=HZ) for i in range(world.shape[1])]
    )


def load_qtopt_episode(h5_path: str, ep_key: str) -> List[Variate]:
    """QT-Opt, 10Hz."""
    HZ = 10
    with h5py.File(h5_path, 'r') as f:
        base_disp = _load_action(f, ep_key, 'base_displacement_vector')             # (T, 2)
        base_rot  = _load_action(f, ep_key, 'base_displacement_vertical_rotation')  # (T, 1)
        gripper   = _load_action(f, ep_key, 'gripper_closedness_action')            # (T, 1)
        rot       = _load_action(f, ep_key, 'rotation_delta')                       # (T, 3)
        world     = _load_action(f, ep_key, 'world_vector')                         # (T, 3)
    return (
        [Variate(base_disp[:, i], f'base_disp_{i}', hz=HZ) for i in range(base_disp.shape[1])] +
        [Variate(base_rot[:, 0],  'base_rot',        hz=HZ)] +
        [Variate(gripper[:, 0],   'gripper',          hz=HZ)] +
        [Variate(rot[:, i],       f'rot_{i}',         hz=HZ) for i in range(rot.shape[1])] +
        [Variate(world[:, i],     f'world_{i}',       hz=HZ) for i in range(world.shape[1])]
    )


def load_nyu_vinn_episode(h5_path: str, ep_key: str) -> List[Variate]:
    """NYU VINN, 3Hz."""
    HZ = 3
    with h5py.File(h5_path, 'r') as f:
        grip  = _load_action(f, ep_key, 'gripper_closedness_action')  # (T, 1)
        rot   = _load_action(f, ep_key, 'rotation_delta')              # (T, 3)
        world = _load_action(f, ep_key, 'world_vector')               # (T, 3)
    return (
        [Variate(grip[:, 0],  'gripper',     hz=HZ)] +
        [Variate(rot[:, i],   f'rot_{i}',   hz=HZ) for i in range(rot.shape[1])] +
        [Variate(world[:, i], f'world_{i}', hz=HZ) for i in range(world.shape[1])]
    )
