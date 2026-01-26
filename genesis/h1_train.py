#!/usr/bin/env python

import os
import genesis as gs
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import xml.etree.ElementTree as ET

# ===============================
# 設定項目 (Source Code 2ベース + PPO設定)
# ===============================
USE_GPU = True
SHOW_VIEWER = True  # 学習時はFalse推奨（高速化のため）。確認時はTrue

# パス設定
URDF_PATH = r"/mnt/e/Document/SELEN/unitree_ros/robots/h1_2_description/h1_2.urdf"
DATA_DIR = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder"

# データ読み込み設定
EPISODE_RANGE = (0, 50)
FRAME_RANGE = 60
TASK_IDX = 0

# --- PPO ハイパーパラメータ ---
MAX_ITERATIONS = 300000
STEPS_PER_EPISODE = 60       
NUM_EPISODES_PER_UPDATE = 10 # バッチサイズ確保のため
MINIBATCH_SIZE = 128
PPO_EPOCHS = 5
CLIP_PARAM = 0.2
ENTROPY_COEF = 0.01
VALUE_LOSS_COEF = 0.5
LEARNING_RATE = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95

# --- アクション・報酬設定 ---
ACTION_SCALE = 0.1           # AIが補正できる最大幅 (ラジアン)
REWARD_SHARPNESS = 5.0       # 報酬の敏感度

# --- ロボット・カメラ設定 (Source Code 2から) ---
CAMERA_PITCH_DEGREE = 25.0
HEAD_OFFSET_FROM_TORSO = np.array([0.10, 0.0, 0.70])
AXIS_CORRECTION = np.array([[0,0,1], [-1,0,0], [0,-1,0]], dtype=np.float32)
HAND_OFFSET_YAW = 0
HAND_OFFSET_PITCH = 0 

# --- ロボット関節定義 ---
ARM_FIXED_JOINT_NAMES = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"
]
WRIST_JOINT_NAMES = [
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
]
HAND_JOINT_NAMES = [
    "R_thumb_proximal_yaw_joint", "R_thumb_proximal_pitch_joint",
    "R_index_proximal_joint", "R_middle_proximal_joint",
    "R_ring_proximal_joint", "R_pinky_proximal_joint"
]

# 自然な姿勢
NATURAL_POSE_CONFIG = {
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.2, 
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.0,           
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0
}

# HaMeR 手骨格定義 (FK用)
SKELETON_OFFSETS = np.array([
    [0.000000, 0.000000, 0.000000], [-0.024090, -0.015522, 0.025813], [-0.019633, 0.000891, 0.023700], 
    [-0.022218, -0.005433, 0.014524], [-0.026014, -0.002678, 0.023882], [-0.088097, -0.005200, 0.020686], 
    [-0.032679, 0.004009, 0.002217], [-0.022156, -0.001298, -0.000114], [-0.025482, 0.001184, -0.000501], 
    [-0.094660, -0.001479, -0.003358], [-0.031183, 0.001861, -0.005595], [-0.022905, -0.001252, -0.003945], 
    [-0.025692, 0.003847, -0.004136], [-0.081736, -0.003957, -0.026673], [-0.028314, 0.002067, -0.005099], 
    [-0.023521, -0.001688, -0.007634], [-0.024436, 0.003859, -0.007340], [-0.068787, -0.009940, -0.043209], 
    [-0.017014, 0.000062, -0.012499], [-0.015867, -0.000691, -0.010332], [-0.017093, 0.001549, -0.010315],
], dtype=np.float32)

SKELETON_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]

# ===============================
# ユーティリティ関数
# ===============================
def quat_to_rotmat(quat):
    w, x, y, z = quat
    return np.array([
        [1 - 2*y*y - 2*z*z,    2*x*y - 2*z*w,    2*x*z + 2*y*w],
        [   2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z,    2*y*z - 2*x*w],
        [   2*x*z - 2*y*w,    2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ], dtype=np.float32)

def rotmat_to_quat(R):
    tr = R[0,0] + R[1,1] + R[2,2]
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2; w = 0.25 * S
        x = (R[2,1] - R[1,2]) / S; y = (R[0,2] - R[2,0]) / S; z = (R[1,0] - R[0,1]) / S
    elif (R[0,0] > R[1,1]) and (R[0,0] > R[2,2]):
        S = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2; w = (R[2,1] - R[1,2]) / S
        x = 0.25 * S; y = (R[0,1] + R[1,0]) / S; z = (R[0,2] + R[2,0]) / S
    elif (R[1,1] > R[2,2]):
        S = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2; w = (R[0,2] - R[2,0]) / S
        x = (R[0,1] + R[1,0]) / S; y = 0.25 * S; z = (R[1,2] + R[2,1]) / S
    else:
        S = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2; w = (R[1,0] - R[0,1]) / S
        x = (R[0,2] + R[2,0]) / S; y = (R[1,2] + R[2,1]) / S; z = 0.25 * S
    return np.array([w, x, y, z], dtype=np.float32)

def rotmat_to_euler_deg(R):
    R = np.atleast_2d(R)
    sy = float(np.sqrt(float(R[0,0])**2 + float(R[1,0])**2))
    singular = sy < 1e-6
    if not singular:
        x = float(np.arctan2(float(R[2,1]), float(R[2,2])))
        y = float(np.arctan2(float(-R[2,0]), sy))
        z = float(np.arctan2(float(R[1,0]), float(R[0,0])))
    else:
        x = float(np.arctan2(float(-R[1,2]), float(R[1,1])))
        y = float(np.arctan2(float(-R[2,0]), sy))
        z = 0.0
    return np.array([np.degrees(x), np.degrees(y), np.degrees(z)], dtype=np.float32)

def hamer_forward_kinematics(wrist_pos, wrist_orient, hand_pose):
    keypoints = []
    # MANO -> OpenPose Mapping
    rot_map = [-1, 12, 13, 14, -1, 0, 1, 2, -1, 3, 4, 5, -1, 9, 10, 11, -1, 6, 7, 8, -1]
    kp_pos = [None] * 21; kp_rot = [None] * 21
    
    for i in range(21):
        parent = SKELETON_PARENTS[i]
        rot_idx = rot_map[i]
        local_rot = hand_pose[rot_idx] if (rot_idx != -1 and rot_idx < hand_pose.shape[0]) else np.eye(3, dtype=np.float32)
        
        if parent == -1:
            kp_pos[i] = wrist_pos.copy(); kp_rot[i] = wrist_orient.copy()
        else:
            parent_pos = kp_pos[parent]; parent_rot = kp_rot[parent]
            kp_pos[i] = parent_pos + parent_rot @ SKELETON_OFFSETS[i]
            kp_rot[i] = parent_rot @ local_rot if (rot_idx != -1 and rot_idx < hand_pose.shape[0]) else parent_rot.copy()
    return np.array(kp_pos, dtype=np.float32)

def hamer_finger_rot_to_h1_hand_angles(finger_rot):
    hand_angles = np.zeros(6, dtype=np.float32)
    if finger_rot.shape[0] > 0: hand_angles[2] = np.radians(rotmat_to_euler_deg(finger_rot[0])[2])
    if finger_rot.shape[0] > 3: hand_angles[3] = np.radians(rotmat_to_euler_deg(finger_rot[3])[2])
    if finger_rot.shape[0] > 6: hand_angles[4] = np.radians(rotmat_to_euler_deg(finger_rot[6])[2])
    if finger_rot.shape[0] > 9: hand_angles[5] = np.radians(rotmat_to_euler_deg(finger_rot[9])[2])
    if finger_rot.shape[0] > 12:
        thumb_euler = rotmat_to_euler_deg(finger_rot[12])
        hand_angles[0] = np.radians(thumb_euler[2]) 
        hand_angles[1] = np.radians(thumb_euler[0]) 
    return hand_angles

def euler_to_rotmat(r, p, y):
    rx, ry, rz = np.deg2rad(r), np.deg2rad(p), np.deg2rad(y)
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    return Rz @ Ry @ Rx

def create_fixed_urdf_temp(path):
    if not os.path.exists(path): raise FileNotFoundError(path)
    tree = ET.parse(path); root = tree.getroot(); mod = False; c = 0
    for m in root.iter('material'):
        if 'name' not in m.attrib: m.set('name', f"mat_{c}"); c+=1; mod=True
    if not mod: return path, False
    t_path = os.path.join(os.path.dirname(path), "h1_2_temp_autofix.urdf")
    tree.write(t_path, encoding='utf-8', xml_declaration=True)
    return t_path, True

# ===============================
# データローダー (Source Code 2と同じ)
# ===============================
class MultiEpisodeLoader:
    def __init__(self, data_dir, ep_range, frame_limit, task_idx=0):
        self.data_buffer = []
        print(f"Loading episodes {ep_range[0]} to {ep_range[1]} from {data_dir}...")
        for ep_num in range(ep_range[0], ep_range[1] + 1):
            filename = f"episode_{ep_num:03d}.npz"
            path = os.path.join(data_dir, filename)
            if not os.path.exists(path): continue
            try:
                data = np.load(path)
                lm_all = data["landmarks_3d"][task_idx]
                if lm_all.shape[0] == 0: continue
                
                if "global_orient" in data: quat_all = data["global_orient"][task_idx]
                elif "root_quat" in data: quat_all = data["root_quat"][task_idx]
                else: quat_all = np.array([[1,0,0,0]] * lm_all.shape[0])
                
                wrist_orient_all = data.get("wrist_orient", None)
                if wrist_orient_all is not None: wrist_orient_all = wrist_orient_all[task_idx]

                wrist_pos_all = data.get("wrist_pos", None)
                if wrist_pos_all is not None: wrist_pos_all = wrist_pos_all[task_idx]
                
                finger_rot_all = data.get("finger_rot", None)
                if finger_rot_all is not None: finger_rot_all = finger_rot_all[task_idx]
                
                limit = min(lm_all.shape[0], frame_limit)
                for i in range(limit):
                    right_hand = lm_all[i][1] 
                    if np.allclose(right_hand, 0, atol=1e-5): continue
                    if np.isnan(right_hand).any(): continue
                    
                    item = {"lm": right_hand, "quat": quat_all[i]}
                    if wrist_orient_all is not None: item["wrist_orient"] = wrist_orient_all[i][1]
                    else: item["wrist_orient"] = np.eye(3, dtype=np.float32)

                    if wrist_pos_all is not None: item["wrist_pos"] = wrist_pos_all[i][1]
                    else: item["wrist_pos"] = None 
                    
                    if finger_rot_all is not None: item["finger_rot"] = finger_rot_all[i][1]
                    else: item["finger_rot"] = np.tile(np.eye(3, dtype=np.float32), (15, 1, 1))
                    
                    self.data_buffer.append(item)
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        
        self.n = len(self.data_buffer)
        print(f"Total VALID frames loaded: {self.n}")
        if self.n == 0: raise RuntimeError("No valid data loaded!")
        
        self.indices = np.arange(self.n)
        self.current_idx = 0
        self.shuffle_data()

    def shuffle_data(self):
        np.random.shuffle(self.indices)
        self.current_idx = 0

    def get_sample(self):
        if self.current_idx >= self.n: self.shuffle_data()
        data_idx = self.indices[self.current_idx]
        sample = self.data_buffer[data_idx]
        self.current_idx += 1
        return sample

# ===============================
# PPO 実装
# ===============================
class RolloutBuffer:
    def __init__(self):
        self.obs = []; self.actions = []; self.log_probs = []
        self.rewards = []; self.dones = []; self.values = []

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs.append(obs); self.actions.append(action)
        self.log_probs.append(log_prob); self.rewards.append(reward)
        self.dones.append(done); self.values.append(value)

    def clear(self):
        self.obs.clear(); self.actions.clear(); self.log_probs.clear()
        self.rewards.clear(); self.dones.clear(); self.values.clear()

class ActorCriticPPO(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_size=512):
        super(ActorCriticPPO, self).__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_size), nn.LayerNorm(hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.LayerNorm(hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, act_dim)
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_size), nn.LayerNorm(hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.LayerNorm(hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
    def get_action_and_value(self, obs, action=None):
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        dist = Normal(mean, std)
        if action is None: action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(obs)

class PPOAgent:
    def __init__(self, model, optimizer, device):
        self.model = model; self.optimizer = optimizer; self.device = device; self.buffer = RolloutBuffer()

    def step(self, obs):
        with torch.no_grad():
            action, log_prob, _, value = self.model.get_action_and_value(obs.unsqueeze(0))
        return action.squeeze(0), log_prob.squeeze(0), value.squeeze(0)

    def update(self):
        obs = torch.stack(self.buffer.obs).to(self.device)
        actions = torch.stack(self.buffer.actions).to(self.device)
        old_log_probs = torch.stack(self.buffer.log_probs).to(self.device)
        rewards = torch.tensor(self.buffer.rewards).to(self.device)
        dones = torch.tensor(self.buffer.dones).float().to(self.device)
        values = torch.stack(self.buffer.values).squeeze().to(self.device)
        
        advantages = []
        gae = 0
        with torch.no_grad():
            next_value = 0 
            for i in reversed(range(len(rewards))):
                mask = 1.0 - dones[i]
                delta = rewards[i] + GAMMA * next_value * mask - values[i]
                gae = delta + GAMMA * GAE_LAMBDA * mask * gae
                advantages.insert(0, gae)
                next_value = values[i]
        
        advantages = torch.tensor(advantages).to(self.device)
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        dataset_size = len(obs)
        indices = np.arange(dataset_size)
        total_loss = 0
        
        for _ in range(PPO_EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, MINIBATCH_SIZE):
                end = start + MINIBATCH_SIZE
                mb_idx = indices[start:end]
                _, new_log_probs, entropy, new_values = self.model.get_action_and_value(obs[mb_idx], actions[mb_idx])
                new_values = new_values.squeeze()
                ratio = (new_log_probs - old_log_probs[mb_idx]).exp()
                mb_adv = advantages[mb_idx]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - CLIP_PARAM, 1.0 + CLIP_PARAM) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((new_values - returns[mb_idx]) ** 2).mean()
                loss = policy_loss + VALUE_LOSS_COEF * value_loss - ENTROPY_COEF * entropy.mean()
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
                total_loss += loss.item()
        
        self.buffer.clear()
        return total_loss / (PPO_EPOCHS * (dataset_size // MINIBATCH_SIZE))

class RunningMeanStd:
    def __init__(self, shape, device):
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
        self.count = 1e-4
        self.device = device
    def update(self, x):
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        self.mean = new_mean; self.var = new_var; self.count = tot_count
    def normalize(self, x):
        return (x - self.mean) / (torch.sqrt(self.var) + 1e-8)

# ===============================
# 環境クラス (Residual Learning版)
# ===============================
class H1LearnEnv:
    def __init__(self, scene, robot, loader, dof_indices, markers, axis_markers, device, end_link):
        self.scene = scene
        self.robot = robot
        self.loader = loader
        
        self.fixed_arm_dofs = dof_indices["fixed_arm"]
        self.wrist_dofs     = dof_indices["wrist"]
        self.hand_dofs      = dof_indices["hand"]
        self.all_dofs       = self.fixed_arm_dofs + self.wrist_dofs + self.hand_dofs
        self.n_fixed, self.n_wrist, self.n_hand = len(self.fixed_arm_dofs), len(self.wrist_dofs), len(self.hand_dofs)
        
        self.device = device
        self.end_link = end_link
        self.markers = markers 
        self.axis_markers = axis_markers 

        # Obs: (qpos(ALL), qvel(ALL), target_pos_rel(3), target_quat_rel(4))
        # target_quat_relは現在の回転とターゲットの相対回転（内積など）
        self.num_dofs = len(self.all_dofs)
        self.obs_dim = (self.num_dofs * 2) + 3 + 4 
        
        # Act: 手首(3) + 手(6) = 9自由度
        self.act_dim = self.n_wrist + self.n_hand
        
        self.obs_normalizer = RunningMeanStd((self.obs_dim,), device)
        self.ik_rot_offset = euler_to_rotmat(180, 270, 0) # Source 2の設定

        # 自然な姿勢
        natural_pose_np = np.zeros(len(self.all_dofs), dtype=np.float32)
        for i, idx in enumerate(self.all_dofs):
            for j in self.robot.joints:
                if j.dof_idx_local == idx and j.name in NATURAL_POSE_CONFIG:
                    natural_pose_np[i] = NATURAL_POSE_CONFIG[j.name]
        self.natural_pose_tensor = torch.tensor(natural_pose_np, device=self.device)

    def get_world_transform(self):
        CAMERA_POS_WORLD = np.array([0.0, 0.0, 1.5])
        CAMERA_ROT_WORLD = euler_to_rotmat(0, 25, 0)
        return CAMERA_POS_WORLD, CAMERA_ROT_WORLD

    def compute_target_pos_and_rot(self, item):
        # Source Code 2のロジックをそのまま使用
        head_pos, head_rot = self.get_world_transform()
        wrist_pos_local = item["wrist_pos"]
        wrist_orient_local = item["wrist_orient"]
        hand_pose = item["finger_rot"]

        # FK for visualization (Green dots)
        hand_keypoints_camera_fk = hamer_forward_kinematics(wrist_pos_local, wrist_orient_local, hand_pose)
        all_lm_world_fk = []
        for kp in hand_keypoints_camera_fk:
            kp_corrected = kp @ AXIS_CORRECTION.T
            kp_world = kp_corrected @ head_rot.T + head_pos
            all_lm_world_fk.append(kp_world)
        target_pos_world = all_lm_world_fk[0] 

        # Vector based rotation calculation
        lm_raw = item["lm"]
        lm_world_raw = []
        for kp in lm_raw:
            kp_corrected = kp @ AXIS_CORRECTION.T
            kp_world = kp_corrected @ head_rot.T + head_pos
            lm_world_raw.append(kp_world)
        lm_world_raw = np.array(lm_world_raw, dtype=np.float32)

        p_wrist = lm_world_raw[0]
        p_index = lm_world_raw[5]
        p_middle = lm_world_raw[9]
        p_pinky = lm_world_raw[17]

        vec_forward = p_middle - p_wrist
        norm_forward = np.linalg.norm(vec_forward)
        y_axis = vec_forward / norm_forward if norm_forward >= 1e-6 else np.array([0,1,0], dtype=np.float32)
        
        vec_palm_width = p_pinky - p_index
        norm_width = np.linalg.norm(vec_palm_width)
        vec_palm_width = vec_palm_width / norm_width if norm_width >= 1e-6 else np.array([1,0,0], dtype=np.float32)

        z_axis = np.cross(vec_palm_width, y_axis)
        norm_z = np.linalg.norm(z_axis)
        z_axis = z_axis / norm_z if norm_z >= 1e-6 else np.array([0,0,1], dtype=np.float32)
        x_axis = np.cross(y_axis, z_axis)
        
        R_geometry = np.stack([x_axis, y_axis, z_axis], axis=1)
        R_target_final = R_geometry @ self.ik_rot_offset
        wrist_quat_world = rotmat_to_quat(R_target_final)
        debug_axis_quat = rotmat_to_quat(R_geometry)

        return np.array(all_lm_world_fk, dtype=np.float32), target_pos_world, wrist_quat_world, debug_axis_quat

    def solve_ik(self, target_pos, target_quat):
        # 修正版: リセットせず、現在位置から計算
        qpos_ik = self.robot.inverse_kinematics(
            link=self.end_link, pos=target_pos, quat=target_quat, rot_mask=[True, True, True]
        )
        if qpos_ik is not None: return qpos_ik[self.all_dofs]
        else: return self.robot.get_dofs_position(self.all_dofs)

    def reset(self):
        self.current_target_data = self.loader.get_sample()
        all_targets, wrist_pos, wrist_quat, debug_axis_quat = self.compute_target_pos_and_rot(self.current_target_data)
        
        self.cached_target_lm = torch.tensor(all_targets, device=self.device)
        self.target_wrist_pos = torch.tensor(wrist_pos, device=self.device, dtype=torch.float32)
        self.target_wrist_quat = wrist_quat # numpy array
        
        finger_rot_data = self.current_target_data["finger_rot"]
        self.hamer_hand_angles = hamer_finger_rot_to_h1_hand_angles(finger_rot_data)
        
        # Viewer更新
        if self.markers:
            for i, m in enumerate(self.markers):
                m.set_pos(all_targets[i])
        if self.axis_markers:
            self.axis_markers[0].set_pos(wrist_pos); self.axis_markers[0].set_quat(debug_axis_quat)
            self.axis_markers[1].set_pos(wrist_pos); self.axis_markers[1].set_quat(debug_axis_quat)
            self.axis_markers[2].set_pos(wrist_pos); self.axis_markers[2].set_quat(debug_axis_quat)

        # 初期姿勢へのIKとセット
        ik_qpos_full = self.solve_ik(wrist_pos, wrist_quat)
        
        # 初期状態に少しノイズを入れてロバスト性を上げる
        noise = torch.randn_like(ik_qpos_full) * 0.01
        self.robot.set_dofs_position(ik_qpos_full + noise, self.all_dofs)
        self.robot.set_dofs_velocity(torch.zeros(len(self.all_dofs), device=self.device), self.all_dofs)
        self.scene.step()
        
        return self.get_obs()

    def get_obs(self, normalize=True):
        qpos = self.robot.get_dofs_position(self.all_dofs)
        qvel = self.robot.get_dofs_velocity(self.all_dofs)
        
        curr_pos = self.end_link.get_pos()
        curr_quat = self.end_link.get_quat()
        
        # 相対位置
        rel_pos = self.target_wrist_pos - curr_pos
        
        # 相対回転 (簡易)
        target_q = torch.tensor(self.target_wrist_quat, device=self.device)
        rel_quat = target_q - curr_quat # 簡易差分 (本来は q * q_inv だがNNにはこれでも通る)
        
        raw_obs = torch.cat([qpos, qvel, rel_pos, rel_quat])
        
        if normalize:
            self.obs_normalizer.update(raw_obs.unsqueeze(0))
            return self.obs_normalizer.normalize(raw_obs)
        return raw_obs

    def step(self, action):
        # 1. IK計算 (現在位置から)
        target_arm_wrist_dofs = self.solve_ik(self.target_wrist_pos, self.target_wrist_quat)
        
        # 2. Residual Learning (IK結果 + AI補正)
        # actionは -1~1。これを ACTION_SCALE (例:0.1rad) にスケーリング
        correction = torch.clamp(action, -1.0, 1.0) * ACTION_SCALE
        
        # 腕+手首部分 (前半)
        arm_wrist_ik = target_arm_wrist_dofs[:-self.n_hand]
        arm_wrist_correction = correction[:self.n_wrist]
        
        # 手首のIK解に補正を加える (手首のインデックスに合わせて加算)
        # target_arm_wrist_dofsは [FixedArm(4) + Wrist(3) + Hand(6)] の構造と仮定されるが
        # inverse_kinematicsの戻り値は全DOF。
        # self.wrist_dofs に対応する部分にだけ補正を足す
        
        full_target = target_arm_wrist_dofs.clone()
        
        # 手首への補正適用 (IK + Residual)
        # full_targetのインデックスは self.all_dofs に対応して並んでいると仮定
        # FixedArm(0~3), Wrist(4~6), Hand(7~12)
        start_wrist = self.n_fixed
        end_wrist = self.n_fixed + self.n_wrist
        
        full_target[start_wrist:end_wrist] += arm_wrist_correction
        
        # 指への適用 (データ通りの角度 + Residual)
        target_hand_data = torch.tensor(self.hamer_hand_angles, device=self.device)
        hand_correction = correction[self.n_wrist:]
        full_target[end_wrist:] = target_hand_data + hand_correction
        
        # 3. 制御適用
        full_target = torch.clamp(full_target, -3.14, 3.14)
        self.robot.control_dofs_position(full_target, self.all_dofs)
        self.scene.step()
        
        # 4. 報酬計算
        curr_pos = self.end_link.get_pos()
        curr_quat = self.end_link.get_quat()
        target_q_tensor = torch.tensor(self.target_wrist_quat, device=self.device)
        
        # 距離報酬
        dist = torch.norm(self.target_wrist_pos - curr_pos)
        reward_pos = torch.exp(-REWARD_SHARPNESS * dist)
        
        # 回転報酬 (内積の二乗)
        rot_sim = (torch.sum(curr_quat * target_q_tensor) ** 2)
        reward_rot = torch.exp(-REWARD_SHARPNESS * (1.0 - rot_sim))
        
        # ペナルティ (補正量が大きすぎると暴れるので抑制)
        penalty_action = torch.sum(action ** 2) * 0.001
        
        total_reward = reward_pos + reward_rot - penalty_action
        
        return self.get_obs(), total_reward, False, {}

# ===============================
# メイン
# ===============================
def main():
    device = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
    gs.init(backend=gs.gpu if USE_GPU else gs.cpu)
    
    scene = gs.Scene(sim_options=gs.options.SimOptions(substeps=1, gravity=(0,0,-9.81)), show_viewer=SHOW_VIEWER, show_FPS=False)
    scene.add_entity(gs.morphs.Plane())
    
    urdf, is_temp = create_fixed_urdf_temp(URDF_PATH)
    h1 = scene.add_entity(gs.morphs.URDF(file=urdf, pos=(0,0,1.05), fixed=True, collision=False))
    
    # マーカー
    markers = [scene.add_entity(gs.morphs.Sphere(radius=0.012, fixed=True, collision=False), surface=gs.surfaces.Default(color=(0,1,0))) for _ in range(21)]
    
    # 軸マーカー
    x_axis = scene.add_entity(gs.morphs.Box(size=(0.1, 0.005, 0.005), pos=(0.05, 0, 0), fixed=True, collision=False), surface=gs.surfaces.Default(color=(1, 0, 0)))
    y_axis = scene.add_entity(gs.morphs.Box(size=(0.005, 0.1, 0.005), pos=(0, 0.05, 0), fixed=True, collision=False), surface=gs.surfaces.Default(color=(0, 1, 0)))
    z_axis = scene.add_entity(gs.morphs.Box(size=(0.005, 0.005, 0.1), pos=(0, 0, 0.05), fixed=True, collision=False), surface=gs.surfaces.Default(color=(0, 0, 1)))
    axis_markers = [x_axis, y_axis, z_axis]

    scene.build()

    # DOF設定
    dof_indices = {"fixed_arm": [], "wrist": [], "hand": []}
    for n in ARM_FIXED_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["fixed_arm"].append(h1.get_joint(n).dof_idx_local)
    for n in WRIST_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["wrist"].append(h1.get_joint(n).dof_idx_local)
    for n in HAND_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["hand"].append(h1.get_joint(n).dof_idx_local)
    
    all_dofs = dof_indices["fixed_arm"] + dof_indices["wrist"] + dof_indices["hand"]
    
    # ★PD制御ゲイン (Source 2 + 前回の推奨値)
    # fixed_armは強く(2000), wristも強く(500), handは普通(100)
    kp_fixed = [2000.0] * len(dof_indices["fixed_arm"])
    kp_wrist = [500.0] * len(dof_indices["wrist"])
    kp_hand  = [100.0] * len(dof_indices["hand"])
    h1.set_dofs_kp(np.array(kp_fixed + kp_wrist + kp_hand), all_dofs)
    h1.set_dofs_kv(np.array([20.0]*len(all_dofs)), all_dofs)

    try: end_link = h1.get_link("right_hand_link")
    except: end_link = h1.get_link("R_hand_base_link")

    # 初期化
    loader = MultiEpisodeLoader(DATA_DIR, EPISODE_RANGE, FRAME_RANGE, TASK_IDX)
    env = H1LearnEnv(scene, h1, loader, dof_indices, markers, axis_markers, device, end_link)
    
    ppo_model = ActorCriticPPO(env.obs_dim, env.act_dim).to(device)
    optimizer = optim.Adam(ppo_model.parameters(), lr=LEARNING_RATE)
    agent = PPOAgent(ppo_model, optimizer, device)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_ITERATIONS, eta_min=1e-6)

    print(f"Start Training: Batch={NUM_EPISODES_PER_UPDATE}eps x {STEPS_PER_EPISODE}steps")
    total_steps_global = 0
    
    for iteration in range(MAX_ITERATIONS):
        ep_rewards = []
        for _ in range(NUM_EPISODES_PER_UPDATE):
            obs = env.reset()
            current_ep_reward = 0
            for t in range(STEPS_PER_EPISODE):
                action, log_prob, value = agent.step(obs)
                next_obs, reward, done, _ = env.step(action)
                if t == STEPS_PER_EPISODE - 1: done = True
                agent.buffer.add(obs, action, log_prob, reward, done, value)
                obs = next_obs
                current_ep_reward += reward.item()
                total_steps_global += 1
            ep_rewards.append(current_ep_reward)

        loss = agent.update()
        scheduler.step()
        
        if iteration % 10 == 0:
            avg_rew = sum(ep_rewards) / len(ep_rewards)
            lr = scheduler.get_last_lr()[0]
            print(f"Iter {iteration:4d} | Steps {total_steps_global:7d} | AvgReward {avg_rew:6.2f} | Loss {loss:6.4f} | LR {lr:.2e}")
            
        if iteration % 100 == 0:
            torch.save(ppo_model.state_dict(), "h1_ppo_residual.pth")
            print("Model saved.")

    if is_temp and os.path.exists(urdf): os.remove(urdf)

if __name__ == "__main__":
    main()