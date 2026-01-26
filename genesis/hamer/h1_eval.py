import os
import genesis as gs
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
import xml.etree.ElementTree as ET
import time

# ===============================
# 設定項目 (学習時と合わせる)
# ===============================
USE_GPU = True
SHOW_VIEWER = True # 評価なので必ずTrue
MODEL_PATH = "h1_ppo_policy2.pth" # ロードするファイル名

URDF_PATH = r"/mnt/e/Document/SELEN/unitree_ros/robots/h1_2_description/h1_2.urdf"
DATA_DIR = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder_20260107_204658"

EPISODE_RANGE = (0, 50)
FRAME_RANGE = 60
TASK_IDX = 0
STEPS_PER_ENV = 60
ACTION_SCALE = 0.1 

CAMERA_PITCH_DEGREE = 25.0
HEAD_OFFSET_FROM_TORSO = np.array([0.15, 0.0, 0.60])
AXIS_CORRECTION = np.array([[0,0,1], [-1,0,0], [0,-1,0]], dtype=np.float32)
HAND_OFFSET_YAW = 90.0

# --- ロボット関節定義 ---
ARM_FIXED_JOINT_NAMES = [
    "torso_joint", 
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

REWARD_TARGETS = [
    (4,  "R_thumb_distal",        1.0), 
    (8,  "R_index_intermediate",  1.0), 
    (12, "R_middle_intermediate", 1.0), 
    (16, "R_ring_intermediate",   1.0), 
    (20, "R_pinky_intermediate",  1.0), 
    (0,  "R_hand_base_link",      0.5), 
    (1,  "R_thumb_proximal_base", 0.5),
    (2,  "R_thumb_proximal",      0.5),
    (3,  "R_thumb_intermediate",  0.5),
    (5,  "R_index_proximal",      0.5),
    (9,  "R_middle_proximal",     0.5),
    (13, "R_ring_proximal",       0.5),
    (17, "R_pinky_proximal",      0.5),
]
ALL_MP_INDICES = list(range(21))

# ===============================
# 必要なクラス・関数定義 (学習コードと同じもの)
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
    """回転行列をオイラー角(度)に変換 (ZYX順)"""
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2,1], R[2,2])
        y = np.arctan2(-R[2,0], sy)
        z = np.arctan2(R[1,0], R[0,0])
    else:
        x = np.arctan2(-R[1,2], R[1,1])
        y = np.arctan2(-R[2,0], sy)
        z = 0
    return np.array([np.degrees(x), np.degrees(y), np.degrees(z)], dtype=np.float32)

def hamer_finger_rot_to_h1_hand_angles(finger_rot):
    """HaMeRの15個の関節回転からH1の6個の手関節角度を抽出
    
    HaMeR関節順序: Index(0-2), Middle(3-5), Ring(6-8), Pinky(9-11), Thumb(12-14)
    H1の手関節: [Thumb_Yaw, Thumb_Pitch, Index, Middle, Ring, Pinky]
    
    Args:
        finger_rot: (15, 3, 3) HaMeRの指関節回転
    
    Returns:
        hand_angles: (6,) H1の手関節角度 (rad)
    """
    hand_angles = np.zeros(6, dtype=np.float32)
    
    # Index (HaMeR index 0) -> H1 index 2
    if finger_rot.shape[0] > 0:
        hand_angles[2] = np.radians(rotmat_to_euler_deg(finger_rot[0])[2])
    
    # Middle (HaMeR index 3) -> H1 index 3
    if finger_rot.shape[0] > 3:
        hand_angles[3] = np.radians(rotmat_to_euler_deg(finger_rot[3])[2])
    
    # Ring (HaMeR index 6) -> H1 index 4
    if finger_rot.shape[0] > 6:
        hand_angles[4] = np.radians(rotmat_to_euler_deg(finger_rot[6])[2])
    
    # Pinky (HaMeR index 9) -> H1 index 5
    if finger_rot.shape[0] > 9:
        hand_angles[5] = np.radians(rotmat_to_euler_deg(finger_rot[9])[2])
    
    # Thumb (HaMeR index 12-13) -> H1 index 0-1
    if finger_rot.shape[0] > 12:
        thumb_euler = rotmat_to_euler_deg(finger_rot[12])
        hand_angles[0] = np.radians(thumb_euler[2])  # Yaw
        hand_angles[1] = np.radians(thumb_euler[0])  # Pitch
    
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
                # 【追加】wrist_orient と finger_rot を読み込む
                wrist_orient_all = data.get("wrist_orient", np.array([np.eye(3)] * lm_all.shape[0]))[task_idx]
                finger_rot_all = data.get("finger_rot", np.array([np.tile(np.eye(3), (15, 1, 1))] * lm_all.shape[0]))[task_idx]
                limit = min(lm_all.shape[0], frame_limit)
                for i in range(limit):
                    right_hand = lm_all[i][1]
                    if np.allclose(right_hand, 0, atol=1e-5): continue
                    if np.isnan(right_hand).any(): continue
                    if np.sum(np.abs(right_hand)) < 0.01: continue 
                    self.data_buffer.append({
                        "lm": lm_all[i], 
                        "quat": quat_all[i],
                        "wrist_orient": wrist_orient_all[i],  # (3, 3)
                        "finger_rot": finger_rot_all[i]  # (15, 3, 3)
                    })
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        self.n = len(self.data_buffer)
        print(f"Total VALID frames loaded: {self.n}")
        if self.n == 0: raise RuntimeError("No valid data loaded!")
    def get_sample(self):
        idx = np.random.randint(0, self.n)
        return self.data_buffer[idx]

# --- モデル定義 ---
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
    # 評価用：決定論的な行動（平均値）のみを取得
    def get_deterministic_action(self, obs):
        return self.actor(obs)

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
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count
    def normalize(self, x):
        return (x - self.mean) / (torch.sqrt(self.var) + 1e-8)

# --- 環境定義 (学習時と同じ) ---
class H1LearnEnv:
    def __init__(self, scene, robot, loader, dof_indices, reward_links, markers, device, end_link):
        self.scene = scene
        self.robot = robot
        self.loader = loader
        
        self.fixed_arm_dofs = dof_indices["fixed_arm"]
        self.wrist_dofs     = dof_indices["wrist"]
        self.hand_dofs      = dof_indices["hand"]
        self.all_dofs       = self.fixed_arm_dofs + self.wrist_dofs + self.hand_dofs
        self.n_fixed = len(self.fixed_arm_dofs)
        self.n_wrist = len(self.wrist_dofs)
        self.n_hand  = len(self.hand_dofs)
        
        self.device = device
        self.end_link = end_link
        self.reward_config = reward_links
        self.markers = markers 
        
        self.num_dofs = len(self.all_dofs)
        self.num_rewards = len(self.reward_config)
        self.obs_dim = self.num_dofs * 2 + self.num_rewards * 3
        self.act_dim = self.n_wrist + self.n_hand
        
        # 評価時はNormalizeのupdateを止めるのが一般的だが、
        # ここでは学習中の統計がないため、動かしながら馴染ませるか、
        # あるいは学習済みstatを保存していないので新規にupdateし続ける（簡易的）
        self.obs_normalizer = RunningMeanStd((self.obs_dim,), device)
        
        theta = np.deg2rad(CAMERA_PITCH_DEGREE)
        c, s = np.cos(theta), np.sin(theta)
        self.rot_cam = np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float32)
        self.ik_rot_offset = euler_to_rotmat(-90, -180, HAND_OFFSET_YAW)
        
        self.cached_target_tensor = None 
        self.cached_wrist_quat = None
        
        natural_pose_np = np.zeros(self.num_dofs, dtype=np.float32)
        active_joint_names = []
        for dof_idx in self.all_dofs:
            found = False
            for j in self.robot.joints:
                if j.dof_idx_local == dof_idx:
                    active_joint_names.append(j.name)
                    found = True
                    break
            if not found: active_joint_names.append("unknown")
        for i, name in enumerate(active_joint_names):
            if name in NATURAL_POSE_CONFIG:
                natural_pose_np[i] = NATURAL_POSE_CONFIG[name]
        self.natural_pose_tensor = torch.tensor(natural_pose_np, device=self.device)

    def get_world_transform(self):
        torso = self.robot.get_link("torso_link")
        if torso is None: torso = self.robot.links[0]
        t_pos = torso.get_pos().cpu().numpy()
        t_rot = quat_to_rotmat(torso.get_quat().cpu().numpy())
        head_pos = t_pos + (t_rot @ HEAD_OFFSET_FROM_TORSO)
        head_rot = t_rot @ self.rot_cam
        return head_pos, head_rot

    def compute_all_target_coords(self, lm, quat):
        head_pos, head_rot = self.get_world_transform()
        right_hand_lm = lm[1]
        all_targets = []
        for i in ALL_MP_INDICES:
            p = right_hand_lm[i]
            p_world = (p @ AXIS_CORRECTION.T) @ head_rot.T + head_pos
            all_targets.append(p_world)
        R_data = quat_to_rotmat(quat)
        R_world = head_rot @ (R_data @ AXIS_CORRECTION.T)
        R_target_final = R_world @ self.ik_rot_offset
        wrist_quat_world = rotmat_to_quat(R_target_final)
        return np.array(all_targets, dtype=np.float32), wrist_quat_world

    def solve_ik_from_natural_pose(self, target_pos, target_quat):
        current_pos = self.robot.get_dofs_position(self.all_dofs)
        current_vel = self.robot.get_dofs_velocity(self.all_dofs)
        self.robot.set_dofs_position(self.natural_pose_tensor, self.all_dofs)
        self.robot.set_dofs_velocity(torch.zeros(self.num_dofs, device=self.device), self.all_dofs)
        qpos_ik = self.robot.inverse_kinematics(
            link=self.end_link, pos=target_pos, quat=target_quat, rot_mask=[True, True, True]
        )
        self.robot.set_dofs_position(current_pos, self.all_dofs)
        self.robot.set_dofs_velocity(current_vel, self.all_dofs)
        if qpos_ik is not None: return qpos_ik[self.all_dofs]
        else: return self.natural_pose_tensor

    def reset(self):
        self.current_target_data = self.loader.get_sample()
        lm = self.current_target_data["lm"]
        quat = self.current_target_data["quat"]
        all_targets, wrist_quat = self.compute_all_target_coords(lm, quat)
        
        self.cached_target_tensor = torch.tensor(all_targets, device=self.device)
        self.cached_wrist_quat = wrist_quat
        
        for i, m in enumerate(self.markers):
            m.set_pos(all_targets[i])

        ik_qpos_full = self.solve_ik_from_natural_pose(all_targets[0], wrist_quat)
        self.fixed_arm_qpos = ik_qpos_full[:self.n_fixed].clone()

        self.robot.set_dofs_position(ik_qpos_full, self.all_dofs)
        self.robot.set_dofs_velocity(torch.zeros(self.num_dofs, device=self.device), self.all_dofs)
        self.scene.step()
        return self.get_obs()

    def get_obs(self, normalize=True):
        qpos = self.robot.get_dofs_position(self.all_dofs)
        qvel = self.robot.get_dofs_velocity(self.all_dofs)
        all_targets_tensor = self.cached_target_tensor
        relative_vectors = []
        for config in self.reward_config:
            link = config['link']
            idx = config['mp_idx']
            curr_pos = link.get_pos()
            target_pos = all_targets_tensor[idx]
            rel = target_pos - curr_pos
            relative_vectors.append(rel)
        raw_obs = torch.cat([qpos, qvel, torch.cat(relative_vectors)])
        if normalize:
            self.obs_normalizer.update(raw_obs.unsqueeze(0))
            return self.obs_normalizer.normalize(raw_obs)
        return raw_obs

    def step(self, action):
        action_clamped = torch.clamp(action, -1.0, 1.0)
        current_qpos = self.robot.get_dofs_position(self.all_dofs)
        
        # 1. Arm (IK Fixed)
        target_arm = self.fixed_arm_qpos
        # 2. Hand (MLP Delta)
        target_wrist_hand = current_qpos[self.n_fixed:] + action_clamped * ACTION_SCALE
        target_wrist_hand = torch.clamp(target_wrist_hand, -3.14, 3.14)
        
        # 3. Apply
        target_pos = torch.cat([target_arm, target_wrist_hand])
        self.robot.control_dofs_position(target_pos, self.all_dofs)
        self.scene.step()
        return self.get_obs(), 0, False, {}

# ===============================
# 評価実行メイン関数
# ===============================
def evaluate():
    device = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
    gs.init(backend=gs.gpu if USE_GPU else gs.cpu)
    
    # 評価用なのでViewerを表示
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(substeps=1, gravity=(0,0,-9.81)), 
        show_viewer=True,
        show_FPS=True,
    )
    scene.add_entity(gs.morphs.Plane())
    
    urdf, is_temp = create_fixed_urdf_temp(URDF_PATH)
    h1 = scene.add_entity(gs.morphs.URDF(file=urdf, pos=(0,0,1.05), fixed=True, collision=True))
    
    markers = []
    for _ in range(21):
        markers.append(scene.add_entity(gs.morphs.Sphere(radius=0.012, fixed=True, collision=False), 
                                                        surface=gs.surfaces.Default(color=(0,1,0))))
    scene.build()

    # --- インデックス設定 ---
    dof_indices = {"fixed_arm": [], "wrist": [], "hand": []}
    for n in ARM_FIXED_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["fixed_arm"].append(h1.get_joint(n).dof_idx_local)
    for n in WRIST_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["wrist"].append(h1.get_joint(n).dof_idx_local)
    for n in HAND_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["hand"].append(h1.get_joint(n).dof_idx_local)
    
    all_dofs = dof_indices["fixed_arm"] + dof_indices["wrist"] + dof_indices["hand"]
    
    # ゲイン設定 (学習時と同じにする)
    kp_fixed = [500.0] * len(dof_indices["fixed_arm"])
    kp_wrist = [80.0]  * len(dof_indices["wrist"])
    kp_hand  = [30.0]  * len(dof_indices["hand"])
    h1.set_dofs_kp(np.array(kp_fixed + kp_wrist + kp_hand), all_dofs)
    h1.set_dofs_kv(np.array([10.0]*len(all_dofs)), all_dofs)

    reward_links_config = []
    for mp_idx, link_name, weight in REWARD_TARGETS:
        link = h1.get_link(link_name)
        if link: reward_links_config.append({'link': link, 'mp_idx': mp_idx, 'weight': weight})

    try: end_link = h1.get_link("right_hand_link")
    except: end_link = h1.get_link("R_hand_base_link")

    # --- 環境構築 ---
    loader = MultiEpisodeLoader(DATA_DIR, EPISODE_RANGE, FRAME_RANGE, TASK_IDX)
    env = H1LearnEnv(scene, h1, loader, dof_indices, reward_links_config, markers, device, end_link)
    
    # --- モデルの準備 ---
    print(f"Loading model from {MODEL_PATH}...")
    model = ActorCriticPPO(env.obs_dim, env.act_dim).to(device)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("Model loaded successfully!")
    else:
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        return

    model.eval() # 評価モード (Dropout等無効化)

    # --- 評価ループ ---
    num_eval_episodes = 50
    
    for ep in range(num_eval_episodes):
        obs = env.reset()
        print(f"Episode {ep+1} Start...")
        
        for step in range(STEPS_PER_ENV):
            with torch.no_grad():
                # 確率分布からサンプリングせず、平均値(mean)をそのまま使う
                action = model.get_deterministic_action(obs.unsqueeze(0)).squeeze(0)
            
            obs, _, _, _ = env.step(action)
            
            # GenesisのViewer更新待ち (速すぎると見えないため少しwaitを入れる)
            # time.sleep(0.02) 

        print(f"Episode {ep+1} Finished.")
        time.sleep(1.0) # エピソード間の休憩

    print("Evaluation finished.")
    if is_temp and os.path.exists(urdf): os.remove(urdf)

if __name__ == "__main__":
    evaluate()