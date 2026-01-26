import os
import genesis as gs
import numpy as np
import torch
import torch.nn as nn
import xml.etree.ElementTree as ET
import time

# ===============================
# 設定項目
# ===============================
USE_GPU = True
SHOW_VIEWER = True 

URDF_PATH = r"/mnt/e/Document/SELEN/unitree_ros/robots/h1_2_description/h1_2.urdf"
DATA_DIR = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder"

EPISODE_RANGE = (0, 50)
FRAME_RANGE = 60
TASK_IDX = 0
STEPS_PER_ENV = 60
ACTION_SCALE = 0.1 

CAMERA_PITCH_DEGREE = 25.0
HEAD_OFFSET_FROM_TORSO = np.array([0.10, 0.0, 0.70])
AXIS_CORRECTION = np.array([[0,0,1], [-1,0,0], [0,-1,0]], dtype=np.float32)

# H1の手首の向きに合わせるためのオフセット
# IKターゲットの回転は、ここで計算した回転行列にさらにこのオフセットを掛けたものになります
HAND_OFFSET_YAW = 90.0 + 180.0 
HAND_OFFSET_PITCH = 0 

# --- ロボット関節定義 (変更なし) ---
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

# 自然な姿勢 (変更なし)
NATURAL_POSE_CONFIG = {
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.2, 
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.0,           
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0
}

# HaMeR 手骨格定義 (Forward Kinematics用 - 変更なし)
SKELETON_OFFSETS = np.array([
    [0.000000, 0.000000, 0.000000], # 0: Wrist
    [-0.024090, -0.015522, 0.025813], # 1: Thumb1
    [-0.019633, 0.000891, 0.023700], # 2: Thumb2
    [-0.022218, -0.005433, 0.014524], # 3: Thumb3
    [-0.026014, -0.002678, 0.023882], # 4: ThumbTip
    [-0.088097, -0.005200, 0.020686], # 5: Index1 (MCP)
    [-0.032679, 0.004009, 0.002217], # 6: Index2
    [-0.022156, -0.001298, -0.000114], # 7: Index3
    [-0.025482, 0.001184, -0.000501], # 8: IndexTip
    [-0.094660, -0.001479, -0.003358], # 9: Middle1 (MCP)
    [-0.031183, 0.001861, -0.005595], # 10: Middle2
    [-0.022905, -0.001252, -0.003945], # 11: Middle3
    [-0.025692, 0.003847, -0.004136], # 12: MiddleTip
    [-0.081736, -0.003957, -0.026673], # 13: Ring1
    [-0.028314, 0.002067, -0.005099], # 14: Ring2
    [-0.023521, -0.001688, -0.007634], # 15: Ring3
    [-0.024436, 0.003859, -0.007340], # 16: RingTip
    [-0.068787, -0.009940, -0.043209], # 17: Pinky1
    [-0.017014, 0.000062, -0.012499], # 18: Pinky2
    [-0.015867, -0.000691, -0.010332], # 19: Pinky3
    [-0.017093, 0.001549, -0.010315], # 20: PinkyTip
], dtype=np.float32)

SKELETON_PARENTS = [
    -1,             # 0: Wrist
    0, 1, 2, 3,     # 1-4: Thumb
    0, 5, 6, 7,     # 5-8: Index
    0, 9, 10, 11,   # 9-12: Middle
    0, 13, 14, 15,  # 13-16: Ring
    0, 17, 18, 19   # 17-20: Pinky
]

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
    # (変更なし) 前述のコードと同じFKロジック
    keypoints = []
    # MANO順序 -> OpenPose順序マッピング
    rot_map = [
        -1,             # 0: Wrist
        12, 13, 14, -1, # 1-4: Thumb
        0, 1, 2, -1,    # 5-8: Index
        3, 4, 5, -1,    # 9-12: Middle
        9, 10, 11, -1,  # 13-16: Ring
        6, 7, 8, -1     # 17-20: Pinky
    ]
    kp_pos = [None] * 21
    kp_rot = [None] * 21
    
    for i in range(21):
        parent = SKELETON_PARENTS[i]
        rot_idx = rot_map[i]
        
        if rot_idx != -1 and rot_idx < hand_pose.shape[0]:
            local_rot = hand_pose[rot_idx]
        else:
            local_rot = np.eye(3, dtype=np.float32)
        
        if parent == -1:
            kp_pos[i] = wrist_pos.copy()
            kp_rot[i] = wrist_orient.copy()
        else:
            parent_pos = kp_pos[parent]
            parent_rot = kp_rot[parent]
            offset = SKELETON_OFFSETS[i]
            rotated_offset = parent_rot @ offset
            kp_pos[i] = parent_pos + rotated_offset
            if rot_idx != -1 and rot_idx < hand_pose.shape[0]:
                kp_rot[i] = parent_rot @ local_rot
            else:
                kp_rot[i] = parent_rot.copy()
    
    return np.array(kp_pos, dtype=np.float32)

def hamer_finger_rot_to_h1_hand_angles(finger_rot):
    # (変更なし)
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
# データローダー (変更なし)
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
                    
                    item = {
                        "lm": lm_all[i],
                        "quat": quat_all[i]
                    }
                    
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
    
    def get_sample(self):
        idx = np.random.randint(0, self.n)
        return self.data_buffer[idx]

# ===============================
# 環境クラス (★修正箇所)
# ===============================
class H1LearnEnv:
    def __init__(self, scene, robot, loader, dof_indices, reward_links, markers, axis_markers, device, end_link):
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

        self.act_dim = self.n_wrist + self.n_hand
        
        theta = np.deg2rad(CAMERA_PITCH_DEGREE)
        c, s = np.cos(theta), np.sin(theta)
        self.rot_cam = np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float32)
        
        # H1のハンドフレームに合わせるためのオフセット回転 (Z軸180° + Y軸45°)
        self.ik_rot_offset = euler_to_rotmat(-90, HAND_OFFSET_PITCH, HAND_OFFSET_YAW)
        
        natural_pose_np = np.zeros(len(self.all_dofs), dtype=np.float32)
        for i, idx in enumerate(self.all_dofs):
            for j in self.robot.joints:
                if j.dof_idx_local == idx and j.name in NATURAL_POSE_CONFIG:
                    natural_pose_np[i] = NATURAL_POSE_CONFIG[j.name]
        self.natural_pose_tensor = torch.tensor(natural_pose_np, device=self.device)

    def get_world_transform(self):
        CAMERA_POS_WORLD = np.array([0.0, 0.0, 1.5])
        CAMERA_ROT_WORLD = euler_to_rotmat(-25, 0, 0)
        return CAMERA_POS_WORLD, CAMERA_ROT_WORLD

    def compute_target_pos_and_rot(self, item):
        """
        データセットから IK 用のターゲット（位置・回転）を計算する関数
        ★修正: wrist_orientを使用せず、Raw Landmarksからベクトルを計算して手首回転を決定する
        """
        head_pos, head_rot = self.get_world_transform()
        
        # 1. 骨格表示用のFK計算 (既存ロジック: 緑の点用)
        # -------------------------------------------------------------------------
        wrist_pos_local = item["wrist_pos"]
        wrist_orient_local = item["wrist_orient"]
        hand_pose = item["finger_rot"]

        # HaMeR FK (これはwrist_orientに依存するため、表示がズレている可能性があるが
        # 関節角度(hand_pose)自体は正しいので、指の曲がり具合は正しい)
        hand_keypoints_camera_fk = hamer_forward_kinematics(wrist_pos_local, wrist_orient_local, hand_pose)
        
        all_lm_world_fk = []
        for kp in hand_keypoints_camera_fk:
            kp_corrected = kp @ AXIS_CORRECTION.T
            kp_world = kp_corrected @ head_rot.T + head_pos
            all_lm_world_fk.append(kp_world)
        
        target_pos_world = all_lm_world_fk[0] # FKベースの手首位置

        # 2. Raw Landmarksを用いた回転の再計算 (IKターゲット用) 
        # -------------------------------------------------------------------------
        # item["lm"] は (21, 3) の生データ (Camera Coordinates)
        # これを使って「手首 -> 中指基節骨」のベクトルを算出する
        lm_raw = item["lm"] # 21x3
        
        # Raw Landmarksをワールド座標系へ変換 (FKと同じ変換を適用)
        lm_world_raw = []
        for kp in lm_raw:
            kp_corrected = kp @ AXIS_CORRECTION.T
            kp_world = kp_corrected @ head_rot.T + head_pos
            lm_world_raw.append(kp_world)
        lm_world_raw = np.array(lm_world_raw, dtype=np.float32)

        # キーポイント取得 (OpenPose/HaMeR順序)
        # 0: Wrist, 5: Index1 (MCP), 9: Middle1 (MCP), 17: Pinky1 (MCP)
        p_wrist = lm_world_raw[0]
        p_index = lm_world_raw[5]
        p_middle = lm_world_raw[9]
        
        # --- ベクトルベースの回転行列構築 (Gram-Schmidt) ---
        # MANO/HaMeRのローカル座標系定義に合わせる:
        # 一般的に: Y軸 = 手首から指先方向 (Forward), X軸 = 親指側から小指側 (Side)
        
        # Y軸 (Forward): 手首 -> 中指MCP
        vec_forward = p_middle - p_wrist
        norm_forward = np.linalg.norm(vec_forward)
        if norm_forward < 1e-6: y_axis = np.array([0,1,0], dtype=np.float32)
        else: y_axis = vec_forward / norm_forward
        
        # 補助ベクトル: 手首 -> 人差し指MCP
        vec_index = p_index - p_wrist
        norm_index = np.linalg.norm(vec_index)
        if norm_index < 1e-6: v_temp = np.array([1,0,0], dtype=np.float32)
        else: v_temp = vec_index / norm_index
        
        # Z軸 (Up/Palm Normal): Forward と Indexベクトルの外積
        # 右手系で Index(X寄り) x Middle(Y) => Z(Up: 背側)
        z_axis = np.cross(v_temp, y_axis)
        norm_z = np.linalg.norm(z_axis)
        if norm_z < 1e-6: z_axis = np.array([0,0,1], dtype=np.float32)
        else: z_axis = z_axis / norm_z
        
        # X軸 (Side): YとZから直交ベクトルを再計算
        x_axis = np.cross(y_axis, z_axis)
        
        # 回転行列の構築 [Col_X, Col_Y, Col_Z]
        # これが「データの姿勢(wrist_orient)」の代わりとなる幾何学的回転行列
        R_geometry = np.stack([x_axis, y_axis, z_axis], axis=1)
        
        # IKターゲット回転: 幾何学的回転 @ ロボットハンドへのオフセット
        R_target_final = R_geometry @ self.ik_rot_offset
        wrist_quat_world = rotmat_to_quat(R_target_final)

        # デバッグ表示用（幾何学的回転そのもの）
        debug_axis_quat = rotmat_to_quat(R_geometry)

        # 注: all_lm_world_fk は指の曲げ（hand_pose）を確認するために返す
        # target_pos_world は位置合わせ用
        return np.array(all_lm_world_fk, dtype=np.float32), target_pos_world, wrist_quat_world, debug_axis_quat

    def solve_ik(self, target_pos, target_quat):
        # (変更なし)
        current_pos = self.robot.get_dofs_position(self.all_dofs)
        self.robot.set_dofs_position(self.natural_pose_tensor, self.all_dofs)
        
        qpos_ik = self.robot.inverse_kinematics(
            link=self.end_link, pos=target_pos, quat=target_quat, rot_mask=[True, True, True]
        )
        
        self.robot.set_dofs_position(current_pos, self.all_dofs)
        
        if qpos_ik is not None: return qpos_ik[self.all_dofs]
        else: return self.natural_pose_tensor

    def reset(self):
        # (変更なし)
        self.current_target_data = self.loader.get_sample()
        all_targets, wrist_pos, wrist_quat, debug_axis_quat = self.compute_target_pos_and_rot(self.current_target_data)
        
        self.cached_target_lm = torch.tensor(all_targets, device=self.device)
        self.target_wrist_pos = torch.tensor(wrist_pos, device=self.device, dtype=torch.float32)
        self.target_wrist_quat = wrist_quat
        
        finger_rot_data = self.current_target_data["finger_rot"]
        self.hamer_hand_angles = hamer_finger_rot_to_h1_hand_angles(finger_rot_data)
        
        for i, m in enumerate(self.markers):
            m.set_pos(all_targets[i])
            
        if self.axis_markers:
            center = wrist_pos
            q = debug_axis_quat
            self.axis_markers[0].set_pos(center)
            self.axis_markers[0].set_quat(q)
            self.axis_markers[1].set_pos(center)
            self.axis_markers[1].set_quat(q)
            self.axis_markers[2].set_pos(center)
            self.axis_markers[2].set_quat(q)

        ik_qpos_full = self.solve_ik(wrist_pos, wrist_quat)
        self.robot.set_dofs_position(ik_qpos_full, self.all_dofs)
        self.robot.set_dofs_velocity(torch.zeros(len(self.all_dofs), device=self.device), self.all_dofs)
        self.scene.step()
        return None

    def step(self, action):
        # (変更なし)
        target_wrist_pos = self.target_wrist_pos
        target_wrist_quat = self.target_wrist_quat
        
        qpos_ik = self.robot.inverse_kinematics(
            link=self.end_link, pos=target_wrist_pos, quat=target_wrist_quat, rot_mask=[True, True, True]
        )
        
        if qpos_ik is not None:
            target_arm_wrist = qpos_ik[self.all_dofs]
        else:
            target_arm_wrist = self.robot.get_dofs_position(self.all_dofs)
        
        target_hand = torch.tensor(self.hamer_hand_angles, device=self.device)
        target_hand = torch.clamp(target_hand, -3.14, 3.14)
        
        target_pos = torch.cat([target_arm_wrist[:-self.n_hand], target_hand])
        
        self.robot.control_dofs_position(target_pos, self.all_dofs)
        self.scene.step()
        
        return None, 0, False, {}

# ===============================
# 評価実行メイン関数 (変更なし)
# ===============================
def evaluate():
    device = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
    gs.init(backend=gs.gpu if USE_GPU else gs.cpu)
    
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
    
    axis_len = 0.1
    axis_thickness = 0.005
    x_axis = scene.add_entity(gs.morphs.Box(size=(axis_len, axis_thickness, axis_thickness), pos=(axis_len/2, 0, 0), fixed=True, collision=False),
                              surface=gs.surfaces.Default(color=(1, 0, 0)))
    y_axis = scene.add_entity(gs.morphs.Box(size=(axis_thickness, axis_len, axis_thickness), pos=(0, axis_len/2, 0), fixed=True, collision=False),
                              surface=gs.surfaces.Default(color=(0, 1, 0)))
    z_axis = scene.add_entity(gs.morphs.Box(size=(axis_thickness, axis_thickness, axis_len), pos=(0, 0, axis_len/2), fixed=True, collision=False),
                              surface=gs.surfaces.Default(color=(0, 0, 1)))
    axis_markers = [x_axis, y_axis, z_axis]

    scene.build()

    dof_indices = {"fixed_arm": [], "wrist": [], "hand": []}
    for n in ARM_FIXED_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["fixed_arm"].append(h1.get_joint(n).dof_idx_local)
    for n in WRIST_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["wrist"].append(h1.get_joint(n).dof_idx_local)
    for n in HAND_JOINT_NAMES:
        if hasattr(h1.get_joint(n), 'dof_idx_local'): dof_indices["hand"].append(h1.get_joint(n).dof_idx_local)
    
    all_dofs = dof_indices["fixed_arm"] + dof_indices["wrist"] + dof_indices["hand"]
    
    kp_fixed = [800.0] * len(dof_indices["fixed_arm"])
    kp_wrist = [200.0] * len(dof_indices["wrist"])
    kp_hand  = [100.0] * len(dof_indices["hand"])
    h1.set_dofs_kp(np.array(kp_fixed + kp_wrist + kp_hand), all_dofs)
    h1.set_dofs_kv(np.array([20.0]*len(all_dofs)), all_dofs)

    try: end_link = h1.get_link("right_hand_link")
    except: end_link = h1.get_link("R_hand_base_link")

    loader = MultiEpisodeLoader(DATA_DIR, EPISODE_RANGE, FRAME_RANGE, TASK_IDX)
    env = H1LearnEnv(scene, h1, loader, dof_indices, [], markers, axis_markers, device, end_link)

    num_eval_episodes = 50
    
    try:
        for ep in range(num_eval_episodes):
            env.reset()
            print(f"Episode {ep+1} Start: Showing Target Pose")
            
            for step in range(STEPS_PER_ENV):
                action = torch.zeros(env.act_dim, device=device)
                env.step(action)
                
            print(f"Episode {ep+1} Finished.")
            time.sleep(0.5)

        print("Evaluation finished.")
    except Exception as e:
        print(e)
    finally:
        if is_temp and os.path.exists(urdf): os.remove(urdf)

if __name__ == "__main__":
    evaluate()