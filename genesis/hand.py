import os
import genesis as gs
import numpy as np
import time

# ===============================
# 設定項目
# ===============================
USE_GPU = True
SHOW_VIEWER = True 
MANUAL_STEP_MODE = False

DATA_DIR = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder"
EPISODE_RANGE = (0, 50)
FRAME_RANGE = 60
TASK_IDX = 0

# カメラ（頭）の設定
CAMERA_PITCH_DEGREE = 25.0
AXIS_CORRECTION = np.array([[0,0,1], [-1,0,0], [0,-1,0]], dtype=np.float32)

# ===============================
# ユーティリティ & 計算関数
# ===============================
SKELETON_OFFSETS = np.array([
    [0.000000, 0.000000, 0.000000], [-0.024090, -0.015522, 0.025813], 
    [-0.019633, 0.000891, 0.023700], [-0.022218, -0.005433, 0.014524], 
    [-0.026014, -0.002678, 0.023882], [-0.088097, -0.005200, 0.020686], 
    [-0.032679, 0.004009, 0.002217], [-0.022156, -0.001298, -0.000114], 
    [-0.025482, 0.001184, -0.000501], [-0.094660, -0.001479, -0.003358], 
    [-0.031183, 0.001861, -0.005595], [-0.022905, -0.001252, -0.003945], 
    [-0.025692, 0.003847, -0.004136], [-0.081736, -0.003957, -0.026673], 
    [-0.028314, 0.002067, -0.005099], [-0.023521, -0.001688, -0.007634], 
    [-0.024436, 0.003859, -0.007340], [-0.068787, -0.009940, -0.043209], 
    [-0.017014, 0.000062, -0.012499], [-0.015867, -0.000691, -0.010332], 
    [-0.017093, 0.001549, -0.010315], 
], dtype=np.float32)

SKELETON_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]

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

def euler_to_rotmat(r, p, y):
    rx, ry, rz = np.deg2rad(r), np.deg2rad(p), np.deg2rad(y)
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    return Rz @ Ry @ Rx

def hamer_forward_kinematics(wrist_pos, wrist_orient, hand_pose):
    kp_pos = [None] * 21; kp_rot = [None] * 21
    rot_map = [-1, 12, 13, 14, -1, 0, 1, 2, -1, 3, 4, 5, -1, 9, 10, 11, -1, 6, 7, 8, -1]
    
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

# ===============================
# データローダー
# ===============================
class MultiEpisodeLoader:
    def __init__(self, data_dir, ep_range, frame_limit, task_idx=0):
        self.data_buffer = []; self.current_idx = 0
        print(f"Loading episodes {ep_range[0]} to {ep_range[1]} from {data_dir}...")
        for ep_num in range(ep_range[0], ep_range[1] + 1):
            path = os.path.join(data_dir, f"episode_{ep_num:03d}.npz")
            if not os.path.exists(path): continue
            try:
                data = np.load(path)
                lm_all = data["landmarks_3d"][task_idx]
                if lm_all.shape[0] == 0: continue
                wrist_orient_all = data.get("wrist_orient", None); wrist_pos_all = data.get("wrist_pos", None); finger_rot_all = data.get("finger_rot", None)
                if wrist_orient_all is not None: wrist_orient_all = wrist_orient_all[task_idx]
                if wrist_pos_all is not None: wrist_pos_all = wrist_pos_all[task_idx]
                if finger_rot_all is not None: finger_rot_all = finger_rot_all[task_idx]
                
                limit = min(lm_all.shape[0], frame_limit)
                for i in range(limit):
                    item = {
                        "lm": lm_all[i][1], 
                        "wrist_orient": wrist_orient_all[i][1] if wrist_orient_all is not None else np.eye(3),
                        "wrist_pos": wrist_pos_all[i][1] if wrist_pos_all is not None else np.zeros(3),
                        "finger_rot": finger_rot_all[i][1] if finger_rot_all is not None else np.tile(np.eye(3), (15,1,1)),
                        "info": f"Ep:{ep_num} Fr:{i}"
                    }
                    if np.allclose(item["lm"], 0, atol=1e-5) or np.isnan(item["lm"]).any(): continue
                    self.data_buffer.append(item)
            except Exception as e: print(f"Error loading {path}: {e}")
        self.n = len(self.data_buffer)
        if self.n == 0: raise RuntimeError("No valid data loaded!")
    
    def get_next_frame(self):
        item = self.data_buffer[self.current_idx]
        self.current_idx = (self.current_idx + 1) % self.n
        return item

# ===============================
# 可視化専用環境
# ===============================
class HandVizEnv:
    def __init__(self, scene, loader, markers, axis_markers):
        self.scene = scene
        self.loader = loader
        self.markers = markers 
        self.axis_markers = axis_markers 

    @staticmethod
    def get_world_transform():
        CAMERA_POS_WORLD = np.array([0.0, 0.0, 1.5]) # 頭（カメラ）の位置
        CAMERA_ROT_WORLD = euler_to_rotmat(0, 25, 0) # 頭の回転
        return CAMERA_POS_WORLD, CAMERA_ROT_WORLD

    def compute_viz_data(self, item):
        head_pos, head_rot = self.get_world_transform()
        
        # 1. FK計算
        all_lm_world_fk = []
        hand_keypoints_camera_fk = hamer_forward_kinematics(item["wrist_pos"], item["wrist_orient"], item["finger_rot"])
        for kp in hand_keypoints_camera_fk:
            all_lm_world_fk.append((kp @ AXIS_CORRECTION.T) @ head_rot.T + head_pos)
        wrist_pos_world = all_lm_world_fk[0]

        # 2. Raw Landmarks計算 (座標軸回転)
        lm_world_raw = []
        for kp in item["lm"]:
            lm_world_raw.append((kp @ AXIS_CORRECTION.T) @ head_rot.T + head_pos)
        lm_world_raw = np.array(lm_world_raw, dtype=np.float32)

        p_wrist = lm_world_raw[0]; p_index = lm_world_raw[5]; p_middle = lm_world_raw[9]
        vec_forward = p_middle - p_wrist; norm_forward = np.linalg.norm(vec_forward)
        y_axis = vec_forward / norm_forward if norm_forward >= 1e-6 else np.array([0,1,0], dtype=np.float32)
        
        vec_index = p_index - p_wrist; norm_index = np.linalg.norm(vec_index)
        v_temp = vec_index / norm_index if norm_index >= 1e-6 else np.array([1,0,0], dtype=np.float32)
        
        z_axis = np.cross(v_temp, y_axis); norm_z = np.linalg.norm(z_axis)
        z_axis = z_axis / norm_z if norm_z >= 1e-6 else np.array([0,0,1], dtype=np.float32)
        
        x_axis = np.cross(y_axis, z_axis)
        
        R_geometry = np.stack([x_axis, y_axis, z_axis], axis=1)
        return np.array(all_lm_world_fk, dtype=np.float32), wrist_pos_world, rotmat_to_quat(R_geometry), item["info"]

    def update_frame(self):
        item = self.loader.get_next_frame()
        all_targets, wrist_pos, axis_quat, info = self.compute_viz_data(item)
        
        for i, m in enumerate(self.markers): m.set_pos(all_targets[i])
        if self.axis_markers:
            for axis in self.axis_markers: axis.set_pos(wrist_pos); axis.set_quat(axis_quat)
        
        self.scene.step()
        return info

# ===============================
# メイン実行関数
# ===============================
def run_visualization():
    gs.init(backend=gs.gpu if USE_GPU else gs.cpu)
    
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(substeps=1, gravity=(0,0,0)), 
        show_viewer=True, show_FPS=True,
    )
    scene.add_entity(gs.morphs.Plane())
    
    # --- マーカー作成 ---
    markers = [scene.add_entity(gs.morphs.Sphere(radius=0.012, fixed=True, collision=False), surface=gs.surfaces.Default(color=(0,1,0))) for _ in range(21)]
    
    # --- 手首座標軸作成 ---
    axis_len = 0.1; axis_th = 0.005
    x_axis = scene.add_entity(gs.morphs.Box(size=(axis_len, axis_th, axis_th), pos=(axis_len/2, 0, 0), fixed=True, collision=False), surface=gs.surfaces.Default(color=(1,0,0)))
    y_axis = scene.add_entity(gs.morphs.Box(size=(axis_th, axis_len, axis_th), pos=(0, axis_len/2, 0), fixed=True, collision=False), surface=gs.surfaces.Default(color=(0,1,0)))
    z_axis = scene.add_entity(gs.morphs.Box(size=(axis_th, axis_th, axis_len), pos=(0, 0, axis_len/2), fixed=True, collision=False), surface=gs.surfaces.Default(color=(0,0,1)))
    
    # --- ★追加: 頭（カメラ）の可視化 ---
    head_pos, head_rot = HandVizEnv.get_world_transform()
    head_quat = rotmat_to_quat(head_rot)

    # 1. 頭の位置を示す箱（白）
    scene.add_entity(
        gs.morphs.Box(size=(0.15, 0.08, 0.08), pos=head_pos, quat=head_quat, fixed=True, collision=False),
        surface=gs.surfaces.Default(color=(0.9, 0.9, 0.9))
    )

    # 2. 頭の座標軸（RGB）
    # X軸 (赤) - 頭のローカル座標
    scene.add_entity(
        gs.morphs.Box(size=(0.2, 0.01, 0.01), pos=head_pos + head_rot @ np.array([0.1, 0, 0]), quat=head_quat, fixed=True, collision=False),
        surface=gs.surfaces.Default(color=(1, 0, 0))
    )
    # Y軸 (緑)
    scene.add_entity(
        gs.morphs.Box(size=(0.01, 0.2, 0.01), pos=head_pos + head_rot @ np.array([0, 0.1, 0]), quat=head_quat, fixed=True, collision=False),
        surface=gs.surfaces.Default(color=(0, 1, 0))
    )
    # Z軸 (青)
    scene.add_entity(
        gs.morphs.Box(size=(0.01, 0.01, 0.2), pos=head_pos + head_rot @ np.array([0, 0, 0.1]), quat=head_quat, fixed=True, collision=False),
        surface=gs.surfaces.Default(color=(0, 0, 1))
    )

    scene.build()

    loader = MultiEpisodeLoader(DATA_DIR, EPISODE_RANGE, FRAME_RANGE, TASK_IDX)
    env = HandVizEnv(scene, loader, markers, [x_axis, y_axis, z_axis])

    print("Starting Visualization...")
    
    while True:
        info = env.update_frame()
        if MANUAL_STEP_MODE:
            input(f"Current: {info} >> Press Enter > ")
        else:
            time.sleep(0.05)

if __name__ == "__main__":
    run_visualization()