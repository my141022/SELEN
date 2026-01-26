import os
import genesis as gs
import numpy as np
import pygame
import xml.etree.ElementTree as ET

# ===============================
# 設定項目
# ===============================
USE_GPU = True
# パスは環境に合わせて変更してください
URDF_PATH = r"/mnt/e/Document/SELEN/unitree_ros/robots/h1_2_description/h1_2.urdf"
HAND_DATA_PATH = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder_20260107_204658/episode_041.npz"
TASK_IDX = 0 

# カメラ設定
CAMERA_PITCH_DEGREE = 25.0 
HEAD_OFFSET_FROM_TORSO = np.array([0.15, 0.0, 0.60], dtype=np.float64)

# 座標軸補正
AXIS_CORRECTION = np.array([[0,0,1], [-1,0,0], [0,-1,0]], dtype=np.float32)
DATA_OFFSET_LOCAL = np.array([0.0, 0.0, 0.0]) 

# ★★★ 手の向きの微調整オフセット (度数法) ★★★
# IKがねじれる場合、ここを90度刻みで変えて試してください
# H1の場合、一般的に手のひらがXかYに向いていることが多いです
HAND_ROTATION_OFFSET = np.array([0.0, 90.0, 90.0]) 

# 関節名リスト (Unitree H1)
ARM_JOINT_NAMES = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", 
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
]

HAND_JOINT_NAMES_R = [
    "right_hand_thumb_joint", "right_hand_index_joint", "right_hand_middle_joint", 
    "right_hand_ring_joint", "right_hand_pinky_joint"   
]

# ===============================
# ユーティリティ関数
# ===============================
def to_numpy(data):
    if hasattr(data, 'cpu'): return data.cpu().numpy()
    if isinstance(data, list): return np.array(data)
    return data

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
        S = np.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2,1] - R[1,2]) / S
        y = (R[0,2] - R[2,0]) / S
        z = (R[1,0] - R[0,1]) / S
    elif (R[0,0] > R[1,1]) and (R[0,0] > R[2,2]):
        S = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
        w = (R[2,1] - R[1,2]) / S
        x = 0.25 * S
        y = (R[0,1] + R[1,0]) / S
        z = (R[0,2] + R[2,0]) / S
    elif (R[1,1] > R[2,2]):
        S = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
        w = (R[0,2] - R[2,0]) / S
        x = (R[0,1] + R[1,0]) / S
        y = 0.25 * S
        z = (R[1,2] + R[2,1]) / S
    else:
        S = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
        w = (R[1,0] - R[0,1]) / S
        x = (R[0,2] + R[2,0]) / S
        y = (R[1,2] + R[2,1]) / S
        z = 0.25 * S
    return np.array([w, x, y, z], dtype=np.float32)

def euler_to_rotmat(r_deg, p_deg, y_deg):
    rx, ry, rz = np.deg2rad(r_deg), np.deg2rad(p_deg), np.deg2rad(y_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float32)
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Ry @ Rx

# ========================================================
# [修正1] エラー時にタプル(quat, mat)を返すように変更
# ========================================================
def compute_hand_quat(wrist_pos, index_pos, pinky_pos):
    # エラー時のデフォルト戻り値（単位行列）
    identity_quat = np.array([1, 0, 0, 0], dtype=np.float32)
    identity_mat = np.eye(3, dtype=np.float32)

    vec_x = index_pos - wrist_pos  
    vec_pinky = pinky_pos - wrist_pos
    
    norm_x = np.linalg.norm(vec_x)
    if norm_x < 1e-6: return identity_quat, identity_mat # ★修正: 2つの値を返す
    vec_x /= norm_x

    vec_z = np.cross(vec_x, vec_pinky) 
    norm_z = np.linalg.norm(vec_z)
    if norm_z < 1e-6: return identity_quat, identity_mat # ★修正: 2つの値を返す
    vec_z /= norm_z

    vec_y = np.cross(vec_z, vec_x)
    
    R_raw = np.stack([vec_x, vec_y, vec_z], axis=1)
    R_offset = euler_to_rotmat(HAND_ROTATION_OFFSET[0], HAND_ROTATION_OFFSET[1], HAND_ROTATION_OFFSET[2])
    R_final = R_raw @ R_offset

    return rotmat_to_quat(R_final), R_final

class AxisVisualizer:
    def __init__(self, scene, length=0.1, thickness=0.005):
        self.x_axis = scene.add_entity(gs.morphs.Box(size=(length, thickness, thickness), fixed=True, collision=False), surface=gs.surfaces.Default(color=(1, 0, 0)))
        self.y_axis = scene.add_entity(gs.morphs.Box(size=(thickness, length, thickness), fixed=True, collision=False), surface=gs.surfaces.Default(color=(0, 1, 0)))
        self.z_axis = scene.add_entity(gs.morphs.Box(size=(thickness, thickness, length), fixed=True, collision=False), surface=gs.surfaces.Default(color=(0, 0, 1)))
        self.length = length

    def update(self, pos, rot_mat):
        x_pos = pos + rot_mat @ np.array([self.length/2, 0, 0])
        self.x_axis.set_pos(x_pos)
        self.x_axis.set_quat(rotmat_to_quat(rot_mat))
        
        y_pos = pos + rot_mat @ np.array([0, self.length/2, 0])
        self.y_axis.set_pos(y_pos)
        self.y_axis.set_quat(rotmat_to_quat(rot_mat))
        
        z_pos = pos + rot_mat @ np.array([0, 0, self.length/2])
        self.z_axis.set_pos(z_pos)
        self.z_axis.set_quat(rotmat_to_quat(rot_mat))

class FingerRetargeter:
    def __init__(self):
        self.finger_map = [(0, 2, 4), (0, 5, 8), (0, 9, 12), (0, 13, 16), (0, 17, 20)]
        self.gains = [1.5, 1.3, 1.3, 1.3, 1.3] 
        self.offsets = [0.0, 0.0, 0.0, 0.0, 0.0]

    def compute_joint_angles(self, landmarks):
        angles = []
        if np.allclose(landmarks, 0): return np.zeros(5)

        for i, (root_idx, mid_idx, tip_idx) in enumerate(self.finger_map):
            v_hand = landmarks[mid_idx] - landmarks[root_idx]
            v_finger = landmarks[tip_idx] - landmarks[mid_idx]
            norm_h = np.linalg.norm(v_hand)
            norm_f = np.linalg.norm(v_finger)
            
            if norm_h < 1e-6 or norm_f < 1e-6:
                angles.append(0.0)
                continue
                
            v_hand /= norm_h
            v_finger /= norm_f
            dot = np.clip(np.dot(v_hand, v_finger), -1.0, 1.0)
            target = np.arccos(dot) * self.gains[i] + self.offsets[i]
            angles.append(np.clip(target, 0.0, 2.5))
        return np.array(angles)

class CameraVisualizer:
    def __init__(self, scene):
        self.body = scene.add_entity(
            gs.morphs.Box(size=(0.1, 0.05, 0.05), fixed=True, collision=False),
            surface=gs.surfaces.Default(color=(0.1, 0.1, 0.1))
        )

    def update(self, cam_pos, cam_rot):
        self.body.set_pos(cam_pos)
        self.body.set_quat(rotmat_to_quat(cam_rot))

class HandDataLoader:
    def __init__(self, hand_path, task_idx=0):
        if not os.path.exists(hand_path): raise FileNotFoundError(f"{hand_path}")
        data = np.load(hand_path)
        self.landmarks_3d = data["landmarks_3d"][task_idx] 
        self.n_frames = self.landmarks_3d.shape[0]

    def get_frame(self, idx):
        return self.landmarks_3d[idx % self.n_frames]

def add_room_env(scene):
    scene.add_entity(gs.morphs.Plane(), surface=gs.surfaces.Default(color=(0.8, 0.8, 0.8)))
    scene.add_entity(gs.morphs.Box(size=(0.2, 10.0, 4.0), pos=(-1.5, 0.0, 2.0)), surface=gs.surfaces.Default(color=(0.95, 0.95, 0.95)))
    scene.add_entity(gs.morphs.Box(size=(0.8, 1.5, 0.8), pos=(0.6, 0.0, 0.4)), surface=gs.surfaces.Default(color=(0.5, 0.35, 0.25)))

def create_fixed_urdf_temp(original_path):
    if not os.path.exists(original_path): raise FileNotFoundError(f"{original_path}")
    tree = ET.parse(original_path)
    root = tree.getroot()
    modified = False
    counter = 0
    for material in root.iter('material'):
        if 'name' not in material.attrib:
            material.set('name', f"autogen_mat_{counter}")
            counter += 1
            modified = True
    if not modified: return original_path, False
    dir_name = os.path.dirname(original_path)
    temp_path = os.path.join(dir_name, "h1_2_temp_autofix.urdf")
    tree.write(temp_path, encoding='utf-8', xml_declaration=True)
    return temp_path, True

# ========================================================
# [修正2] ループ外に関数定義を移動 (パフォーマンス向上)
# ========================================================
def get_landmark_world_fixed(hands_local, side, idx, head_pos, head_rot):
    p = hands_local[side][idx]
    p_robot = p @ AXIS_CORRECTION.T + DATA_OFFSET_LOCAL
    return p_robot @ head_rot.T + head_pos

def main() -> None:
    try:
        hand_loader = HandDataLoader(HAND_DATA_PATH, TASK_IDX)
        urdf_file_to_load, is_temp = create_fixed_urdf_temp(URDF_PATH)
    except Exception as e:
        print(f"Init Error: {e}"); return

    pygame.init()
    screen = pygame.display.set_mode((400, 300))
    pygame.display.set_caption("H1 Hand Optimization")
    font = pygame.font.SysFont(None, 24)
    text_lines = ["WASD/QE: Move", "N: Next Frame", "P: Prev Frame", "ESC: Quit"]

    gs.init(backend=gs.gpu if USE_GPU else gs.cpu)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(substeps=10, gravity=(0, 0, -9.81)),
        show_viewer=True,
    )
    add_room_env(scene)

    h1_robot = scene.add_entity(
        gs.morphs.URDF(file=urdf_file_to_load, pos=(0, 0, 1.05), fixed=True, collision=False),
    )

    hand_entities = [[], []] 
    colors = [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)] 
    for side in range(2):
        for j in range(21):
            sphere = scene.add_entity(
                gs.morphs.Sphere(radius=0.01, fixed=True, collision=False),
                surface=gs.surfaces.Default(color=colors[side]),
            )
            hand_entities[side].append(sphere)

    target_axis_vis = AxisVisualizer(scene)
    camera_vis = CameraVisualizer(scene)
    
    scene.build()
    
    finger_retargeter = FingerRetargeter()

    arm_dofs_idx = []
    for name in ARM_JOINT_NAMES:
        try: arm_dofs_idx.append(h1_robot.get_joint(name).dof_idx_local)
        except: pass
        
    hand_dofs_idx_r = []
    for name in HAND_JOINT_NAMES_R:
        try: hand_dofs_idx_r.append(h1_robot.get_joint(name).dof_idx_local)
        except: pass

    all_active_dofs = arm_dofs_idx + hand_dofs_idx_r
    n_total = len(all_active_dofs)
    
    kps = np.array([200.0] * len(arm_dofs_idx) + [80.0] * len(hand_dofs_idx_r))
    kvs = np.array([20.0] * len(arm_dofs_idx) + [5.0] * len(hand_dofs_idx_r))
    
    h1_robot.set_dofs_kp(kps, all_active_dofs)
    h1_robot.set_dofs_kv(kvs, all_active_dofs)
    h1_robot.control_dofs_position(np.zeros(n_total), all_active_dofs)
    
    try: torso_link = h1_robot.get_link("torso_link")
    except: torso_link = h1_robot.links[0]
    
    try:
        end_link_r = h1_robot.get_link("right_hand_link") 
    except:
        end_link_r = h1_robot.get_link("R_hand_base_link") 
    
    theta = np.deg2rad(CAMERA_PITCH_DEGREE)
    c, s = np.cos(theta), np.sin(theta)
    pitch_rot_mat = np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float64)

    scene.step()
    
    init_torso_pos = to_numpy(torso_link.get_pos()).astype(np.float64)
    init_torso_rot = quat_to_rotmat(to_numpy(torso_link.get_quat())).astype(np.float64)
    FIXED_HEAD_POS = init_torso_pos + (init_torso_rot @ HEAD_OFFSET_FROM_TORSO)
    FIXED_HEAD_ROT = init_torso_rot @ pitch_rot_mat
    
    forward_vec = FIXED_HEAD_ROT @ np.array([1.0, 0.0, 0.0])
    lookat_pos = FIXED_HEAD_POS + forward_vec
    if hasattr(scene.viewer, 'set_camera_pose'):
        scene.viewer.set_camera_pose(
            pos=FIXED_HEAD_POS.astype(np.float32), 
            lookat=lookat_pos.astype(np.float32)
        )
    camera_vis.update(FIXED_HEAD_POS, FIXED_HEAD_ROT)

    data_frame_idx = 0
    clock = pygame.time.Clock()
    running = True

    try:
        while running:
            clock.tick(60)
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT: running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_n: data_frame_idx = (data_frame_idx + 1) % hand_loader.n_frames
                    if event.key == pygame.K_p: data_frame_idx = (data_frame_idx - 1 + hand_loader.n_frames) % hand_loader.n_frames
            keys = pygame.key.get_pressed()
            if keys[pygame.K_ESCAPE]: running = False

            screen.fill((0, 0, 0))
            for i, line in enumerate(text_lines):
                screen.blit(font.render(line, True, (255, 255, 255)), (20, 20 + i * 30))
            screen.blit(font.render(f"Frame: {data_frame_idx}", True, (0, 255, 255)), (20, 250))
            pygame.display.flip()

            hands_local = hand_loader.get_frame(data_frame_idx)
            
            for side in range(2):
                points = hands_local[side]
                if np.allclose(points, 0):
                    for j in range(21): hand_entities[side][j].set_pos(np.array([0, 0, -10.0]))
                    continue
                for j in range(21):
                    # 修正: 引数を追加して呼び出し
                    pos_w = get_landmark_world_fixed(hands_local, side, j, FIXED_HEAD_POS, FIXED_HEAD_ROT)
                    hand_entities[side][j].set_pos(pos_w)

            right_hand_landmarks_local = hands_local[1] 
            wrist_target_world = get_landmark_world_fixed(hands_local, 1, 0, FIXED_HEAD_POS, FIXED_HEAD_ROT)
            
            index_mcp_world = get_landmark_world_fixed(hands_local, 1, 5, FIXED_HEAD_POS, FIXED_HEAD_ROT)
            pinky_mcp_world = get_landmark_world_fixed(hands_local, 1, 17, FIXED_HEAD_POS, FIXED_HEAD_ROT)
            
            if not np.allclose(wrist_target_world, 0) and not np.allclose(right_hand_landmarks_local, 0):
                target_quat, target_rot_mat = compute_hand_quat(wrist_target_world, index_mcp_world, pinky_mcp_world)
                target_axis_vis.update(wrist_target_world, target_rot_mat)

                # ★ [修正3] IKの呼び出しと失敗時の対策
                qpos_arm_sol = h1_robot.inverse_kinematics(
                    link=end_link_r, 
                    pos=wrist_target_world, 
                    quat=target_quat, 
                    rot_mask=[True, True, True] 
                )
                
                # IK解が見つかった場合のみ適用
                if qpos_arm_sol is not None:
                    finger_angles = finger_retargeter.compute_joint_angles(right_hand_landmarks_local)
                    qpos_full = to_numpy(qpos_arm_sol)
                    cmd_positions = []
                    
                    for idx in arm_dofs_idx:
                        cmd_positions.append(qpos_full[idx])
                    
                    for i, idx in enumerate(hand_dofs_idx_r):
                        if i < len(finger_angles):
                            cmd_positions.append(finger_angles[i])
                        else:
                            cmd_positions.append(0.0)
                            
                    h1_robot.control_dofs_position(np.array(cmd_positions), all_active_dofs)
                else:
                    # IK失敗時はコンソールに警告を出す（デバッグ用）
                    # print("IK Failed: Target likely out of reach or rotation impossible.")
                    pass

            scene.step()

    finally:
        pygame.quit()
        if is_temp and os.path.exists(urdf_file_to_load):
            try: os.remove(urdf_file_to_load)
            except: pass

if __name__ == "__main__":
    main()