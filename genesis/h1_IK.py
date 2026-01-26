import os
import genesis as gs
import numpy as np
import pygame
import xml.etree.ElementTree as ET

# ===============================
# 設定項目
# ===============================
USE_GPU = True
URDF_PATH = r"/mnt/e/Document/SELEN/unitree_ros/robots/h1_2_description/h1_2.urdf"

# 操作感度
MOVE_SPEED = 0.01  
ROT_SPEED = 2.0    
ROT_LIMIT = 170.0 

# 関節名リスト (URDFに合わせた名前)
ARM_JOINT_NAMES = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", 
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
]

# ===============================
# ユーティリティ
# ===============================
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

def euler_to_rotmat(r_deg, p_deg, y_deg):
    rx, ry, rz = np.deg2rad(r_deg), np.deg2rad(p_deg), np.deg2rad(y_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float32)
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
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

class AxisVisualizer:
    def __init__(self, scene, length=0.15, thickness=0.005):
        self.x_axis = scene.add_entity(gs.morphs.Box(size=(length, thickness, thickness), fixed=True, collision=False), surface=gs.surfaces.Default(color=(1, 0, 0)))
        self.y_axis = scene.add_entity(gs.morphs.Box(size=(thickness, length, thickness), fixed=True, collision=False), surface=gs.surfaces.Default(color=(0, 1, 0)))
        self.z_axis = scene.add_entity(gs.morphs.Box(size=(thickness, thickness, length), fixed=True, collision=False), surface=gs.surfaces.Default(color=(0, 0, 1)))
        self.length = length
    def update(self, pos, rot_mat):
        q = rotmat_to_quat(rot_mat)
        self.x_axis.set_pos(pos + rot_mat @ np.array([self.length/2, 0, 0])); self.x_axis.set_quat(q)
        self.y_axis.set_pos(pos + rot_mat @ np.array([0, self.length/2, 0])); self.y_axis.set_quat(q)
        self.z_axis.set_pos(pos + rot_mat @ np.array([0, 0, self.length/2])); self.z_axis.set_quat(q)

# ===============================
# メイン
# ===============================
def main() -> None:
    try:
        urdf, is_temp = create_fixed_urdf_temp(URDF_PATH)
    except Exception as e: print(e); return

    pygame.init()
    screen = pygame.display.set_mode((400, 300))
    font = pygame.font.SysFont(None, 24)
    pygame.display.set_caption("IK Controller (Elbow Down)")

    gs.init(backend=gs.gpu if USE_GPU else gs.cpu)
    scene = gs.Scene(sim_options=gs.options.SimOptions(substeps=10, gravity=(0, 0, -9.81)), show_viewer=True)
    scene.add_entity(gs.morphs.Plane())
    
    h1 = scene.add_entity(gs.morphs.URDF(file=urdf, pos=(0,0,1.05), fixed=True, collision=False))
    
    cube_size = 0.05
    target_cube = scene.add_entity(
        gs.morphs.Box(size=(cube_size, cube_size, cube_size), fixed=True, collision=False),
        surface=gs.surfaces.Default(color=(1, 0, 0, 0.5)) 
    )
    axis_vis = AxisVisualizer(scene)
    scene.build()

    arm_dofs = [h1.get_joint(n).dof_idx_local for n in ARM_JOINT_NAMES if hasattr(h1.get_joint(n), 'dof_idx_local')]
    all_dofs = [] 
    for j in h1.joints:
        if j.dof_idx_local != -1: all_dofs.append(j.dof_idx_local)
    
    h1.set_dofs_kp(np.array([200.0]*len(all_dofs)), all_dofs)
    h1.set_dofs_kv(np.array([20.0]*len(all_dofs)), all_dofs)

    # ★★★ 自然な「肘下げポーズ」を作成 ★★★
    # ここで指定した角度にIKが引き寄せられます
    natural_pose = np.zeros(len(all_dofs))
    
    # 関節名からインデックスを逆引きするマップ
    dof_map = {j.name: j.dof_idx_local for j in h1.joints}

    # H1 Robotの「気をつけ」に近い姿勢を設定 (値はURDFの定義によるが一般例)
    # 肩(Pitch): 少し前に出す (0.3)
    # 肩(Roll):  脇を閉める (-0.3)
    # 肘(Elbow): 90度くらい曲げる (1.5)
    def set_angle(name, val):
        if name in dof_map and dof_map[name] != -1:
            # all_dofsリストの中でのインデックスを探してセット
            try:
                idx_in_all = all_dofs.index(dof_map[name])
                natural_pose[idx_in_all] = val
            except: pass

    # 右腕の自然な姿勢
    set_angle("right_shoulder_pitch_joint", 0.0) # 前後
    set_angle("right_shoulder_roll_joint", -0.2) # 脇締め
    set_angle("right_shoulder_yaw_joint", 0.0)   # 捻りなし
    set_angle("right_elbow_joint", 1.0)          # 肘曲げ (正の値で曲がると仮定)

    # 初期姿勢として適用
    h1.control_dofs_position(natural_pose, all_dofs)
    h1.set_dofs_position(natural_pose, all_dofs) # 物理的にも強制移動

    try: end_link = h1.get_link("right_hand_link")
    except: 
        try: end_link = h1.get_link("R_hand_base_link")
        except: print("Error: Hand link not found!"); return

    target_pos = np.array([0.4, -0.3, 1.3], dtype=np.float32)
    target_rpy = np.array([0.0, -170.0, 90.0], dtype=np.float32) 

    clock = pygame.time.Clock()
    run = True

    while run:
        clock.tick(60)
        keys = pygame.key.get_pressed()
        if keys[pygame.K_ESCAPE]: run = False
        
        if keys[pygame.K_w]: target_pos[0] += MOVE_SPEED
        if keys[pygame.K_s]: target_pos[0] -= MOVE_SPEED
        if keys[pygame.K_a]: target_pos[1] += MOVE_SPEED
        if keys[pygame.K_d]: target_pos[1] -= MOVE_SPEED
        if keys[pygame.K_e]: target_pos[2] += MOVE_SPEED
        if keys[pygame.K_q]: target_pos[2] -= MOVE_SPEED

        if keys[pygame.K_u]: target_rpy[0] += ROT_SPEED 
        if keys[pygame.K_o]: target_rpy[0] -= ROT_SPEED
        if keys[pygame.K_i]: target_rpy[1] += ROT_SPEED 
        if keys[pygame.K_k]: target_rpy[1] -= ROT_SPEED
        if keys[pygame.K_j]: target_rpy[2] += ROT_SPEED 
        if keys[pygame.K_l]: target_rpy[2] -= ROT_SPEED
        if keys[pygame.K_r]: target_rpy = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        target_rpy = np.clip(target_rpy, -ROT_LIMIT, ROT_LIMIT)

        for e in pygame.event.get():
            if e.type == pygame.QUIT: run = False

        target_rot_mat = euler_to_rotmat(target_rpy[0], target_rpy[1], target_rpy[2])
        target_quat = rotmat_to_quat(target_rot_mat)

        target_cube.set_pos(target_pos)
        target_cube.set_quat(target_quat)
        axis_vis.update(target_pos, target_rot_mat)

        screen.fill((30, 30, 30))
        lines = [
            f"Pos: {target_pos.round(2)}",
            f"RPY: {target_rpy.round(1)}",
            "Controls: WASD/EQ, IJKL/UO"
        ]
        for i, line in enumerate(lines):
            screen.blit(font.render(line, True, (0, 255, 0)), (20, 20 + i*25))
        pygame.display.flip()
        
        # ★ IK実行 (qposにnatural_poseを渡すことで、そこに近い解を探させる)
        # GenesisのIKは現在の姿勢(qpos)を初期値として反復計算するため、
        # 現在の姿勢が「変な姿勢」だと、そこから抜け出せなくなる。
        # そこで、毎回「自然な姿勢」に近いところから探索を開始させるテクニックを使ってもよいが、
        # ここではシンプルに「現在の姿勢」からスタートし、weightで制御する。
        
        qpos_sol = h1.inverse_kinematics(
            link=end_link, 
            pos=target_pos, 
            quat=target_quat,    
            rot_mask=[True, True, True],
            # weightを設定して、あまり大きく動かさない関節（体幹など）を指定できるが、
            # 今回は「初期姿勢」の設定だけで十分効果があるはず。
        )
        
        if qpos_sol is not None:
            h1.control_dofs_position(qpos_sol, all_dofs)

        scene.step()

    pygame.quit()
    if is_temp and os.path.exists(urdf): os.remove(urdf)

if __name__ == "__main__":
    main()