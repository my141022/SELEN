import numpy as np
import open3d as o3d
import os
import copy

# =========================
# 設定 (Settings)
# =========================
PC_DATA_PATH = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder/episode_000.npz"
HAND_DATA_PATH = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder/episode_000.npz"

TASK_IDX = 0    
# 表示用の変換行列 (累積を避けるため、描画直前に1回だけ適用する)
# OpenCV (X:右, Y:下, Z:奥) -> Open3D (X:右, Y:上, Z:手前)
GLOBAL_TRANSFORM = np.array([[1,  0,  0, 0],
                             [0, -1,  0, 0],
                             [0,  0, -1, 0],
                             [0,  0,  0, 1]])

HAND_CONNECTIONS = [
    [0,1],[1,2],[2,3],[3,4], [0,5],[5,6],[6,7],[7,8],
    [0,9],[9,10],[10,11],[11,12], [0,13],[13,14],[14,15],[15,16],
    [0,17],[17,18],[18,19],[19,20]
]

class Integrated3DPlayer:
    def __init__(self, pc_path, hand_path, task_idx=0):
        self.task_idx = task_idx
        self.frame_idx = 0
        
        # データロード
        pc_data = np.load(pc_path)
        self.task_array = pc_data["task_array"]
        self.intrinsics_array = pc_data["intrinsics"]
        self.extrinsics_array = pc_data["extrinsics"]
        
        hand_data = np.load(hand_path)
        self.landmarks_3d = hand_data["landmarks_3d"]
        print(self.landmarks_3d.tolist())

        
        self.n_frames = min(self.task_array.shape[1], self.landmarks_3d.shape[1])

        # Open3D ジオメトリ初期化
        self.pcd = o3d.geometry.PointCloud()
        self.frustum = o3d.geometry.LineSet()
        self.hand_lines = [o3d.geometry.LineSet(), o3d.geometry.LineSet()]
        self.hand_colors = [[0, 0, 1], [1, 0, 0]]
        self.axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        self.axis.transform(GLOBAL_TRANSFORM) # 軸も変換しておく

        # ビジュアライザ設定
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(window_name="Aligned 3D Player", width=1280, height=720)
        
        # ジオメトリ追加
        self.vis.add_geometry(self.pcd)
        self.vis.add_geometry(self.frustum)
        self.vis.add_geometry(self.axis)
        for ls in self.hand_lines:
            self.vis.add_geometry(ls)

        self.update_geometry()

        self.vis.register_key_callback(ord("N"), self.next_frame)
        self.vis.register_key_callback(ord("P"), self.prev_frame)
        self.vis.run()
        self.vis.destroy_window()

    def update_geometry(self):
        """カメラ座標系(Raw)で計算し、最後にGLOBAL_TRANSFORMを1回だけ掛ける"""
        
        # 1. 点群の計算
        rgb = self.task_array[self.task_idx, self.frame_idx, 0:3].transpose(1, 2, 0)
        depth = self.task_array[self.task_idx, self.frame_idx, 3]
        K = self.intrinsics_array[self.task_idx, self.frame_idx]
        print(self.intrinsics_array[0][self.frame_idx])
        print(self.extrinsics_array[0][self.frame_idx])
        
        H, W = depth.shape
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        mask = depth > 0.05 # 5cm以下はノイズとしてカット
        
        z = depth[mask]
        x = (u[mask] - cx) * z / fx
        y = (v[mask] - cy) * z / fy
        xyz = np.stack((x, y, z), axis=-1)
        
        # 点群に反映
        self.pcd.points = o3d.utility.Vector3dVector(xyz)
        self.pcd.colors = o3d.utility.Vector3dVector(rgb[mask].reshape(-1, 3))
        self.pcd.transform(GLOBAL_TRANSFORM) # 描画用に回転

        # 2. 手のスケルトンの計算
        for side in [0, 1]:
            hand_pts = self.landmarks_3d[self.task_idx, self.frame_idx, side]
            if np.any(hand_pts != 0):
                # Raw座標をセット
                self.hand_lines[side].points = o3d.utility.Vector3dVector(hand_pts)
                self.hand_lines[side].lines = o3d.utility.Vector2iVector(HAND_CONNECTIONS)
                self.hand_lines[side].paint_uniform_color(self.hand_colors[side])
                # 描画用に回転
                self.hand_lines[side].transform(GLOBAL_TRANSFORM)
            else:
                self.hand_lines[side].points = o3d.utility.Vector3dVector([])

        # 3. カメラ枠(Frustum)の計算
        scale = 0.2
        points = [[0,0,0]]
        for uu, vv in [(0, 0), (W, 0), (W, H), (0, H)]:
            points.append([(uu - cx) * scale / fx, (vv - cy) * scale / fy, scale])
        
        self.frustum.points = o3d.utility.Vector3dVector(points)
        self.frustum.lines = o3d.utility.Vector2iVector([[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]])
        self.frustum.paint_uniform_color([0.5, 0.5, 0.5])
        self.frustum.transform(GLOBAL_TRANSFORM)

    def next_frame(self, vis):
        if self.frame_idx < self.n_frames - 1:
            self.frame_idx += 1
            self.update_geometry()
            vis.update_geometry(self.pcd)
            vis.update_geometry(self.frustum)
            for ls in self.hand_lines: vis.update_geometry(ls)
            print(f"Frame: {self.frame_idx}")

    def prev_frame(self, vis):
        if self.frame_idx > 0:
            self.frame_idx -= 1
            self.update_geometry()
            vis.update_geometry(self.pcd)
            vis.update_geometry(self.frustum)
            for ls in self.hand_lines: vis.update_geometry(ls)
            print(f"Frame: {self.frame_idx}")

if __name__ == "__main__":
    Integrated3DPlayer(PC_DATA_PATH, HAND_DATA_PATH, TASK_IDX)