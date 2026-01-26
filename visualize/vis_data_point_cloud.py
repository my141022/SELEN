import numpy as np
import open3d as o3d
import os

# =========================
# 設定
# =========================
DATA_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/processed/test.npz"
TASK_IDX = 0    
DEPTH_SCALE = 1.0
CAMERA_SCALE = 0.2 

# 表示時の回転行列（OpenCV座標系 -> Open3D見やすい向き）
TRANSFORM_MATRIX = [[1, 0, 0, 0],
                    [0, -1, 0, 0],
                    [0, 0, -1, 0],
                    [0, 0, 0, 1]]

class PointCloudPlayer:
    def __init__(self, data_path, task_idx=0):
        self.task_idx = task_idx
        self.frame_idx = 0
        
        # 1. データ読み込み
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"{data_path} not found.")
            
        print(f"Loading {data_path} ...")
        data = np.load(data_path)
        self.task_array = data["task_array"]
        self.intrinsics_array = data["intrinsics"]
        
        self.n_frames = self.task_array.shape[1]
        print(f"Total Frames: {self.n_frames}")

        # 2. ジオメトリの初期化
        self.pcd = o3d.geometry.PointCloud()
        self.frustum = o3d.geometry.LineSet()
        self.axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=[0, 0, 0])
        
        # 最初のフレームをロードしてセット
        self.update_geometry()

        # 3. Visualizerの設定
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(window_name=f"3D Player (Task {task_idx})", width=1280, height=720)
        
        # ジオメトリを追加
        self.vis.add_geometry(self.pcd)
        self.vis.add_geometry(self.frustum)
        self.vis.add_geometry(self.axis)

        # 4. キーボードコールバックの登録
        # 'N' (Key code 78) -> 次のフレーム
        self.vis.register_key_callback(ord("N"), self.next_frame)
        # 'P' (Key code 80) -> 前のフレーム
        self.vis.register_key_callback(ord("P"), self.prev_frame)
        
        print("\n=== Controls ===")
        print(" [N] : Next Frame")
        print(" [P] : Previous Frame")
        print(" [Q] : Quit")
        print(" Mouse : Rotate/Zoom/Pan")

    def create_camera_frustum(self, K, width, height, scale=0.5, color=[1, 0, 0]):
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        points = [[0, 0, 0]]
        corners_uv = [(0, 0), (width, 0), (width, height), (0, height)]
        
        for u, v in corners_uv:
            x = (u - cx) * scale / fx
            y = (v - cy) * scale / fy
            z = scale
            points.append([x, y, z])

        lines = [[0, 1], [0, 2], [0, 3], [0, 4], 
                 [1, 2], [2, 3], [3, 4], [4, 1]]
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.paint_uniform_color(color)
        return line_set

    def update_geometry(self):
        """現在のframe_idxに基づいて点群とカメラ枠を再計算する"""
        # データ取得
        rgb_data = self.task_array[self.task_idx, self.frame_idx, 0:3].transpose(1, 2, 0)
        depth_data = self.task_array[self.task_idx, self.frame_idx, 3]
        K = self.intrinsics_array[self.task_idx, self.frame_idx]

        H, W = depth_data.shape
        
        # 座標計算
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        u, v = u.flatten(), v.flatten()
        z = depth_data.flatten()
        colors = rgb_data.reshape(-1, 3)

        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        # マスク
        valid_mask = z > 0.01
        u, v, z = u[valid_mask], v[valid_mask], z[valid_mask]
        colors = colors[valid_mask]

        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        
        # 点群生成
        xyz = np.stack((x, y, z * DEPTH_SCALE), axis=-1)
        
        # 新しい点群データをセット
        self.pcd.points = o3d.utility.Vector3dVector(xyz)
        self.pcd.colors = o3d.utility.Vector3dVector(colors)
        
        # 新しいカメラ枠を生成
        new_frustum = self.create_camera_frustum(K, W, H, scale=CAMERA_SCALE)
        self.frustum.points = new_frustum.points
        self.frustum.lines = new_frustum.lines
        self.frustum.colors = new_frustum.colors

        # 回転適用 (Y-down -> Y-up etc)
        # ※ 注意: pointsを書き換えたので、毎回回転させる必要がある
        # ただし transform は累積するので、リセットが必要だが、
        # ここでは「生成直後の座標」に対して変換をかけて上書きするアプローチをとる
        self.pcd.transform(TRANSFORM_MATRIX)
        self.frustum.transform(TRANSFORM_MATRIX)

    def next_frame(self, vis):
        if self.frame_idx < self.n_frames - 1:
            self.frame_idx += 1
            print(f"Frame: {self.frame_idx}/{self.n_frames - 1}")
            self.update_geometry()
            vis.update_geometry(self.pcd)
            vis.update_geometry(self.frustum)
        else:
            print("End of frames.")

    def prev_frame(self, vis):
        if self.frame_idx > 0:
            self.frame_idx -= 1
            print(f"Frame: {self.frame_idx}/{self.n_frames - 1}")
            self.update_geometry()
            vis.update_geometry(self.pcd)
            vis.update_geometry(self.frustum)
        else:
            print("Start of frames.")

    def run(self):
        self.vis.run()
        self.vis.destroy_window()

if __name__ == "__main__":
    player = PointCloudPlayer(DATA_PATH, task_idx=TASK_IDX)
    player.run()