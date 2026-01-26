import numpy as np
import open3d as o3d
import os

# =========================
# 設定
# =========================
DEPTH_DATA_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/processed/test.npz"
LANDMARK_DATA_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/processed/test.npz"

TASK_IDX = 0 
# Open3Dの座標系などへの調整用（必要なければ単位行列でOK）
# カメラ座標系で表示する場合の反転などが不要なら単位行列にします
VIEW_ADJUST_MATRIX = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]

class ScaleCheckerPlayer:
    def __init__(self, depth_path, landmark_path):
        # 1. データ読み込み
        print(f"Loading data from {depth_path}...")
        self.data = np.load(depth_path)
        
        # 配列の取得
        self.task_array = self.data["task_array"]
        # task_arrayは [N_Task, N_Frame, 5, H, W] (RGB:3, Depth:1, Conf:1)
        self.depth_array = self.task_array[:, :, 3] 
        self.rgb_array = self.task_array[:, :, :3]
        
        # ★重要: 内部パラメータの読み込み
        if "intrinsics" in self.data:
            print("Loaded intrinsics data.")
            self.intrinsics_array = self.data["intrinsics"]
        else:
            print("[WARNING] Intrinsics not found. Using fallback.")
            self.intrinsics_array = None

        # ★重要: 外部パラメータの読み込み（ワールド座標変換用）
        if "extrinsics" in self.data:
            print("Loaded extrinsics (Camera Pose) data.")
            self.extrinsics_array = self.data["extrinsics"]
        else:
            self.extrinsics_array = None

        # ランドマーク読み込み
        self.has_landmarks = os.path.exists(landmark_path) and "landmarks_3d" in self.data
        if self.has_landmarks:
            print(f"Loaded landmarks_3d.")
            self.landmarks_3d = self.data["landmarks_3d"]
        
        self.frame_idx = 0
        self.n_frames = self.depth_array.shape[1]

        # 2. ジオメトリ初期化
        self.pcd = o3d.geometry.PointCloud()
        
        # グリッド (1m四方)
        self.grid = self.create_grid(size=2.0, n=20) # 少し大きくしました
        
        # 手首表示用
        self.wrist_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.015)
        self.wrist_sphere.paint_uniform_color([0, 1.0, 0]) # 緑色
        self.wrist_sphere.compute_vertex_normals()
        
        # 3. Visualizer設定
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(window_name="Depth & Scale Viewer", width=1280, height=720)
        
        self.vis.add_geometry(self.pcd)
        self.vis.add_geometry(self.grid)
        self.vis.add_geometry(self.wrist_sphere)
        # 座標軸 (赤:X, 緑:Y, 青:Z)
        self.vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2, origin=[0,0,0]))

        self.update_geometry()

        # キー操作
        self.vis.register_key_callback(ord("N"), self.next_frame)
        self.vis.register_key_callback(ord("P"), self.prev_frame)
        
        print("\n=== Controls ===")
        print(" [N] : Next Frame")
        print(" [P] : Prev Frame")
        print(" [Q] : Quit")

    def create_grid(self, size=1.0, n=10):
        lines = []
        points = []
        # X-Z平面のグリッドを作成
        for i in range(-n, n + 1):
            offset = i * size / n
            # Z方向の線
            points.append([offset, 0, -size])
            points.append([offset, 0, size])
            lines.append([len(points)-2, len(points)-1])
            # X方向の線
            points.append([-size, 0, offset])
            points.append([size, 0, offset])
            lines.append([len(points)-2, len(points)-1])
        
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(points)
        ls.lines = o3d.utility.Vector2iVector(lines)
        ls.paint_uniform_color([0.3, 0.3, 0.3])
        return ls

    def update_geometry(self):
        # データ取得
        depth = self.depth_array[TASK_IDX, self.frame_idx]
        rgb = self.rgb_array[TASK_IDX, self.frame_idx].transpose(1, 2, 0) # CHW -> HWC
        
        H, W = depth.shape

        # ★ 内部パラメータの適用
        if self.intrinsics_array is not None:
            K = self.intrinsics_array[TASK_IDX, self.frame_idx]
            fx, fy = K[0, 0], K[1, 1]
            cx, cy = K[0, 2], K[1, 2]
        else:
            # フォールバック
            fx = fy = W
            cx, cy = W / 2, H / 2

        # --- 3D点群の生成 ---
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        z = depth
        
        # 背景や無効値のマスク (0.1m ~ 3.0m の範囲のみ表示)
        mask = (z > 0.1) & (z < 3.0)
        
        # ピンホールカメラモデルによる逆投影
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        
        # validな点のみ抽出
        xyz = np.stack((x[mask], y[mask], z[mask]), axis=-1)
        colors = rgb[mask] # 色情報も適用

        # 点群オブジェクトの更新
        self.pcd.points = o3d.utility.Vector3dVector(xyz)
        self.pcd.colors = o3d.utility.Vector3dVector(colors)

        # ★ 外部パラメータ（カメラ姿勢）の適用
        # 前回の処理で `extrinsics` には "Camera -> World" の変換行列が入っている想定
        if self.extrinsics_array is not None:
            camera_pose = self.extrinsics_array[TASK_IDX, self.frame_idx]
            # 点群をカメラ座標 -> ワールド座標へ変換
            self.pcd.transform(camera_pose)
        else:
            # 外部パラメータがない場合は、見やすいように手動調整行列をかける
            self.pcd.transform(VIEW_ADJUST_MATRIX)

        # --- 手首位置の表示 ---
        if self.has_landmarks:
            # 右手の手首 (side=1, index=0)
            wrist_pos = self.landmarks_3d[TASK_IDX, self.frame_idx, 1, 0]
            
            # 手首位置が有効(0,0,0じゃない)なら表示
            if np.linalg.norm(wrist_pos) > 0.01:
                # ランドマークは既にワールド座標系で保存されているはずなので、そのまま使用
                # (もしランドマークがカメラ座標系のまま保存されているなら、ここでtransformが必要)
                
                # 球体を原点に戻してから移動（絶対配置）
                self.wrist_sphere.translate(wrist_pos, relative=False)
                self.wrist_sphere.paint_uniform_color([0, 1, 0]) # 緑
            else:
                # 検出されていない場合は遠くに隠す
                self.wrist_sphere.translate([0, -100, 0], relative=False)

    def next_frame(self, vis):
        if self.frame_idx < self.n_frames - 1:
            self.frame_idx += 1
            print(f"Frame: {self.frame_idx}")
            self.update_geometry()
            vis.update_geometry(self.pcd)
            vis.update_geometry(self.wrist_sphere)

    def prev_frame(self, vis):
        if self.frame_idx > 0:
            self.frame_idx -= 1
            print(f"Frame: {self.frame_idx}")
            self.update_geometry()
            vis.update_geometry(self.pcd)
            vis.update_geometry(self.wrist_sphere)

    def run(self):
        self.vis.run()
        self.vis.destroy_window()

if __name__ == "__main__":
    if os.path.exists(DEPTH_DATA_PATH):
        player = ScaleCheckerPlayer(DEPTH_DATA_PATH, LANDMARK_DATA_PATH)
        player.run()
    else:
        print(f"File not found: {DEPTH_DATA_PATH}")