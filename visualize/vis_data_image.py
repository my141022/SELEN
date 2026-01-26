import cv2
import numpy as np
import os

def visualize_landmarks_2d_only(npz_path):
    if not os.path.exists(npz_path):
        print(f"File not found: {npz_path}")
        return

    # データの読み込み
    data = np.load(npz_path)
    task_array = data['task_array']       # (Tasks, Frames, 5, H, W)
    landmarks_2d = data['landmarks_2d']   # (Tasks, Frames, 2, 21, 2)

    
    # 手の骨格の接続定義
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),      # 親指
        (0, 5), (5, 6), (6, 7), (7, 8),      # 人差し指
        (0, 9), (9, 10), (10, 11), (11, 12), # 中指
        (0, 13), (13, 14), (14, 15), (15, 16), # 薬指
        (0, 17), (17, 18), (18, 19), (19, 20)  # 小指
    ]

    n_tasks, n_frames = task_array.shape[0], task_array.shape[1]

    for t in range(n_tasks):
        for f in range(n_frames):
            # 画像の取り出し (Channels, H, W) -> (H, W, Channels)
            img_rgb = (task_array[t, f, :3].transpose(1, 2, 0) * 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            
            # 左右の手について描画
            for side in range(2): # 0: Left, 1: Right
                pts_2d = landmarks_2d[t, f, side] # (21, 2)
                
                # 全ての座標が0（未検出）の場合はスキップ
                if np.all(pts_2d == 0):
                    continue

                # 関節点(2D)の描画
                color = (0, 255, 0) if side == 1 else (255, 0, 0) # 右: 緑, 左: 青
                
                # 点の描画
                for j in range(21):
                    u, v = int(pts_2d[j, 0]), int(pts_2d[j, 1])
                    cv2.circle(img_bgr, (u, v), 4, color, -1)

                # 骨格（線）の描画
                for connection in HAND_CONNECTIONS:
                    p1_idx, p2_idx = connection
                    u1, v1 = int(pts_2d[p1_idx, 0]), int(pts_2d[p1_idx, 1])
                    u2, v2 = int(pts_2d[p2_idx, 0]), int(pts_2d[p2_idx, 1])
                    
                    # どちらかの点が画像外（0,0など）でないか簡易チェック
                    if (u1, v1) != (0, 0) and (u2, v2) != (0, 0):
                        cv2.line(img_bgr, (u1, v1), (u2, v2), color, 2)

            # 表示用にリサイズ（504x280は見にくいため2倍に拡大）
            display_img = cv2.resize(img_bgr, (img_bgr.shape[1]*2, img_bgr.shape[0]*2))
            
            cv2.imshow("Check 2D Landmarks Only", display_img)
            print(f"Task {t}, Frame {f}: Press any key for next frame. 'q' to exit.")
            if cv2.waitKey(0) & 0xFF == ord('q'):
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()

# 実行
visualize_landmarks_2d_only("/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder_20260107_204658/episode_010.npz")