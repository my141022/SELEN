import numpy as np
import cv2
import torch
import sys
from pathlib import Path

# --- モデル関連のインポート ---
from depth_anything_3.api import DepthAnything3
from hamer.models import load_hamer, DEFAULT_CHECKPOINT
from hamer.utils import recursive_to
from hamer.datasets.vitdet_dataset import ViTDetDataset
from vitpose_model import ViTPoseModel
from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
from detectron2.config import LazyConfig
import hamer

# ==========================================
# 設定 (Configuration)
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PC_DATA_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/raw/pick_circle.npz"
SAVE_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/processed/pick_circle.npz"
OUT_H, OUT_W = 280, 504 
FINGER_WIDTH_M = 0.015 
device = torch.device(DEVICE)

# ==========================================
# 1. モデルロード
# ==========================================
print("--- Loading Hybrid Models ---")
da3_base = DepthAnything3.from_pretrained("depth-anything/da3-base").to(device).eval()
da3_metric = DepthAnything3.from_pretrained("depth-anything/da3metric-large").to(device).eval()

hamer_model, hamer_cfg = load_hamer(DEFAULT_CHECKPOINT)
hamer_model = hamer_model.to(device).eval()
cpm = ViTPoseModel(device)

det_cfg_path = Path(hamer.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
det_cfg = LazyConfig.load(str(det_cfg_path))
det_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
detector = DefaultPredictor_Lazy(det_cfg)

# ==========================================
# 2. データ読み込み
# ==========================================
data = np.load(PC_DATA_PATH)
task_array_raw = data['task_array']
n_tasks, n_frames = task_array_raw.shape[0], task_array_raw.shape[1]

new_landmarks_3d = np.zeros((n_tasks, n_frames, 2, 21, 3), dtype=np.float32)
new_landmarks_2d = np.zeros((n_tasks, n_frames, 2, 21, 2), dtype=np.float32)
new_task_array = np.zeros((n_tasks, n_frames, 5, OUT_H, OUT_W), dtype=np.float32)
new_intrinsics = np.zeros((n_tasks, n_frames, 3, 3), dtype=np.float32)

# ==========================================
# 3. 再処理ループ
# ==========================================
for t in range(n_tasks):
    for f in range(n_frames):
        print(f"\n>>> Processing Task {t}, Frame {f}...")

        img_rgb_float = task_array_raw[t, f, :3].transpose(1, 2, 0)
        frame_rgb = (img_rgb_float * 255).astype(np.uint8)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        H, W = frame_rgb.shape[:2]

        with torch.no_grad():
            preds_base = da3_base.inference([frame_rgb])
            K = preds_base.intrinsics[0] if preds_base.intrinsics is not None else np.eye(3)
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            preds_metric = da3_metric.inference([frame_rgb])
            full_depth_m = preds_metric.depth[0]

        new_task_array[t, f] = np.concatenate([
            cv2.resize(frame_rgb, (OUT_W, OUT_H)).transpose(2, 0, 1) / 255.0,
            cv2.resize(full_depth_m, (OUT_W, OUT_H))[np.newaxis],
            cv2.resize(preds_metric.conf[0], (OUT_W, OUT_H))[np.newaxis] if preds_metric.conf is not None else np.ones((1, OUT_H, OUT_W))
        ], axis=0)
        new_intrinsics[t, f] = K

        det_out = detector(frame_bgr)
        valid_idx = (det_out['instances'].pred_classes == 0) & (det_out['instances'].scores > 0.5)
        if not valid_idx.any(): continue

        pred_bboxes = det_out['instances'].pred_boxes.tensor[valid_idx].cpu().numpy()
        pred_masks = det_out['instances'].pred_masks[valid_idx].cpu().numpy()
        vit_out = cpm.predict_pose(frame_rgb, [np.concatenate([pred_bboxes, det_out['instances'].scores[valid_idx].cpu().numpy()[:, None]], axis=1)])
        
        bboxes, is_right_list, mask_list = [], [], []
        for i, p in enumerate(vit_out):
            for side, keyp in [(0, p['keypoints'][-42:-21]), (1, p['keypoints'][-21:])]:
                if keyp[:,2].max() > 0.5:
                    bboxes.append([keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()])
                    is_right_list.append(side)
                    mask_list.append(pred_masks[i])

        if not bboxes: continue

        dataset = ViTDetDataset(hamer_cfg, frame_bgr, np.array(bboxes), np.array(is_right_list), rescale_factor=2.0)
        loader = torch.utils.data.DataLoader(dataset, batch_size=len(bboxes))

        for batch in loader:
            batch = recursive_to(batch, device)
            with torch.no_grad():
                out = hamer_model(batch)

            joints_3d_rel_raw = out['pred_keypoints_3d'].cpu().numpy()
            joints_2d_norm = out['pred_keypoints_2d'].cpu().numpy()

            for h_idx in range(len(bboxes)):
                side = is_right_list[h_idx]
                box_c, box_s = batch["box_center"][h_idx].cpu().numpy(), batch["box_size"][h_idx].cpu().numpy()
                hand_mask = mask_list[h_idx]

                u_px = joints_2d_norm[h_idx, :, 0] * box_s + box_c[0]
                v_px = joints_2d_norm[h_idx, :, 1] * box_s + box_c[1]

                # HaMeRの出力をカメラ座標系（+Yが下）に合わせる
                rel_j3d = joints_3d_rel_raw[h_idx].copy()
                rel_j3d -= rel_j3d[0] # 手首原点

                # 3. 最前面抽出ロジック（修正）
                valid_tgt_indices = []
                for i in range(21):
                    ui, vi = int(np.clip(u_px[i], 0, W-1)), int(np.clip(v_px[i], 0, H-1))
                    if hand_mask[vi, ui] == 0 or full_depth_m[vi, ui] <= 0: continue
                    
                    dynamic_threshold = (FINGER_WIDTH_M * fx) / full_depth_m[vi, ui]
                    is_occluded = False
                    for other_idx in valid_tgt_indices:
                        dist_2d = np.linalg.norm([u_px[i] - u_px[other_idx], v_px[i] - v_px[other_idx]])
                        if dist_2d < dynamic_threshold:
                            # 1cm以上の差がある場合のみ前後判定
                            if rel_j3d[i, 2] > rel_j3d[other_idx, 2]:
                                is_occluded = True; break
                            elif rel_j3d[other_idx, 2] > rel_j3d[i, 2]:
                                valid_tgt_indices.remove(other_idx); break
                    if not is_occluded: valid_tgt_indices.append(i)

                # 4. 目標点作成
                full_tgt_pts = {}
                for i in valid_tgt_indices:
                    zi = full_depth_m[int(v_px[i]), int(u_px[i])]
                    full_tgt_pts[i] = np.array([(u_px[i]-cx)*zi/fx, (v_px[i]-cy)*zi/fy, zi])

                # 5. スケール計算 (骨の長さ)
                HAND_EDGES = [(0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8), (0,9), (9,10), (10,11), (11,12), (0,13), (13,14), (14,15), (15,16), (0,17), (17,18), (18,19), (19,20)]
                src_bones, tgt_bones = [], []
                for i1, i2 in HAND_EDGES:
                    if i1 in full_tgt_pts and i2 in full_tgt_pts:
                        tgt_bones.append(np.linalg.norm(full_tgt_pts[i1] - full_tgt_pts[i2]))
                        src_bones.append(np.linalg.norm(rel_j3d[i1] - rel_j3d[i2]))
                s_opt = np.clip(np.mean(tgt_bones)/np.mean(src_bones), 1.0, 1.4) if src_bones else 1.0
                s_opt *= 1.1
                # 6. Kabschアルゴリズム (修正版)
                if len(full_tgt_pts) >= 3:
                    A = np.array([rel_j3d[i] for i in full_tgt_pts.keys()])
                    B = np.array([full_tgt_pts[i] for i in full_tgt_pts.keys()])
                    centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
                    H_mat = (A - centroid_A).T @ (B - centroid_B)
                    U, S, Vt = np.linalg.svd(H_mat)
                    R = Vt.T @ U.T
                    if np.linalg.det(R) < 0:
                        Vt[2, :] *= -1
                        R = Vt.T @ U.T
                    final_j3d = s_opt * (R @ (rel_j3d - centroid_A).T).T + centroid_B
                else:
                    z_wrist = full_depth_m[int(v_px[0]), int(u_px[0])] if full_depth_m[int(v_px[0]), int(u_px[0])] > 0 else np.median(full_depth_m[hand_mask > 0])
                    final_j3d = rel_j3d * s_opt + np.array([(u_px[0]-cx)*z_wrist/fx, (v_px[0]-cy)*z_wrist/fy, z_wrist])

                # 7. レイ吸着
                for i in range(21):
                    zi = final_j3d[i, 2]
                    final_j3d[i, 0], final_j3d[i, 1] = (u_px[i]-cx)*zi/fx, (v_px[i]-cy)*zi/fy

                new_landmarks_3d[t, f, side] = final_j3d
                new_landmarks_2d[t, f, side] = np.stack([u_px, v_px], axis=-1)
# ==========================================
# 4. 保存
# ==========================================
np.savez_compressed(SAVE_PATH, task_array=new_task_array, intrinsics=new_intrinsics, landmarks_3d=new_landmarks_3d, landmarks_2d=new_landmarks_2d)
print(f"\n[DONE] Saved to {SAVE_PATH}")